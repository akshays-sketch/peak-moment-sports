"""Keypoint extraction for burst sequences.

Rationale (see the literature note in README): fine-grained temporal discrimination in
sports is a pose problem, not an appearance problem. Pose-guided action-quality work
reports near-human phase segmentation precisely because skeletal features are unaffected
by background. That directly dissolves the failure mode we measured -- the VLM reading a
crisp crowd as a sharp subject, and emitting monotonic ramp "curves" that ignore content.

Pose runs on the SUBJECT CROP rather than the full frame. At 6048x4032 the athlete is
~10% of the image; on the crop he fills it, which is where a small pose model is accurate.

Model: yolo11n-pose, ~6MB, COCO-17 keypoints, multi-person. Chosen because the deployed
system has to stay small, and keypoints are a ~50-float per-frame representation -- the
temporal head on top of them is kilobytes rather than a SigLIP-sized encoder.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import crop

ROOT = Path(__file__).resolve().parent.parent
MODEL = "yolo11n-pose.pt"

# COCO-17 keypoint order
KP = ["nose", "eye_l", "eye_r", "ear_l", "ear_r", "shoulder_l", "shoulder_r",
      "elbow_l", "elbow_r", "wrist_l", "wrist_r", "hip_l", "hip_r",
      "knee_l", "knee_r", "ankle_l", "ankle_r"]
IDX = {k: i for i, k in enumerate(KP)}

MIN_KP_CONF = 0.3


# Reverted to nano after a proper comparison. An earlier 43% -> 61% reading came from
# the first 150 crops alphabetically -- one contiguous slice of the shoot, not a random
# sample. Measured head to head on the same burst, yolo11m finds 9 sports-ball
# detections against nano's 8. No gain worth 40MB and slower extraction.
BALL_MODEL = "yolo11n.pt"
BALL_CLASS = 32  # COCO "sports ball"


def _load_model():
    from ultralytics import YOLO
    return YOLO(MODEL)


def _load_ball_model():
    from ultralytics import YOLO
    return YOLO(BALL_MODEL)


def detect_ball(image_paths, model=None, conf=0.15):
    """Ball centre per frame, normalised to the crop. (T,3) as x, y, conf; NaN if absent.

    Without this, "moment of contact" has to be inferred from limb speed alone, which
    misfires -- on group_0330 the highest limb speed was a player stepping over a fallen
    opponent, not a strike. Contact is properly defined as the ball reaching the foot,
    so the ball has to be located. Confidence is set low because a struck ball is
    motion-blurred and scores poorly against a detector trained on static images.
    """
    model = model or _load_ball_model()
    results = model.predict(image_paths, verbose=False, device="mps",
                            classes=[BALL_CLASS], conf=conf)
    out = []
    for r in results:
        b = r.boxes
        if b is None or len(b) == 0:
            out.append(np.array([np.nan, np.nan, np.nan]))
            continue
        xyxy = b.xyxy.cpu().numpy()
        cf = b.conf.cpu().numpy()
        i = int(np.argmax(cf))
        h, w = r.orig_shape
        cx = (xyxy[i][0] + xyxy[i][2]) / 2 / w
        cy = (xyxy[i][1] + xyxy[i][3]) / 2 / h
        out.append(np.array([cx, cy, float(cf[i])]))
    return np.stack(out)


def _score_person(kxy, kconf, shape):
    """Pick the athlete: big, confident, near the centre of the subject crop.

    The crop is already built around the key subject, so centrality is a strong cue and
    avoids locking onto a background player who happens to be sharper.
    """
    h, w = shape
    vis = kconf > MIN_KP_CONF
    if vis.sum() < 5:
        return -1.0
    pts = kxy[vis]
    area = (np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])) / (w * h)
    cx, cy = pts[:, 0].mean() / w, pts[:, 1].mean() / h
    centrality = 1.0 - min(1.0, np.hypot(cx - 0.5, cy - 0.5) * 2)
    return float(area ** 0.5 * (0.5 + 0.5 * centrality) * kconf[vis].mean())


def _reset_tracker(model):
    """Clear tracker state so identities do not leak between bursts."""
    pred = getattr(model, "predictor", None)
    for t in getattr(pred, "trackers", []) or []:
        t.reset()


def extract_sequence_tracked(image_paths, model=None, face_targets=None):
    """Keypoints for ONE tracked athlete across the burst. Returns (T, 17, 3).

    Selecting the subject independently per frame is not enough indoors. Basketball has
    officials, benches and defenders at similar scale, so the per-frame choice flips
    between people and any across-frame measurement then compares two different bodies.
    That is what produced a 1.46-torso "airborne" reading on a bench sequence, and it
    survived three separate consistency checks (median face box, torso scale, ankle
    visibility) because the two people were the same size and only differed in height
    within the frame.

    ByteTrack assigns persistent ids, so the subject is chosen ONCE for the sequence and
    the same body is measured throughout. Frames where that track is missing stay NaN,
    which is the honest answer rather than silently substituting whoever else is present.
    """
    model = model or _load_model()
    _reset_tracker(model)

    per_frame = []
    for path in image_paths:
        r = model.track(path, persist=True, verbose=False, device="mps",
                        tracker="bytetrack.yaml")[0]
        entry = {}
        kp, boxes = r.keypoints, r.boxes
        if kp is not None and kp.xy is not None and boxes is not None and boxes.id is not None:
            xy = kp.xy.cpu().numpy()
            conf = kp.conf.cpu().numpy() if kp.conf is not None else np.ones(xy.shape[:2])
            ids = boxes.id.cpu().numpy().astype(int)
            for j, tid in enumerate(ids):
                if j < len(xy):
                    entry[int(tid)] = (xy[j], conf[j])
        per_frame.append((entry, r.orig_shape))

    # Score each track: how often it is the athlete the face detector points at, with
    # presence and size as the fallback ranking when there is no face to anchor on.
    scores = {}
    for t, (entry, shape) in enumerate(per_frame):
        target = (face_targets or {}).get(t) if face_targets else None
        for tid, (kxy, kconf) in entry.items():
            s = scores.setdefault(tid, {"frames": 0, "face": 0, "size": 0.0})
            s["frames"] += 1
            s["size"] += max(0.0, _score_person(kxy, kconf, shape))
            if target is not None:
                head = _head_xy(kxy, kconf)
                if head is not None and np.hypot(*(head - np.asarray(target))) < 0.12 * max(shape):
                    s["face"] += 1
    if not scores:
        return np.full((len(image_paths), 17, 3), np.nan), [[] for _ in image_paths]

    best_id = max(scores, key=lambda k: (scores[k]["face"], scores[k]["frames"],
                                         scores[k]["size"]))

    out, others = [], []
    for entry, shape in per_frame:
        h, w = shape
        if best_id in entry:
            kxy, kconf = entry[best_id]
            out.append(np.stack([kxy[:, 0] / w, kxy[:, 1] / h, kconf], axis=1))
        else:
            out.append(np.full((17, 3), np.nan))

        # Everyone else in frame, as centroid + height in normalised coordinates. Kept
        # because a play is defined partly by who else is in it -- a contested drive
        # versus an uncontested dribble is invisible when only one person is tracked.
        frame_others = []
        for tid, (kxy2, kconf2) in entry.items():
            if tid == best_id:
                continue
            vis = kconf2 > MIN_KP_CONF
            if vis.sum() < 4:
                continue
            pts = kxy2[vis]
            frame_others.append([float(pts[:, 0].mean() / w), float(pts[:, 1].mean() / h),
                                 float(np.ptp(pts[:, 1]) / h)])
        others.append(frame_others)
    return np.stack(out), others


def _head_xy(kxy, kconf):
    """Head position from whichever of nose/eyes/ears was found."""
    idx = [IDX[k] for k in ("nose", "eye_l", "eye_r", "ear_l", "ear_r")]
    vis = [i for i in idx if kconf[i] > MIN_KP_CONF]
    return kxy[vis].mean(axis=0) if vis else None


def extract_sequence(image_paths, model=None, face_targets=None):
    """Keypoints for the athlete in each frame. Returns (T, 17, 3) as x, y, conf.

    `face_targets` is an optional per-frame (x, y) in CROP PIXEL coordinates, from the
    culling pipeline's key-subject face detection. When supplied it decides which person
    is the athlete, overriding the size/centrality heuristic.

    That heuristic fails badly indoors: on basketball group_0069 a referee stands in the
    foreground, is by far the largest person in frame, and gets tracked in some frames
    while the actual player is tracked in others. The resulting scale jump was read as a
    3.56-torso-length "jump" by the airborne detector. Anchoring on the face detection
    keeps the same person throughout.
    """
    model = model or _load_model()
    results = model.predict(image_paths, verbose=False, device="mps")

    out = []
    for t, r in enumerate(results):
        kp = r.keypoints
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            out.append(np.full((17, 3), np.nan))
            continue
        xy = kp.xy.cpu().numpy()          # (n_person, 17, 2)
        conf = kp.conf.cpu().numpy() if kp.conf is not None else np.ones(xy.shape[:2])
        shape = r.orig_shape

        target = (face_targets or {}).get(t) if face_targets else None
        if target is not None:
            def dist(i):
                h = _head_xy(xy[i], conf[i])
                return float(np.hypot(*(h - np.asarray(target)))) if h is not None else 1e9
            best = min(range(len(xy)), key=dist)
            # Guard against snapping to someone on the far side of the crop.
            if dist(best) > 0.25 * max(shape):
                target = None
        if target is None:
            best = max(range(len(xy)), key=lambda i: _score_person(xy[i], conf[i], shape))
        if _score_person(xy[best], conf[best], shape) <= 0:
            out.append(np.full((17, 3), np.nan))
            continue
        # Normalise to the frame so crops of different sizes stay comparable.
        h, w = shape
        norm = np.stack([xy[best][:, 0] / w, xy[best][:, 1] / h, conf[best]], axis=1)
        out.append(norm)
    return np.stack(out)


def face_targets_in_crop(scores_json, filenames, box, cropped_paths):
    """Key-subject face centres mapped from original image pixels into crop pixels.

    Returns {frame_index: (x, y)} for frames where the pipeline found a subject face and
    it lands inside the crop. Frames without one fall back to the size/centrality rule.
    """
    import cv2

    import quality

    if not box:
        return {}
    x0, y0, bw, bh = box
    first = cv2.imread(cropped_paths[0])
    if first is None:
        return {}
    scale = first.shape[1] / float(bw)      # crop was resized after cropping

    out = {}
    for i, q in enumerate(quality.for_frames(scores_json, filenames)):
        fb = (q or {}).get("face_box")
        if not fb:
            continue
        cx = (fb["x"] + fb["width"] / 2.0 - x0) * scale
        cy = (fb["y"] + fb["height"] / 2.0 - y0) * scale
        if 0 <= cx < first.shape[1] and 0 <= cy < first.shape[0]:
            out[i] = (cx, cy)
    return out


def camera_vertical_drift(image_paths):
    """Cumulative vertical camera motion, in pixels of the cropped frame.

    Needed because the kinematic features are hip-centred, which removes camera pan but
    also removes the athlete's own vertical translation. For football that cost nothing
    -- contact and limb extension are internal to the pose. For basketball it removes
    the signal entirely: a jump shot or dunk IS vertical translation of the whole body,
    and in hip-centred coordinates it is invisible.

    Subtracting this drift from the hip's image position recovers the jump trajectory in
    roughly stabilised coordinates, so the apex becomes a maximum rather than something
    inferred from stillness.
    """
    import measure

    grays = [measure.load_gray(p, long_edge=512) for p in image_paths]
    dy = [0.0]
    for prev, cur in zip(grays, grays[1:]):
        warp, _ = measure.estimate_pan(prev, cur)
        step = 0.0 if warp is None else float(warp[1, 2])
        dy.append(dy[-1] + step)
    return dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="/Users/akshaysingh/Documents/cluster_app_final/"
                                        "Dupes Experiments/Z6III-JPEGs/scores.json")
    ap.add_argument("--sequence-id", action="append", default=[])
    ap.add_argument("--ids-file", help="newline-separated sequence ids")
    ap.add_argument("--out", default="data/pose.json")
    ap.add_argument("--long-edge", type=int, default=768)
    ap.add_argument("--crop-mode", default="face", choices=["face", "pose", "motion"])
    ap.add_argument("--track", action="store_true", default=True,
                    help="use ByteTrack for persistent subject identity")
    ap.add_argument("--no-track", dest="track", action="store_false")
    ap.add_argument("--tag", default="default",
                    help="namespace for cached crops; sequence ids collide across datasets")
    args = ap.parse_args()

    if args.ids_file:
        args.sequence_id += [l.strip() for l in open(args.ids_file) if l.strip()]
    if not args.sequence_id:
        ap.error("need --sequence-id or --ids-file")

    raw = json.load(open(args.scores))
    model = _load_model()
    ball_model = _load_ball_model()
    results = {}

    for n_done, sid in enumerate(args.sequence_id, 1):
        gi = int(sid.split("_")[1])
        frames = sorted(raw[gi], key=lambda r: (r.get("timestamp", 0), r["path"]))
        src = [f["path"] for f in frames]
        names = [Path(p).name for p in src]

        try:
            box, _ = crop.compute_box(src, args.scores, args.crop_mode)
            cropped, _ = crop.crop_sequence(
                src, ROOT / "data" / "pose_crops" / args.tag / sid, args.long_edge, box=box)
            targets = face_targets_in_crop(args.scores, names, box, cropped)
            if args.track:
                kps, others = extract_sequence_tracked(cropped, model, face_targets=targets)
            else:
                kps, others = extract_sequence(cropped, model, face_targets=targets), None
            ball = detect_ball(cropped, ball_model)
            cam_dy = camera_vertical_drift(cropped)
        except Exception as e:                      # keep a long batch alive
            print(f"{sid}: FAILED ({type(e).__name__}: {e})", flush=True)
            continue

        found = int((~np.isnan(kps[:, 0, 0])).sum())
        nball = int((~np.isnan(ball[:, 0])).sum())
        results[sid] = {"frames": names, "keypoints": kps.tolist(),
                        "ball": ball.tolist(), "camera_dy": cam_dy, "others": others,
                        "n_detected": found, "n_ball": nball, "crop_box": box}
        print(f"[{n_done}/{len(args.sequence_id)}] {sid}: pose {found}/{len(names)}, "
              f"ball {nball}/{len(names)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"keypoint_names": KP, "tag": args.tag, "sequences": results},
              open(args.out, "w"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
