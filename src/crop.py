"""Subject-region cropping for a burst (experiment #1).

Motivation, measured rather than assumed: the independently-moving subject occupies
about 10% of these frames (`subject_frac` ~0.10 on the reference burst). The other 90%
is crowd, LED boards and empty grass. That is why raising the input resolution changed
nothing -- at 2048px the player is still a tenth of the pixels, so he gains no detail,
while the crowd that confuses the sharpness judgement gains plenty.

Cropping to the action region raises effective resolution on the subject by roughly 3x
and removes the distractor background.

ONE crop box is computed for the whole sequence -- the union of the per-frame subject
boxes -- and applied identically to every frame. Per-frame boxes would re-centre the
subject in each crop and destroy the very thing being judged: how the subject moves
between frames. A shared box keeps the frames spatially registered, so motion within
the crop is real motion.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import measure
import quality

PAD_FRAC = 0.35       # generous: limb tips and the ball sit outside the motion blob
MIN_FRAC = 0.12       # never crop tighter than this fraction of the frame's long edge
MAX_FRAC = 0.85       # if the union box is bigger than this, cropping buys nothing

# Body extent expressed in head-widths, measured against the reference burst: a 133px
# face box corresponds to a player roughly 1400px tall, i.e. ~10 face-heights. The box
# is widened further because the ball is frequently a body-width away from the player.
BODY_W_FACES = 11.0
BODY_H_FACES = 12.0
# Fraction of the box height that sits ABOVE the face. 0.18 was tuned on football, where
# the ball is at the athlete's feet. Raised to 0.30 so a player reaching overhead -- a
# dunk, a block, a header -- keeps their hands and the ball inside the crop.
FACE_FROM_TOP = 0.30
# How far a face may move between consecutive frames and still be the same person.
# Generous: at ~10fps a sprinting player covers real ground. A detector hopping to a
# different player across the pitch lands well outside this.
MAX_JUMP_FACES = 6.0




def face_union_box(scores_json, filenames):
    """Crop box from the culling pipeline's own face detections.

    More reliable than motion for this footage: pan compensation leaves large residuals
    when the camera swings hard (55.9px on the reference burst), which smears the motion
    mask across the whole frame.

    The detector's `high` face is not always the same person -- when the subject is badly
    blurred it can lock onto a background player instead. Taking the MEDIAN box across
    the sequence rejects those outliers, which is exactly what happens on DSC_0008.
    """
    q = quality.for_frames(scores_json, filenames)
    dets = [(i, x["face_box"], x) for i, x in enumerate(q) if x and x.get("face_box")]
    if not dets:
        return None

    # Chain the detections through time instead of taking a median position.
    #
    # A median assumes the subject stays put. When they actually travel -- a player
    # falling, or running across frame -- the median box sits between where they started
    # and finished and clips them out of both. Measured on group_0109 that produced
    # crops that were mostly empty grass, and the kinematics were then computed on a
    # half-visible body.
    #
    # Chaining also handles the reason the median was there in the first place: on a
    # blurred frame the detector jumps to a background player, and that jump is far
    # larger than a real between-frame movement, so the continuity test rejects it.
    def centre(b):
        return np.array([b["x"] + b["width"] / 2.0, b["y"] + b["height"] / 2.0])

    def size(b):
        return max(b["width"], b["height"])

    # Seed on the most confident usable detection, falling back to the largest face.
    def seed_key(d):
        i, b, x = d
        return (quality.is_usable(x), x.get("face_score") or 0.0, size(b))

    seed = max(dets, key=seed_key)
    by_index = {i: b for i, b, _ in dets}

    kept = {seed[0]: seed[1]}
    max_jump = MAX_JUMP_FACES * size(seed[1])

    for direction in (1, -1):
        prev = seed[1]
        i = seed[0] + direction
        while 0 <= i < len(filenames):
            b = by_index.get(i)
            if b is not None and np.linalg.norm(centre(b) - centre(prev)) <= max_jump:
                kept[i] = b
                prev = b
            i += direction

    face_union_box.last_chain = sorted(kept)   # coverage, read by peak.py
    boxes = list(kept.values())
    xs0 = min(b["x"] for b in boxes)
    ys0 = min(b["y"] for b in boxes)
    xs1 = max(b["x"] + b["width"] for b in boxes)
    ys1 = max(b["y"] + b["height"] for b in boxes)
    fw = float(np.median([b["width"] for b in boxes]))
    fh = float(np.median([b["height"] for b in boxes]))
    if fw <= 0 or fh <= 0:
        return None

    # Expand the travelled face path to a body-sized region.
    cx, cy = (xs0 + xs1) / 2.0, (ys0 + ys1) / 2.0
    w = max(BODY_W_FACES * fw, (xs1 - xs0) + BODY_W_FACES * fw * 0.6)
    h = max(BODY_H_FACES * fh, (ys1 - ys0) + BODY_H_FACES * fh * 0.6)
    x0 = cx - w / 2.0
    y0 = cy - FACE_FROM_TOP * h   # face near the top; body and ball fall below
    return x0, y0, w, h


def chain_coverage(scores_json, filenames):
    """Fraction of frames in which the SAME tracked subject was detected.

    Low coverage means the sequence does not actually follow one athlete throughout --
    e.g. group_0146, where five frames show only a sideline official and a loose ball
    and the player appears in the sixth. Pose still returns a skeleton in every frame
    there, but it belongs to different people, so any extremum computed across them is
    comparing a running athlete against a standing bystander.
    """
    face_union_box.last_chain = []
    if face_union_box(scores_json, filenames) is None:
        return None          # no face detections available for this album
    return len(face_union_box.last_chain) / max(1, len(filenames))


def _clamp_box(box, W, H):
    x0, y0, w, h = box
    x0 = max(0.0, min(x0, W - 1))
    y0 = max(0.0, min(y0, H - 1))
    w = min(w, W - x0)
    h = min(h, H - y0)
    if w < 32 or h < 32:
        return None
    return tuple(round(v) for v in (x0, y0, w, h))


def _largest_box(mask):
    """Bounding box of the largest connected component of the subject mask."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    # index 0 is background
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(stats[i, k]) for k in
                  (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    return x, y, w, h


def union_box(paths):
    """Union of per-frame subject boxes, in ORIGINAL image coordinates.

    Returns (x, y, w, h) or None when no independent motion was found anywhere in the
    sequence -- in which case the caller should fall back to the uncropped frame.
    """
    grays = [measure.load_gray(p) for p in paths]
    if len(grays) < 2:
        return None

    boxes = []
    for i, cur in enumerate(grays):
        ref = grays[i - 1] if i > 0 else grays[1]
        resid, _ = measure.residual_map(ref, cur)
        box = _largest_box(measure.subject_mask(resid))
        if box:
            boxes.append(box)
    if not boxes:
        return None

    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)

    wh, ww = grays[0].shape
    # Pad, then square up loosely so the crop is not a thin sliver.
    pw, ph = (x1 - x0) * PAD_FRAC, (y1 - y0) * PAD_FRAC
    x0, x1 = x0 - pw, x1 + pw
    y0, y1 = y0 - ph, y1 + ph

    min_side = MIN_FRAC * max(ww, wh)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half_w = max((x1 - x0) / 2, min_side / 2)
    half_h = max((y1 - y0) / 2, min_side / 2)

    x0, x1 = max(0, cx - half_w), min(ww, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(wh, cy + half_h)

    if (x1 - x0) > MAX_FRAC * ww and (y1 - y0) > MAX_FRAC * wh:
        return None  # crop would cover the frame; not worth it

    # Scale from the working resolution used by measure.load_gray back to the original.
    probe = measure.imread_oriented(paths[0], cv2.IMREAD_REDUCED_GRAYSCALE_8)
    orig_w = probe.shape[1] * 8
    s = orig_w / ww
    return tuple(round(v * s) for v in (x0, y0, x1 - x0, y1 - y0))


SCOUT_LONG_EDGE = 1280   # resolution for the first, subject-locating pose pass
POSE_PAD_FRAC = 0.25


def pose_union_box(paths):
    """Crop box from a low-resolution pose pass. No dependence on scores.json.

    Two reasons this exists alongside the face route:

    1. Footage that has not been through the culling pipeline has no face boxes, so the
       face route has no input at all.
    2. The face route anchors the box with only 18% of its height above the face, which
       is fine when the ball is at a footballer's feet and wrong the moment an athlete
       reaches above their head -- a dunk, a block, a serve. A box grown from the
       KEYPOINTS includes raised arms by construction.

    Subject choice mirrors the face chain: seed on the most prominent person, then walk
    outward accepting only plausible frame-to-frame movement.
    """
    import pose as pose_mod

    kps = pose_mod.extract_sequence(paths)          # (T,17,3), normalised to each frame
    probe = measure.imread_oriented(paths[0], cv2.IMREAD_REDUCED_GRAYSCALE_8)
    W, H = probe.shape[1] * 8, probe.shape[0] * 8

    boxes = {}
    for t in range(len(kps)):
        vis = kps[t, :, 2] > 0.3
        if vis.sum() < 5:
            continue
        xs, ys = kps[t, vis, 0] * W, kps[t, vis, 1] * H
        boxes[t] = (xs.min(), ys.min(), xs.max(), ys.max())
    if not boxes:
        return None

    def area(b):
        return (b[2] - b[0]) * (b[3] - b[1])

    def centre(b):
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    seed_t = max(boxes, key=lambda t: area(boxes[t]))
    kept = {seed_t: boxes[seed_t]}
    max_jump = MAX_JUMP_FACES * 0.35 * max(boxes[seed_t][2] - boxes[seed_t][0],
                                           boxes[seed_t][3] - boxes[seed_t][1])
    for direction in (1, -1):
        prev, t = boxes[seed_t], seed_t + direction
        while 0 <= t < len(kps):
            b = boxes.get(t)
            if b is not None and np.linalg.norm(centre(b) - centre(prev)) <= max_jump:
                kept[t] = b
                prev = b
            t += direction

    xs0 = min(b[0] for b in kept.values())
    ys0 = min(b[1] for b in kept.values())
    xs1 = max(b[2] for b in kept.values())
    ys1 = max(b[3] for b in kept.values())

    pw, ph = (xs1 - xs0) * POSE_PAD_FRAC, (ys1 - ys0) * POSE_PAD_FRAC
    pose_union_box.last_chain = sorted(kept)
    return xs0 - pw, ys0 - ph, (xs1 - xs0) + 2 * pw, (ys1 - ys0) + 2 * ph


def compute_box(paths, scores_json=None, mode="face"):
    """Crop box for a sequence.

    `pose`   - two-pass, self-contained; needed for footage without scores.json and for
               sports where the athlete reaches above their head.
    `face`   - uses the culling pipeline's face boxes.
    `motion` - pan-compensated frame differencing.
    """
    probe = measure.imread_oriented(paths[0], cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if probe is None:
        raise FileNotFoundError(paths[0])
    W, H = probe.shape[1] * 8, probe.shape[0] * 8

    box = None
    if mode == "pose":
        raw = pose_union_box(paths)
        box = _clamp_box(raw, W, H) if raw else None
    if box is None and mode == "face" and scores_json:
        raw = face_union_box(scores_json, [Path(p).name for p in paths])
        box = _clamp_box(raw, W, H) if raw else None
    if box is None:
        box = union_box(paths)  # motion fallback
    if box and box[2] > MAX_FRAC * W and box[3] > MAX_FRAC * H:
        return None, (W, H)
    return box, (W, H)


def crop_sequence(paths, out_dir, long_edge, box=None):
    """Apply one crop box to every frame; returns the written paths and the box used."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    box = box if box is not None else union_box(paths)
    written = []
    for p in paths:
        img = measure.imread_oriented(p)
        if img is None:
            raise FileNotFoundError(p)
        if box:
            x, y, w, h = box
            H, W = img.shape[:2]
            img = img[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
        h, w = img.shape[:2]
        s = long_edge / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        dst = out_dir / Path(p).name
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        written.append(str(dst))
    return written, box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="/Users/akshaysingh/Documents/cluster_app_final/"
                                        "Dupes Experiments/Z6III-JPEGs/scores.json")
    ap.add_argument("--sequence-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--long-edge", type=int, default=1024)
    ap.add_argument("--mode", default="face", choices=["face", "motion"])
    args = ap.parse_args()

    gi = int(args.sequence_id.split("_")[1])
    group = json.load(open(args.scores))[gi]
    frames = sorted(group, key=lambda r: (r.get("timestamp", 0), r["path"]))
    paths = [f["path"] for f in frames]

    box, (W, H) = compute_box(paths, args.scores, args.mode)
    written, box = crop_sequence(paths, args.out_dir, args.long_edge, box=box)
    if box:
        frac = (box[2] * box[3]) / (W * H)
        print(f"box={box} covering {frac:.1%} of frame -> {1/frac:.1f}x subject magnification")
    else:
        print("no crop (no subject located, or box covers the frame)")
    print(f"wrote {len(written)} frames to {args.out_dir}")


if __name__ == "__main__":
    main()
