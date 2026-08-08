"""Peak-moment selection from pose + ball kinematics, with blur gating.

Replaces the VLM as the frame-level decision maker. Measured reason: across a 12-group
pilot the 7B VLM returned linear ramps peaking on the last frame in 9/12 sequences, and
called every action "moment of contact" -- it was emitting a template, not scoring.

DECISION STRUCTURE
------------------
Each of the three peak types from the practitioner research has its own detector, and
each will happily fire on a sequence where its type does not apply. So the types are
resolved by a HIERARCHY WITH EVIDENCE THRESHOLDS rather than by picking whichever
detector shouts loudest -- on group_0330 the loudest was contact (a player stepping over
a fallen opponent) while the real peak was a leg-raise, i.e. extension.

  1. Is there any action at all?    Low motion across the whole burst -> "none".
                                    (A jogging burst has a velocity extremum every
                                    stride; without this gate every one becomes a peak.)
  2. Ball near a foot/hand?         -> B, contact. Peak = minimum ball-to-limb distance.
  3. Strong extension extremum?     -> C, maximal extension.
  4. Clear stillness minimum        -> A, ballistic apex.
     bracketed by motion?
  5. Otherwise                      -> none, with a low-confidence best-available pick.

Quality never enters the peak score. Blur gating is applied afterwards from the existing
pipeline's dedicated model, which is more reliable on that axis than anything here.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import context
import kinematics
import quality
from pose import IDX

ROOT = Path(__file__).resolve().parent.parent

# Thresholds are in normalised, torso-relative units so they transfer across framing.
MIN_ACTION_MOTION = 0.12   # mean pose_delta below this = nothing is happening
CONTACT_DIST = 0.55        # ball within this many torso-lengths of a limb = contact
EXTENSION_Z = 1.0          # z-score a extension extremum must clear
STILLNESS_Z = 1.0          # z-score a stillness minimum must clear
LIMB_KEYS = ["ankle_l", "ankle_r", "wrist_l", "wrist_r"]
# Share of frames in which the tracked subject's face must be found. Deliberately low:
# face detection is a proxy for subject PRESENCE and a player with their back to camera
# has no detectable face, so a high bar demotes perfectly good sequences. Measured
# coverage runs 0.33-0.60 on sequences that do follow one athlete, against 0.17 on
# group_0146 where the player appears in one frame of six.
MIN_SUBJECT_COVERAGE = 0.25
# Hip rise, in torso lengths, that counts as leaving the ground. One torso length is a
# big jump; this is set below that so a jump shot qualifies but a stride does not.
AIRBORNE_SPAN = 0.55
# Per-burst maximum expression score above which a burst with no kinematic peak is
# treated as a REACTION rather than as nothing. Practitioner sources are consistent that
# celebrations and dejection are prime keepers precisely because they sit outside the
# play -- "some of the most emotionally charged moments happen before or after the main
# action". Treating those bursts as "no peak" throws away the frames photographers most
# want. 6.0 sits above the 75th percentile of per-burst max emotion in both sports.
EMOTION_MIN = 6.0
# A contact event requires the ball to ARRIVE or LEAVE, not merely to be near a limb.
# During a dribble the ball sits near the hand in every frame, so its minimum distance is
# small while its range is not -- which is why contact fired on ordinary dribbling.
BALL_SEPARATION_MIN = 0.40
# A defender counts as contesting when they are this close (torso lengths) and closing.
# Proximity alone is meaningless in basketball, where players are always near each other.
CONTEST_DIST = 3.0
CONTEST_CLOSING = 0.30
# Ball within this many torso lengths counts as "in the picture with the athlete", even
# when it is not a contact event. Reviewer feedback: a frame showing peak body position
# with no ball loses to a frame with slightly less extreme body position and the ball.
# Tightened from 2.0 after review -- at 2.0 a ball lying on the floor several feet away
# counted as "in shot", which is not what the criterion means.
BALL_NEAR = 1.2


def _ball_limb_distance(kps, ball):
    """Distance from the ball to the nearest foot/hand, in torso lengths."""
    p = kinematics._normalise(kps)
    T = len(p)
    xy = kps[:, :, :2].astype(float)
    conf = kps[:, :, 2]

    mid_hip = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]]], axis=1)
    mid_sho = np.nanmean(xy[:, [IDX["shoulder_l"], IDX["shoulder_r"]]], axis=1)
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)

    out = np.full(T, np.nan)
    for t in range(T):
        if not np.isfinite(ball[t, 0]) or not np.isfinite(torso[t]) or torso[t] < 1e-6:
            continue
        d = []
        for k in LIMB_KEYS:
            i = IDX[k]
            if conf[t, i] > 0.3:
                d.append(np.linalg.norm(xy[t, i] - ball[t, :2]) / torso[t])
        if d:
            out[t] = min(d)
    return out


def _finite(score):
    """Replace NaN/inf with the lowest finite value so downstream maths stays defined."""
    s = np.asarray(score, dtype=float).copy()
    ok = np.isfinite(s)
    if not ok.any():
        return np.zeros(len(s))
    s[~ok] = s[ok].min()
    return s


def _soft_curve(score, sharpness=1.5):
    """Turn a per-frame score into a normalised curve for distillation targets (§6)."""
    s = _finite(score)
    sd = s.std()
    if sd < 1e-9:
        return np.full(len(s), 1.0 / len(s))
    e = np.exp(sharpness * np.clip((s - s.mean()) / sd, -20, 20))
    return e / e.sum()


def analyse(seq):
    """Peak type, per-frame curve and pick for one sequence."""
    kps = np.array(seq["keypoints"])
    ball = np.array(seq.get("ball", [[np.nan] * 3] * len(kps)))
    f = kinematics.features(kps, seq.get("camera_dy"))
    s = kinematics.turning_point_scores(f)
    T = len(kps)

    motion = float(np.nanmean(f["pose_delta"])) if np.isfinite(f["pose_delta"]).any() else 0.0
    ext_z = s["C_extension"]
    still_z = s["A_apex"]
    bl = _ball_limb_distance(kps, ball)
    ctx = context.summarise(kps, seq.get("others"),
                            [None if not np.isfinite(x) else float(x) for x in bl])
    contested = (ctx["nearest_other"] is not None
                 and ctx["nearest_other"] < CONTEST_DIST
                 and ctx["convergence"] > CONTEST_CLOSING)
    ball_present = np.isfinite(bl).any() and np.nanmin(bl) < CONTACT_DIST * 1.6

    reason, peak_type, score = None, "none", None

    # Airborne test runs BEFORE contact. In basketball the ball is within a hand's reach
    # on every dribble frame, so the contact branch would fire on the whole sequence and
    # a dunk would never reach the apex test. Being off the ground is the stronger and
    # rarer signal, so it wins when present. This is not a basketball special case --
    # it is equally right for a header, a diving save, or a spike.
    # Airborne is only decidable when the feet are actually visible in most of the burst.
    jump = f["ground_clearance"]
    feet_seen = int(np.isfinite(jump).sum())
    jump_span = (float(np.nanmax(jump) - np.nanmin(jump))
                 if feet_seen >= max(3, int(0.6 * T)) else 0.0)

    if motion < MIN_ACTION_MOTION:
        reason = f"mean pose change {motion:.3f} < {MIN_ACTION_MOTION} (no action)"
        score = ext_z  # best-available, low confidence

    elif T >= 3 and jump_span > AIRBORNE_SPAN:
        peak_type = "A"
        reason = f"airborne: feet rise {jump_span:.2f} torso lengths"
        score = still_z

    elif (np.isfinite(bl).any() and np.nanmin(bl) < CONTACT_DIST
          and ctx["ball_separation"] >= BALL_SEPARATION_MIN):
        peak_type = "B"
        reason = (f"ball reaches {np.nanmin(bl):.2f} torso of a limb and separates by "
                  f"{ctx['ball_separation']:.2f}")
        # Nearer ball = higher. Frames with no ball get the worst finite value rather
        # than -inf, which would blow up the softmax.
        worst = np.nanmax(bl)
        score = -np.where(np.isfinite(bl), bl, worst)

    elif T < 3:
        # A turning point needs neighbours on both sides. With two frames every z-score
        # is +-1 by construction, so the extension and stillness detectors would fire on
        # every such sequence citing a meaningless "extremum". Ball distance is absolute
        # and stays valid at n=2, which is why contact is tested before this guard.
        reason = f"only {T} frames: no turning point defined without neighbours"
        score = np.zeros(T)  # leave the choice entirely to the blur gate

    elif (np.isfinite(ext_z).any() and np.nanmax(ext_z) > EXTENSION_Z
          and (ball_present or contested)):
        peak_type = "C"
        why = "ball in play" if ball_present else (
            f"defender closing to {ctx['nearest_other']:.1f} torso")
        reason = f"extension extremum z={np.nanmax(ext_z):.2f}, {why}"
        score = ext_z

    elif (np.isfinite(still_z).any() and np.nanmax(still_z) > STILLNESS_Z
          and (ball_present or contested)):
        # Needs the same play evidence as extension. This is the weakest detector in the
        # ladder -- "momentarily still" is true of almost any burst at some frame -- so
        # without a gate it simply absorbs whatever the tightened B and C branches reject.
        # Ungated it produced 64 of 71 football "apex" calls at a median feet-rise of
        # 0.20 torso lengths, well under the airborne threshold: a cascade, not apexes.
        peak_type = "A"
        reason = f"stillness minimum z={np.nanmax(still_z):.2f}, ball or contest present"
        score = still_z

    else:
        reason = ("no detector cleared its threshold"
                  if (ball_present or contested)
                  else "ordinary movement: no ball in play and nobody contesting")
        score = ext_z

    score = _finite(score)
    pick = int(np.argmax(score))

    # Confidence: how far the winner stands clear of the runner-up, in curve mass.
    curve = _soft_curve(score)
    top2 = np.sort(curve)[-2:] if T > 1 else np.array([0.0, 1.0])
    confidence = 0.0 if peak_type == "none" else float(round(100 * (top2[1] - top2[0]) /
                                                             max(top2[1], 1e-9)))

    return {
        "peak_type": peak_type,
        "reason": reason,
        "raw_score": score.tolist(),
        "curve": curve.tolist(),
        "argmax": pick,
        "confidence": confidence,
        "motion": round(motion, 4),
        "min_ball_limb": None if not np.isfinite(bl).any() else round(float(np.nanmin(bl)), 3),
        "context": ctx,
        "contested": bool(contested),
        "ball_present": bool(ball_present),
        "ball_limb": [None if not np.isfinite(x) else round(float(x), 3) for x in bl],
        "features": {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v]
                     for k, v in f.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose_all.json")
    ap.add_argument("--scores", default="/Users/akshaysingh/Documents/cluster_app_final/"
                                        "Dupes Experiments/Z6III-JPEGs/scores.json")
    ap.add_argument("--out", default="data/peak_labels.json")
    args = ap.parse_args()

    import crop

    data = json.load(open(args.pose))["sequences"]
    out = []
    for sid, seq in data.items():
        a = analyse(seq)
        names = seq["frames"]

        # If the tracked subject is absent from much of the sequence, the frames are not
        # comparable and any extremum across them is spurious. Demote to quality.
        coverage = crop.chain_coverage(args.scores, names)
        if coverage is not None and coverage < MIN_SUBJECT_COVERAGE:
            a["peak_type"] = "none"
            a["reason"] = (f"subject tracked in only {coverage:.0%} of frames; "
                           f"frames are not comparable")
            a["raw_score"] = [0.0] * len(names)
            a["curve"] = [1.0 / len(names)] * len(names)
            a["confidence"] = 0.0

        q = quality.for_frames(args.scores, names)

        # A burst with no kinematic peak but a strong expression is a reaction shot, not
        # a miss. Reclassify rather than discard, and score it on expression.
        emotion = [(x or {}).get("emotion") or 0.0 for x in q]
        if a["peak_type"] == "none" and max(emotion) >= EMOTION_MIN:
            a["peak_type"] = "E"
            a["reason"] = f"no peak action, but expression scores {max(emotion):.1f}"
            a["raw_score"] = list(emotion)
            a["curve"] = _soft_curve(np.array(emotion)).tolist()
            a["argmax"] = int(np.argmax(emotion))
            a["confidence"] = 0.0  # a reaction is a different keeper, not a peak

        n = len(names)
        kps_arr = np.array(seq["keypoints"])

        # --- per-frame keeper properties -------------------------------------------
        # Image sharp enough to use at all.
        img_ok = [quality.is_usable(x) if x else True for x in q]
        # The subject's own face readable: head keypoints toward camera AND the culling
        # pipeline found a face for them. Reviewer feedback was that the key player's
        # face is covered in too many picks, so both signals must agree, not either.
        # Two grades of "the face reads". The pose test alone was far too lenient: COCO
        # infers occluded keypoints, so players with heads turned away or looking down
        # still scored as face-visible. The culling pipeline's own Frontal/NotFrontal
        # judgement is the stricter and more reliable signal, so it forms the top grade
        # and the keypoint test becomes the fallback.
        pose_face = kinematics.face_visible(kps_arr).tolist()
        face_frontal = [bool(pose_face[i] and (q[i] or {}).get("face_pose") == "Frontal")
                        for i in range(n)]
        face_vis = [bool(pose_face[i] and (q[i] or {}).get("has_subject_face"))
                    for i in range(n)]
        face_tier = [quality.face_sharpness_tier(x) for x in q]
        eyes = [quality.eyes_tier(x) for x in q]
        # Ball proximity as three grades rather than a yes/no contact test.
        bl = a["ball_limb"]
        ball_tier = [2 if (d is not None and d < CONTACT_DIST)
                     else (1 if (d is not None and d < BALL_NEAR) else 0) for d in bl]

        # --- relaxing ladder ---------------------------------------------------------
        # Each requirement is dropped only when nothing satisfies it, so the three
        # reviewer-reported faults cannot be outvoted by a strong peak score. Order of
        # sacrifice: the ball goes first, then face sharpness, then face visibility,
        # then image sharpness -- an unusable frame is the last resort, never a choice.
        # Frontal face is the top requirement, as in the version the reviewer preferred.
        # Within each face block, a SHARP face is now tried before the ball: previously
        # "frontal + ball" sat above "frontal + sharp face", so a blurred face holding
        # the ball beat a sharp face without it, and blur was the most-reported fault.
        LEVELS = [
            ("frontal face, sharp face, ball in shot",
             lambda i: img_ok[i] and face_frontal[i] and face_tier[i] >= 1 and ball_tier[i] >= 1),
            ("frontal face, sharp face",
             lambda i: img_ok[i] and face_frontal[i] and face_tier[i] >= 1),
            # When no frontal frame has a sharp face, a slightly-turned SHARP face is
            # tried before a frontal BLURRED one -- blur is the more damaging fault.
            ("face readable, sharp face, ball in shot",
             lambda i: img_ok[i] and face_vis[i] and face_tier[i] >= 1 and ball_tier[i] >= 1),
            ("face readable, sharp face",
             lambda i: img_ok[i] and face_vis[i] and face_tier[i] >= 1),
            ("frontal face, ball in shot (face soft)",
             lambda i: img_ok[i] and face_frontal[i] and ball_tier[i] >= 1),
            ("frontal face",
             lambda i: img_ok[i] and face_frontal[i]),
            ("face readable, ball in shot (face soft)",
             lambda i: img_ok[i] and face_vis[i] and ball_tier[i] >= 1),
            ("face readable",
             lambda i: img_ok[i] and face_vis[i]),
            ("sharp image only (face never readable)",
             lambda i: img_ok[i]),
            ("nothing clean available",
             lambda i: True),
        ]
        for gate_level, ok in LEVELS:
            cand = [i for i in range(n) if ok(i)]
            if cand:
                break
        usable = [ok(i) for i in range(n)]

        degenerate = len(set(a["raw_score"])) <= 1

        def rank(i):
            x = q[i] or {}
            # Within a rung the ball requirement is already satisfied, so preferring a
            # sharp face outranks upgrading contact-vs-nearby. Ordered the other way, a
            # blurred face at true contact beat a sharp face with the ball merely in shot.
            base = (face_frontal[i], face_tier[i], ball_tier[i], eyes[i])
            if degenerate:
                return base + (x.get("rating") or 0, x.get("face_score") or 0.0)
            return base + (a["raw_score"][i], x.get("image_blur_score") or 0.0)

        gated = max(cand, key=rank)
        tiebreak = "pipeline rating (kinematics undecided)" if degenerate else None
        blur_ok, face_ok, contact_ok = img_ok, face_vis, [t >= 2 for t in ball_tier]

        masked = [c if usable[i] else 0.0 for i, c in enumerate(a["curve"])]
        tot = sum(masked)
        target = [m / tot for m in masked] if tot > 0 else [1 / len(names)] * len(names)

        out.append({
            "sequence_id": sid,
            "subject_coverage": None if coverage is None else round(coverage, 2),
            "frames": names,
            "n_frames": len(names),
            "peak_type": a["peak_type"],
            "reason": a["reason"] + (f"; tiebreak on {tiebreak}" if tiebreak else ""),
            "decided_by": "quality" if degenerate else "kinematics",
            "curve": a["curve"],
            "target_curve": target,
            "usable": usable,
            "blur_ok": blur_ok,
            "face_ok": face_ok,
            "face_frontal": face_frontal,
            "gate_level": gate_level,
            "context": a["context"],
            "contested": a["contested"],
            "ball_contact": contact_ok,
            "ball_tier": ball_tier,
            "pick_has_ball": contact_ok[gated],
            "face_tier": face_tier,
            "eyes_tier": eyes,
            "emotion": emotion,
            "pick_eyes_tier": eyes[gated],
            "pick_face_tier": face_tier[gated],
            "argmax_raw": a["argmax"],
            "pick_index": gated,
            "pick_filename": names[gated],
            "gate_changed_pick": gated != a["argmax"],
            "confidence": a["confidence"],
            "motion": a["motion"],
            "min_ball_limb": a["min_ball_limb"],
            "n_pose_detected": seq.get("n_detected"),
            "n_ball_detected": seq.get("n_ball"),
            "features": a["features"],
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"method": "pose+ball kinematics, blur-gated",
               "pose_model": "yolo11n-pose", "ball_model": "yolo11n",
               "n_sequences": len(out), "sequences": out}, open(args.out, "w"), indent=2)

    from collections import Counter
    print(f"{len(out)} sequences -> {args.out}")
    print("peak_type:", dict(Counter(o["peak_type"] for o in out)))
    print("gate changed pick:", sum(o["gate_changed_pick"] for o in out))


if __name__ == "__main__":
    main()
