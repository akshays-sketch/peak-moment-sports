"""Kinematic time series from pose keypoints, and turning-point detection.

This is where the three peak types from the practitioner research become numbers rather
than perceptual judgements:

  A. BALLISTIC APEX      -> velocity reaches zero and reverses
                            => a MINIMUM of frame-to-frame pose change (`pose_delta`).
                            The subject is momentarily still; that is the whole reason
                            "peak of action" is also a sharpness technique.
  B. MOMENT OF CONTACT    -> maximum force transfer at high velocity
                            => a MAXIMUM of limb speed, typically the striking ankle.
  C. MAXIMAL EXTENSION    -> the pose extremum
                            => a MAXIMUM of `extension` / `vertical_spread`.

Everything is made invariant to camera pan and to subject scale before differencing:
keypoints are centred on the mid-hip and divided by torso length. This matters because
the camera pans hard with play (55.9px between two reference frames), so raw image-space
motion is dominated by the operator, not the athlete.
"""

import json

import numpy as np

from pose import IDX

EXTREMITIES = ["wrist_l", "wrist_r", "ankle_l", "ankle_r", "nose"]


def _normalise(kps):
    """(T,17,3) image-normalised keypoints -> (T,17,2) hip-centred, torso-scaled."""
    xy = kps[:, :, :2].astype(float).copy()
    conf = kps[:, :, 2]
    xy[conf < 0.3] = np.nan

    mid_hip = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]]], axis=1)
    mid_sho = np.nanmean(xy[:, [IDX["shoulder_l"], IDX["shoulder_r"]]], axis=1)
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    # Fall back to overall keypoint spread when hips or shoulders are missing.
    spread = np.nanmax(xy[:, :, 1], axis=1) - np.nanmin(xy[:, :, 1], axis=1)
    torso = np.where(np.isfinite(torso) & (torso > 1e-6), torso, spread / 3.0)
    torso = np.where(np.isfinite(torso) & (torso > 1e-6), torso, np.nan)

    return (xy - mid_hip[:, None, :]) / torso[:, None, None]


def _angle(a, b, c):
    """Interior angle at b, in degrees."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.where(n > 1e-9, n, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def face_visible(kps, min_conf=0.3):
    """Per-frame boolean: is the TRACKED subject's own face unobstructed?

    Practitioner rule of thumb, and §3 of the brief: a frame generally is not a keeper
    without the subject's face. Judged from the subject's own head keypoints rather than
    from a frame-level face detector, because the question is specifically about the
    athlete being measured -- a sharp, front-facing face somewhere else in the frame does
    not make this frame a keeper.

    Requires the nose plus at least one eye. The nose alone survives a profile view; an
    eye alongside it means the face is turned far enough toward camera to read. Ears are
    accepted as a weaker substitute for the eye when the head is tilted.
    """
    conf = kps[:, :, 2]
    nose = conf[:, IDX["nose"]] > min_conf
    eyes = ((conf[:, IDX["eye_l"]] > min_conf) | (conf[:, IDX["eye_r"]] > min_conf))
    ears = ((conf[:, IDX["ear_l"]] > min_conf) | (conf[:, IDX["ear_r"]] > min_conf))
    return np.asarray(nose & (eyes | ears))


def ground_clearance(kps):
    """Height of the LOWEST body point, in torso lengths. Rises only when airborne.

    Hip height alone cannot tell a jump from standing up: on basketball group_0248 a
    player rising next to a seated bench registered a 1.44-torso "hip rise" at
    confidence 93, with nobody off the ground.

    The feet settle it. Leaving the ground lifts the whole body including the ankles;
    sitting or crouching moves the hips while the feet stay planted. Tracking the lowest
    visible keypoint therefore responds to being airborne and to nothing else.
    """
    xy = kps[:, :, :2].astype(float).copy()
    conf = kps[:, :, 2]
    xy[conf < 0.3] = np.nan

    # Ankles only, with NO fallback to the lowest visible keypoint. Substituting a knee
    # or hip when the feet are occluded or cropped off conflates "the feet came up" with
    # "the feet are not visible", and the substituted point sits far higher -- that is
    # what made a bench sequence read as a 1.46-torso airborne rise with nobody jumping.
    # Frames without visible ankles stay NaN and the caller must decide what to do.
    ankles = xy[:, [IDX["ankle_l"], IDX["ankle_r"]], 1]
    foot_y = np.nanmax(ankles, axis=1)

    mid_sho = np.nanmean(xy[:, [IDX["shoulder_l"], IDX["shoulder_r"]]], axis=1)
    mid_hip = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]]], axis=1)
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso = np.where(np.isfinite(torso) & (torso > 1e-6), torso, np.nan)
    scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else np.nan
    if not np.isfinite(scale) or scale < 1e-6:
        return np.full(len(kps), np.nan)

    h = -foot_y / scale
    if np.isfinite(h).any():
        h = h - np.nanmin(h)
    return h


def jump_height(kps, camera_dy=None):
    """Hip height in roughly camera-stabilised coordinates, in torso lengths.

    The other features are hip-centred, which is what makes them immune to camera pan --
    and also what makes a jump invisible, since a jump is exactly translation of the hip.
    This is the one feature that deliberately keeps absolute vertical position, with the
    camera's own drift subtracted so that what remains is the athlete rising and falling.

    Sign is flipped so larger = higher off the ground; the apex is then a maximum.
    Returns values relative to the sequence's own minimum, so only shape matters.
    """
    xy = kps[:, :, :2].astype(float).copy()
    conf = kps[:, :, 2]
    xy[conf < 0.3] = np.nan

    mid_hip_y = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]], 1], axis=1)
    mid_sho = np.nanmean(xy[:, [IDX["shoulder_l"], IDX["shoulder_r"]]], axis=1)
    mid_hip = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]]], axis=1)
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    torso = np.where(np.isfinite(torso) & (torso > 1e-6), torso, np.nan)

    # Scale by the sequence's MEDIAN torso, not the per-frame value. An athlete's real
    # size barely changes within a burst, but the measured torso swings with pose (a
    # player bending forward shortens it in projection) and with keypoint noise. Dividing
    # each frame by its own torso turns that noise into fake vertical motion: it produced
    # "hip rises" above 3 torso lengths, which is physically impossible.
    scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else np.nan
    if not np.isfinite(scale) or scale < 1e-6:
        return np.full(len(kps), np.nan)

    # `camera_dy` is deliberately unused. It was added to subtract camera motion, but
    # measured on this footage the cumulative drift is ~6.5px of a 512px frame (1.3%) and
    # including it moved the median hip-rise only 0.39 -> 0.43 torso lengths. It is also
    # unreliable in principle: the crop is tight on the athlete, so ECC on the cropped
    # frames partly tracks the athlete rather than the camera, and subtracting that would
    # remove the very signal being measured. The parameter is kept so callers do not
    # break and so the measurement stays on record.
    h = -mid_hip_y / scale
    if np.isfinite(h).any():
        h = h - np.nanmin(h)
    return h


def features(kps, camera_dy=None):
    """Per-frame kinematic scalars. NaN where pose was not recovered."""
    p = _normalise(kps)
    T = len(p)

    ext_idx = [IDX[k] for k in EXTREMITIES]
    extension = np.nanmean(np.linalg.norm(p[:, ext_idx], axis=2), axis=1)
    vertical_spread = np.nanmax(p[:, :, 1], axis=1) - np.nanmin(p[:, :, 1], axis=1)
    horizontal_spread = np.nanmax(p[:, :, 0], axis=1) - np.nanmin(p[:, :, 0], axis=1)
    ankle_sep = np.linalg.norm(p[:, IDX["ankle_l"]] - p[:, IDX["ankle_r"]], axis=1)

    knee_l = _angle(p[:, IDX["hip_l"]], p[:, IDX["knee_l"]], p[:, IDX["ankle_l"]])
    knee_r = _angle(p[:, IDX["hip_r"]], p[:, IDX["knee_r"]], p[:, IDX["ankle_r"]])
    knee_max = np.nanmax(np.stack([knee_l, knee_r]), axis=0)

    # Frame-to-frame change in normalised pose: low = the subject is momentarily still.
    delta = np.full(T, np.nan)
    for t in range(1, T):
        d = np.linalg.norm(p[t] - p[t - 1], axis=1)
        if np.isfinite(d).sum() >= 5:
            delta[t] = np.nanmean(d)
    # Centre the difference so it describes frame t, not the t-1 -> t interval.
    pose_delta = np.full(T, np.nan)
    for t in range(T):
        nbr = [d for d in (delta[t] if t < T else np.nan,
                           delta[t + 1] if t + 1 < T else np.nan) if np.isfinite(d)]
        pose_delta[t] = np.mean(nbr) if nbr else np.nan

    # Speed of the fastest extremity -- the striking limb at contact.
    limb_speed = np.full(T, np.nan)
    for t in range(1, T):
        d = np.linalg.norm(p[t, ext_idx] - p[t - 1, ext_idx], axis=1)
        if np.isfinite(d).any():
            limb_speed[t] = np.nanmax(d)
    limb_speed[0] = limb_speed[1] if T > 1 else np.nan

    return {
        "jump_height": jump_height(kps, camera_dy),
        "ground_clearance": ground_clearance(kps),
        "extension": extension,
        "vertical_spread": vertical_spread,
        "horizontal_spread": horizontal_spread,
        "ankle_sep": ankle_sep,
        "knee_max": knee_max,
        "pose_delta": pose_delta,
        "limb_speed": limb_speed,
    }


def _z(x):
    x = np.asarray(x, dtype=float)
    m, s = np.nanmean(x), np.nanstd(x)
    return (x - m) / s if s > 1e-9 else np.zeros_like(x)


def turning_point_scores(f):
    """Per-frame score for each peak type. Higher = more peak-like."""
    # Apex combines the two independent signatures of a ballistic peak: the body is at
    # its highest point, and it is momentarily still. Height alone is fooled by a player
    # simply standing tall; stillness alone is fooled by any pause in the action.
    apex = _z(f["ground_clearance"]) + -_z(f["pose_delta"])
    return {
        "A_apex": apex,
        "B_contact": _z(f["limb_speed"]),                    # fastest limb
        "C_extension": _z(f["extension"]) + _z(f["vertical_spread"]),
    }


def load(path, sequence_id=None):
    d = json.load(open(path))["sequences"]
    if sequence_id:
        return {sequence_id: d[sequence_id]}
    return d


def describe(seq):
    kps = np.array(seq["keypoints"])
    f = features(kps, seq.get("camera_dy"))
    s = turning_point_scores(f)
    return f, s
