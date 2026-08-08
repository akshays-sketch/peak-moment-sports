"""Context signals: is this burst actually a play, or just ordinary movement?

The measured failure mode. Contact fires on every basketball dribble because the ball
sits near a hand in every frame; extension fires on a defensive stance because a wide
stance is a genuine pose extremum. Three of three highest-confidence basketball picks
checked by eye were wrong this way. Both detectors find real extrema -- the problem is
that ordinary play contains extrema too.

What separates a play from movement is not the subject's own pose. It is context, which
is also the fourth item in the practitioner rubric "action, eyes, ball, and context
(opponents, goals, spectators)". Two computable pieces of it:

  BALL SEPARATION - during a dribble the ball oscillates near the hand and never leaves.
                    During a shot, pass or strike it arrives and then departs. So the
                    RANGE of ball-to-limb distance, not its minimum, is what says a
                    contact event happened.

  CONTEST         - a defender closing on the subject. Distance alone is weak in
                    basketball, where players are always near each other, so convergence
                    matters: the nearest opponent getting closer across the burst.

Both come from data already extracted -- the ball track and the non-subject person
tracks that ByteTrack produces anyway.
"""

import numpy as np

from pose import IDX


def _torso_scale(kps):
    xy = kps[:, :, :2].astype(float).copy()
    xy[kps[:, :, 2] < 0.3] = np.nan
    sho = np.nanmean(xy[:, [IDX["shoulder_l"], IDX["shoulder_r"]]], axis=1)
    hip = np.nanmean(xy[:, [IDX["hip_l"], IDX["hip_r"]]], axis=1)
    t = np.linalg.norm(sho - hip, axis=1)
    t = np.where(np.isfinite(t) & (t > 1e-6), t, np.nan)
    return float(np.nanmedian(t)) if np.isfinite(t).any() else np.nan


def ball_separation(ball_limb):
    """Range of the ball-to-limb distance, in torso lengths.

    Near zero means the ball stayed at the same remove for the whole burst -- a carry or
    a dribble. A large value means it arrived or left, which is what a contact event
    looks like.
    """
    v = np.array([np.nan if d is None else d for d in ball_limb], dtype=float)
    if np.isfinite(v).sum() < 2:
        return 0.0
    return float(np.nanmax(v) - np.nanmin(v))


def contest(kps, others):
    """Nearest-other-person distance in torso lengths, and how much it closes.

    Returns (min_distance, convergence). Convergence is positive when the nearest person
    ends the burst closer than they started, i.e. someone is closing on the subject.
    """
    if not others:
        return float("inf"), 0.0
    scale = _torso_scale(kps)
    if not np.isfinite(scale) or scale < 1e-6:
        return float("inf"), 0.0

    xy = kps[:, :, :2].astype(float).copy()
    xy[kps[:, :, 2] < 0.3] = np.nan
    centre = np.nanmean(xy, axis=1)

    per_frame = np.full(len(kps), np.nan)
    for t in range(min(len(kps), len(others))):
        if not np.isfinite(centre[t]).all() or not others[t]:
            continue
        d = [np.hypot(o[0] - centre[t][0], o[1] - centre[t][1]) / scale for o in others[t]]
        per_frame[t] = min(d)

    if not np.isfinite(per_frame).any():
        return float("inf"), 0.0

    idx = np.where(np.isfinite(per_frame))[0]
    first, last = per_frame[idx[0]], per_frame[idx[-1]]
    return float(np.nanmin(per_frame)), float(first - last)


def summarise(kps, others, ball_limb):
    d, conv = contest(kps, others)
    return {
        "ball_separation": round(ball_separation(ball_limb), 3),
        "nearest_other": None if not np.isfinite(d) else round(d, 2),
        "convergence": round(conv, 2),
        "n_others_max": max((len(o) for o in (others or [[]])), default=0),
    }
