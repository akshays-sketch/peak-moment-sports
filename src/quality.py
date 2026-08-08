"""Per-frame quality signals from the existing culling pipeline's scores.json.

The VLM is unreliable at judging whether the athlete is sharp -- it reads a crisp crowd
behind a blurred player as a sharp frame, and that survives higher resolution and
explicit comparative prompting. A dedicated blur model already produces this judgement
and gets the reference burst right, so quality is taken from there and the VLM is left
to do only the peak-moment reasoning.

Field notes, from validating against the reference burst:

  properties.is_blur        - correct on the reference burst. Primary gate.
  face_batch.high[0]        - the key subject. `blur_class` in {Sharp, Blur} and
                              `blur_classification` (higher = sharper) both separate
                              DSC_0008 from DSC_0007/0009 cleanly.
  face_batch.low[...]       - crowd faces, hundreds per frame. Ignored.
  scores.image_blur_score   - NOT discriminative here (9.07/8.91/8.26 across the three
                              reference frames, with the sharpest frame scoring lowest).
                              Carried through for reference but not used for gating.
  properties.rating         - the pipeline's own verdict, 32 for keepers vs 4 for the
                              blurred frame. Useful as a cross-check, not as the gate.
"""

import json
import os
from functools import lru_cache


def _subject_face(rec):
    """The key subject's face entry, or None. `high` is the confident band."""
    faces = (rec.get("face_batch") or {}).get("high") or []
    if not faces:
        return None
    # More than one confident face happens; take the highest-scoring.
    return max(faces, key=lambda f: f.get("scores", {}).get("face_score", 0))


def extract(rec):
    """Flatten one image record into the quality signals we actually use."""
    props = rec.get("properties") or {}
    scores = rec.get("scores") or {}
    face = _subject_face(rec)
    fs = (face or {}).get("scores", {})

    return {
        "is_blur": bool(props.get("is_blur", False)),
        "rating": props.get("rating"),
        "is_selected": bool(props.get("is_selected", False)),
        "dominant_pose": props.get("dominant_pose"),
        "exposure_warning": bool(props.get("exposure", False)),
        "image_blur_score": scores.get("image_blur_score"),
        "face_batch_score": scores.get("face_batch_score"),
        # Subject-face signals; None when no confident face was found.
        "face_blur_class": fs.get("blur_class") or None,
        "face_blur_classification": fs.get("blur_classification"),
        "face_score": fs.get("face_score"),
        "face_pose": fs.get("pose_ce") or None,
        "closed_eyes": fs.get("closed_eye_class") or None,
        "emotion": fs.get("emotion"),
        "has_subject_face": face is not None,
        # Full-resolution image coordinates. Note the `high` face is not guaranteed to
        # be the same person across a sequence -- when the subject is badly blurred the
        # detector can lock onto a background player, so consumers should treat these
        # robustly (see crop.face_union_box).
        "face_box": (face or {}).get("bounding_box"),
    }


# Floor on the continuous image sharpness score, below which a frame counts as
# destroyed regardless of the boolean flag. Higher is sharper: the mean is 8.00 for
# frames flagged is_blur against 8.77 for the rest in football, 8.39 vs 8.84 in
# basketball. The 1st percentile sits at 4.53 (football) and 7.35 (basketball), so this
# removes only genuinely unusable frames rather than merely soft ones.
IMAGE_BLUR_FLOOR = 5.0


def eyes_tier(q):
    """Rank the subject's eye state: 2 open, 1 almost-closed/unknown, 0 closed.

    Eyes are the single most-cited criterion in practitioner accounts of culling bursts
    -- "if the eyes are not in focus, the photo is out", and a blinking frame is a reject
    regardless of how good the moment is. Ranked rather than gated for the usual reason:
    134 football frames come back Closed and some bursts are entirely mid-blink.
    """
    return {"Open": 2, "AlmostClosed": 1, "Closed": 0}.get((q or {}).get("closed_eyes"), 1)


def face_sharpness_tier(q):
    """Rank the subject face by the dedicated blur model: 2 sharp, 1 soft/unknown, 0 blur.

    Used as a PREFERENCE, never a hard gate. As a gate this signal rejects 27% of frames
    and every frame of 44 football sequences, because in crowded play the confidently
    detected face is often an occluded background player. As a ranking key it costs
    nothing when it is wrong -- it only chooses between frames that are otherwise equal.

    Unknown (no face entry) sits with soft rather than with blur: absence of a detection
    is not evidence of softness, and penalising it would push picks toward frames where
    a face happened to be found rather than frames that are actually sharper.
    """
    cls = (q or {}).get("face_blur_class")
    return {"Sharp": 2, "Soft": 1, "Blur": 0}.get(cls, 1)


def is_usable(q):
    """Gate: would the culling pipeline consider this frame technically unusable?

    Deliberately narrow -- image-level `is_blur` only. It fires on 160/1639 frames
    (9.8%) and correctly rejects DSC_0008 on the reference burst.

    Face `blur_class` is NOT used as a hard gate despite also being right on the
    reference burst. It reports Blur on 436/1639 frames (27%) and rejects every frame
    in 44 of 373 sequences -- in crowded play the confidently-detected face is often an
    occluded background player rather than the subject, so it measures the wrong thing.
    It survives as a soft signal via `face_blur_class` for tie-breaking.

    A second image-level signal backs up the boolean: `image_blur_score` below
    IMAGE_BLUR_FLOOR, which removes completely destroyed frames the flag lets through.
    """
    if q.get("is_blur"):
        return False
    score = q.get("image_blur_score")
    if score is not None and score < IMAGE_BLUR_FLOOR:
        return False
    return True


@lru_cache(maxsize=1)
def _index(scores_json):
    raw = json.load(open(scores_json))
    return {os.path.basename(r["path"]): extract(r) for g in raw for r in g}


def for_frames(scores_json, filenames):
    idx = _index(scores_json)
    return [idx.get(f, {}) for f in filenames]


def exif_orientation(path):
    """EXIF orientation tag, or 1 when absent/unreadable."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.getexif().get(274, 1) or 1)
    except Exception:
        return 1
