"""Per-frame sharpness and inter-frame motion measurement (brief §9 #3).

Grounds criterion #2 ("tack-sharp") in a number, and gives a cheap motion prior on
where the action sits in a sequence.

WHY NOT "SHARPEST TILE"
-----------------------
The brief suggests gridding the frame and taking the sharpest tile, on the reasoning
that crowd and LED boards dominate a naive global measure. Measured on the reference
burst, that approach inverts the signal it is meant to provide.

These are long-lens frames at wide aperture, so the crowd is either bokeh (focus on
the subject) or tack sharp (focus missed the subject and landed on the background).
DSC_0008 -- the one frame the rubric rejects for softness -- scored 6x HIGHER on
top-tile sharpness than the two frames where the player is sharp, because the crowd
behind him is crisp. "Is anything in this frame sharp" is almost always yes, and under
shallow depth of field it is anti-correlated with "is the subject sharp".

So sharpness has to be measured on the subject. We localise the subject without a
detector by pan-compensating consecutive frames: whatever moves independently of the
camera's global motion is the action. The useful number is then the RATIO of subject
sharpness to background sharpness, which directly answers "did focus land on the
subject" and is robust to the absolute texture level of the scene.
"""

import argparse
import json

import cv2
import numpy as np

WORK_LONG_EDGE = 2048   # sharpness is scale-dependent; fix the working resolution
ECC_LONG_EDGE = 512     # alignment does not need full resolution
SUBJECT_PCTL = 96       # residual percentile that counts as "moving independently"


def _exif_orientation(path):
    """EXIF orientation tag, or 1 when absent/unreadable."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def imread_oriented(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread plus EXIF rotation. cv2 ignores the orientation tag entirely.

    26% of the volleyball album is stored as landscape pixels with orientation tag 8.
    Loaded as-is, pose finds 2.00 people per frame; rotated it finds 4.58. Football and
    basketball are 100% landscape, so this went unnoticed until a portrait-shot album
    turned up -- it would have silently halved detection on a quarter of the images.

    Note the direction. exiftool renders tag 8 as "Rotate 270 CW", which describes how
    the CAMERA was held; correcting it means rotating the pixels the other way. Verified
    by eye: 90 CW puts the players upright, 90 CCW puts them on their heads.
    """
    img = cv2.imread(path, flags)
    if img is None:
        return None
    o = _exif_orientation(path)
    if o == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if o == 6:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if o == 8:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img

def load_gray(path, long_edge=WORK_LONG_EDGE):
    """Reduced-scale JPEG decode: ~4x faster than full decode at 6048x4032."""
    img = imread_oriented(path, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape
    scale = long_edge / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def variance_of_laplacian(img, mask=None):
    lap = cv2.Laplacian(img, cv2.CV_64F)
    vals = lap[mask] if mask is not None else lap
    return float(vals.var()) if vals.size > 32 else float("nan")


def tenengrad(img, mask=None):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = gx * gx + gy * gy
    vals = mag[mask] if mask is not None else mag
    return float(vals.mean()) if vals.size > 32 else float("nan")


def estimate_pan(prev, cur):
    """Dominant translation between two frames, estimated at low resolution."""
    scale = ECC_LONG_EDGE / max(cur.shape)
    small = [cv2.resize(i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
             for i in (prev, cur)]
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(
            small[0], small[1], warp, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4), None, 5)
    except cv2.error:
        return None, float("nan")
    warp[:, 2] /= scale  # back to working resolution
    return warp, float(np.hypot(warp[0, 2], warp[1, 2]))


def residual_map(prev, cur):
    """Frame difference after removing camera pan -- highlights independent motion."""
    warp, pan_px = estimate_pan(prev, cur)
    if warp is None:
        return cv2.absdiff(prev, cur), float("nan")
    aligned = cv2.warpAffine(prev, warp, (cur.shape[1], cur.shape[0]),
                             flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return cv2.absdiff(aligned, cur), pan_px


def subject_mask(residual):
    """Boolean mask of the independently-moving region.

    Blur first so the mask covers whole bodies rather than just high-contrast edges;
    dilate so it includes the limb tips that carry the motion cue.
    """
    blurred = cv2.GaussianBlur(residual, (0, 0), sigmaX=9)
    thresh = np.percentile(blurred, SUBJECT_PCTL)
    mask = (blurred >= max(thresh, 4.0)).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((25, 25), np.uint8), iterations=1)
    return mask.astype(bool)


def measure_burst(burst):
    imgs = [load_gray(f["path"]) for f in burst["frames"]]
    n = len(imgs)

    frames = []
    for i, f in enumerate(burst["frames"]):
        cur = imgs[i]
        # First frame has no predecessor: localise the subject against the next frame.
        ref = imgs[i - 1] if i > 0 else (imgs[1] if n > 1 else None)
        if ref is None:
            mask, pan_px, motion = None, float("nan"), float("nan")
        else:
            resid, pan_px = residual_map(ref, cur)
            mask = subject_mask(resid)
            motion = float(resid.mean())

        rec = {
            "index": f["index"],
            "filename": f["filename"],
            "vol_global": variance_of_laplacian(cur),
            "ten_global": tenengrad(cur),
            "motion_residual": None if np.isnan(motion) else round(motion, 3),
            "pan_px": None if np.isnan(pan_px) else round(pan_px, 1),
        }
        if mask is not None and mask.any():
            vol_s = variance_of_laplacian(cur, mask)
            vol_b = variance_of_laplacian(cur, ~mask)
            rec.update({
                "subject_frac": round(float(mask.mean()), 4),
                "vol_subject": round(vol_s, 1),
                "vol_background": round(vol_b, 1),
                # >1 means focus is on the subject; <1 means it landed behind them.
                "focus_ratio": round(vol_s / vol_b, 3) if vol_b > 0 else None,
                "ten_subject": round(tenengrad(cur, mask), 1),
            })
        frames.append(rec)

    ratios = [r.get("focus_ratio") for r in frames if r.get("focus_ratio")]
    if ratios:
        top = max(ratios)
        for r in frames:
            fr = r.get("focus_ratio")
            r["focus_ratio_norm"] = round(fr / top, 3) if fr else None

    return {"burst_id": burst["burst_id"], "n_frames": n, "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bursts", default="data/bursts_0.3.json")
    ap.add_argument("--out", default="data/measurements.json")
    ap.add_argument("--burst-id")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    all_bursts = json.load(open(args.bursts))["bursts"]
    if args.burst_id:
        all_bursts = [b for b in all_bursts if b["burst_id"] == args.burst_id]
    if args.limit:
        all_bursts = all_bursts[:args.limit]

    results = []
    for i, b in enumerate(all_bursts, 1):
        results.append(measure_burst(b))
        print(f"[{i}/{len(all_bursts)}] {b['burst_id']} ({b['n_frames']} frames)", flush=True)

    json.dump({"source": args.bursts, "bursts": results}, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
