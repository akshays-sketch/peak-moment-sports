"""Verification contact sheets for peak_labels.json.

The point is to make the output auditable at a glance: every sequence rendered as one
sheet, the pick outlined, each frame carrying the numbers that produced the decision,
and the reasoning printed in the header. Sequences are ordered so the least confident
and the blur-gated ones come first, since those are where a human's time is worth most.
"""

import argparse
import json
import math
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
TILE_W = 520
LABEL_H = 34
HEADER_H = 46

GREEN = (80, 220, 90)
RED = (70, 70, 235)
GREY = (150, 150, 150)


def _tile(path, text, colour, mark):
    img = cv2.imread(path)
    if img is None:
        img = 40 + (cv2.imread.__hash__() % 1)  # unreachable in practice
    h, w = img.shape[:2]
    t = cv2.resize(img, (TILE_W, round(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
    if mark:
        cv2.rectangle(t, (2, 2), (t.shape[1] - 3, t.shape[0] - 3), colour, 4)
    bar = (t[:LABEL_H] * 0).copy()
    cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 1, cv2.LINE_AA)
    return cv2.vconcat([bar, t])


def sheet(seq, crop_dir, cols=None):
    n = seq["n_frames"]
    cols = cols or min(n, max(3, math.ceil(math.sqrt(n * 1.7))))
    rows = math.ceil(n / cols)

    tiles = []
    for i, name in enumerate(seq["frames"]):
        is_pick = i == seq["pick_index"]
        blurred = not seq["usable"][i]
        colour = GREEN if is_pick else (RED if blurred else GREY)
        txt = f"[{i}] {name[4:-4]} {seq['curve'][i]:.2f}"
        if (seq.get("ball_contact") or [False] * n)[i]:
            txt += " BALL"
        if blurred:
            txt += " BLUR"
        elif (seq.get("face_tier") or [1] * n)[i] == 0:
            txt += " softface"
        if (seq.get("eyes_tier") or [1] * n)[i] == 0:
            txt += " eyesshut"
        if is_pick:
            txt += " <PICK"
        tiles.append(_tile(str(Path(crop_dir) / name), txt, colour, is_pick or blurred))

    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)
             for t in tiles]
    blank = tiles[0] * 0
    grid = [cv2.hconcat(tiles[r * cols:(r + 1) * cols] +
                        [blank] * ((cols - n % cols) % cols if r == rows - 1 else 0))
            for r in range(rows)]
    body = cv2.vconcat(grid)

    head = (body[:HEADER_H] * 0).copy()
    cv2.putText(head, f"{seq['sequence_id']}  type={seq['peak_type']}  "
                      f"conf={seq['confidence']:.0f}  pick={seq['pick_filename'][:-4]}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(head, f"why: {seq['reason']}"
                      + ("   [blur gate moved the pick]" if seq["gate_changed_pick"] else ""),
                (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 220, 255), 1, cv2.LINE_AA)
    return cv2.vconcat([head, body])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/peak_labels.json")
    ap.add_argument("--out-dir", default="data/verify")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--order", default="review",
                    choices=["review", "confident", "sequence"],
                    help="review = least confident and gated first")
    ap.add_argument("--peak-type", help="only sequences of this type")
    ap.add_argument("--tag", default="default",
                    help="crop namespace used by pose.py; ids collide across datasets")
    args = ap.parse_args()

    seqs = json.load(open(args.labels))["sequences"]
    if args.peak_type:
        seqs = [s for s in seqs if s["peak_type"] == args.peak_type]
    if args.order == "review":
        seqs.sort(key=lambda s: (not s["gate_changed_pick"], s["confidence"]))
    elif args.order == "confident":
        seqs.sort(key=lambda s: -s["confidence"])
    if args.limit:
        seqs = seqs[:args.limit]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rank, s in enumerate(seqs, 1):
        crop_dir = ROOT / "data" / "pose_crops" / args.tag / s["sequence_id"]
        if not crop_dir.exists():
            continue
        cv2.imwrite(str(out / f"{rank:03d}_{s['sequence_id']}.jpg"),
                    sheet(s, crop_dir), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {len(seqs)} sheets to {out}")


if __name__ == "__main__":
    main()
