"""Contact sheet for a sequence, for hand-auditing teacher output (brief §7, §9 #2).

The brief calls for hand-auditing a few hundred teacher calls before scaling. That is
only practical if a whole sequence can be eyeballed at once, with the teacher's own
scores overlaid on the frames it was judging.
"""

import argparse
import json
import math
import os

import cv2

TILE_W = 420
LABEL_H = 34


def build(paths, labels, cols=None):
    n = len(paths)
    cols = cols or min(n, math.ceil(math.sqrt(n * 1.6)))
    rows = math.ceil(n / cols)

    tiles = []
    for p, lab in zip(paths, labels):
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        h, w = img.shape[:2]
        tile = cv2.resize(img, (TILE_W, round(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
        bar = tile[:LABEL_H].copy() * 0
        cv2.putText(bar, lab, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(cv2.vconcat([bar, tile]))

    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)
             for t in tiles]
    blank = tiles[0] * 0
    grid = [cv2.hconcat(tiles[r * cols:(r + 1) * cols] +
                        [blank] * ((cols - n % cols) % cols if r == rows - 1 else 0))
            for r in range(rows)]
    return cv2.vconcat(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="labels.json to pull scores and paths from")
    ap.add_argument("--sequence-id", required=True)
    ap.add_argument("--scores", default="/Users/akshaysingh/Documents/cluster_app_final/"
                                        "Dupes Experiments/Z6III-JPEGs/scores.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int)
    args = ap.parse_args()

    if args.labels:
        seqs = json.load(open(args.labels))["sequences"]
        seq = next(s for s in seqs if s["sequence_id"] == args.sequence_id)
        paths, curve = seq["paths"], seq["scores"]
        best = max(range(len(curve)), key=lambda i: curve[i]) if curve else None
        labels = [f"[{i}] {os.path.basename(p)[:-4]}"
                  + (f"  {curve[i]:.0f}" if curve else "")
                  + ("  <<PICK" if i == best else "")
                  for i, p in enumerate(paths)]
    else:
        gi = int(args.sequence_id.split("_")[1])
        group = json.load(open(args.scores))[gi]
        frames = sorted(group, key=lambda r: (r.get("timestamp", 0), r["path"]))
        paths = [f["path"] for f in frames]
        labels = [f"[{i}] {os.path.basename(p)[:-4]}" for i, p in enumerate(paths)]

    sheet = build(paths, labels, args.cols)
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {args.out}  ({len(paths)} frames, {sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
