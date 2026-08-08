"""Segment a flat camera dump into burst sequences.

A burst is a run of frames shot in continuous-drive mode. The brief's §9 tasks all
assume bursts already exist as sequences; this produces that manifest.

Two signals, both required to keep a run together:
  1. inter-frame time gap below --gap (EXIF DateTimeOriginal + SubSecTimeOriginal)
  2. consecutive frame numbers in the filename (guards against two cameras or a
     card wrap interleaving into one apparent run)

Writes a manifest of paths, never copies pixels.
"""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

FRAME_NUM = re.compile(r"(\d+)(?=\.\w+$)")


def subsec(rec):
    """SubSecTimeOriginal is hundredths; exiftool hands it back as int, str or None."""
    v = rec.get("SubSecTimeOriginal")
    if v is None:
        return 0.0
    try:
        return int(str(v).strip() or 0) / 100.0
    except ValueError:
        return 0.0


def timestamp(rec):
    base = dt.datetime.strptime(rec["DateTimeOriginal"], "%Y:%m:%d %H:%M:%S")
    return base.timestamp() + subsec(rec)


def frame_number(name):
    m = FRAME_NUM.search(name)
    return int(m.group(1)) if m else None


def segment(records, gap, min_frames):
    ordered = sorted(records, key=lambda r: (timestamp(r), r["FileName"]))

    runs, current = [], [ordered[0]]
    for prev, rec in zip(ordered, ordered[1:]):
        dt_gap = timestamp(rec) - timestamp(prev)

        a, b = frame_number(prev["FileName"]), frame_number(rec["FileName"])
        # Nikon wraps DSC_9999 -> DSC_0001, so treat that as contiguous too.
        contiguous = a is not None and b is not None and (b - a == 1 or (a == 9999 and b == 1))

        if dt_gap <= gap and contiguous:
            current.append(rec)
        else:
            runs.append(current)
            current = [rec]
    runs.append(current)

    return [r for r in runs if len(r) >= min_frames]


def describe(run, burst_id):
    times = [timestamp(r) for r in run]
    duration = times[-1] - times[0]
    # n-1 intervals across the span; single-interval bursts still give a usable rate
    fps = round((len(run) - 1) / duration, 2) if duration > 0 else None
    return {
        "burst_id": burst_id,
        "n_frames": len(run),
        "duration_s": round(duration, 3),
        "fps_est": fps,
        "shutter": run[0].get("ShutterSpeed"),
        "focal_length": run[0].get("FocalLength"),
        "frames": [
            {
                "index": i,
                "filename": r["FileName"],
                "path": r["SourceFile"],
                "t_offset_s": round(t - times[0], 3),
            }
            for i, (r, t) in enumerate(zip(run, times))
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exif", default="data/z6iii_exif.json")
    ap.add_argument("--out", default="data/bursts.json")
    ap.add_argument("--gap", type=float, default=0.5,
                    help="max in-burst inter-frame gap, seconds")
    ap.add_argument("--min-frames", type=int, default=3)
    args = ap.parse_args()

    records = [r for r in json.load(open(args.exif)) if "DateTimeOriginal" in r]
    bursts = [describe(run, f"burst_{i:04d}")
              for i, run in enumerate(segment(records, args.gap, args.min_frames))]

    manifest = {
        "source_exif": args.exif,
        "gap_threshold_s": args.gap,
        "min_frames": args.min_frames,
        "n_frames_input": len(records),
        "n_bursts": len(bursts),
        "n_frames_in_bursts": sum(b["n_frames"] for b in bursts),
        "bursts": bursts,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(manifest, open(args.out, "w"), indent=2)

    kept = manifest["n_frames_in_bursts"]
    print(f"{len(bursts)} bursts, {kept}/{len(records)} frames "
          f"({kept / len(records):.0%} retained, gap<={args.gap}s, min={args.min_frames})")
    sizes = sorted(b["n_frames"] for b in bursts)
    print(f"burst length: min={sizes[0]} median={sizes[len(sizes) // 2]} max={sizes[-1]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
