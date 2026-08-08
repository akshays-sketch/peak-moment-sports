"""Build the inputs the rest of the pipeline needs from a raw album.

Two entry points, depending on whether the album has been through the culling pipeline:

  ids       an album WITH scores.json -- list the duplicate groups worth processing.
            The groups are the bursts; singletons cannot be ranked and are skipped.

  manifest  an album WITHOUT scores.json -- synthesise a file of the same shape from
            EXIF capture times, so pose.py and peak.py can consume it unchanged. Quality
            gating is then unavailable (no blur, face, eyes or emotion), and the crop has
            no face boxes to chain, so run pose.py with --crop-mode pose.

Note on EXIF grouping: some albums carry no SubSecTimeOriginal, leaving only 1-second
resolution. At 10-14fps a one-second bucket cannot separate one burst from two shutter
presses within the same second, so `manifest` is coarser than real duplicate groups.
"""

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path


def _timestamp(rec):
    base = dt.datetime.strptime(rec["DateTimeOriginal"], "%Y:%m:%d %H:%M:%S")
    sub = rec.get("SubSecTimeOriginal") or 0
    try:
        sub = int(str(sub).strip() or 0)
    except ValueError:
        sub = 0
    return base.timestamp() + sub / 100.0


def read_exif(images_dir):
    out = subprocess.run(
        ["exiftool", "-q", "-fast2", "-j", "-DateTimeOriginal", "-SubSecTimeOriginal",
         str(images_dir), "-r"],
        capture_output=True, text=True).stdout
    if not out.strip():
        raise SystemExit(f"exiftool returned nothing for {images_dir}")
    return [r for r in json.loads(out) if "DateTimeOriginal" in r]


def cmd_ids(args):
    groups = json.load(open(args.scores))
    ids = [f"group_{i:04d}" for i, g in enumerate(groups) if len(g) >= args.min_size]
    Path(args.out).write_text("\n".join(ids))
    frames = sum(len(g) for g in groups if len(g) >= args.min_size)
    print(f"{len(ids)} sequences ({frames} frames) -> {args.out}")


def cmd_manifest(args):
    records = sorted(read_exif(args.images), key=_timestamp)
    runs = [[records[0]]]
    for prev, rec in zip(records, records[1:]):
        if _timestamp(rec) - _timestamp(prev) <= args.gap:
            runs[-1].append(rec)
        else:
            runs.append([rec])

    groups = [[{"path": r["SourceFile"], "timestamp": int(_timestamp(r))} for r in run]
              for run in runs]
    json.dump(groups, open(args.out, "w"))

    keep = [i for i, g in enumerate(groups) if len(g) >= args.min_size]
    if args.ids:
        Path(args.ids).write_text("\n".join(f"group_{i:04d}" for i in keep))
    print(f"{len(groups)} groups, {len(keep)} with {args.min_size}+ frames "
          f"({sum(len(groups[i]) for i in keep)} frames) -> {args.out}"
          + (f", {args.ids}" if args.ids else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ids", help="sequence ids from an album's scores.json")
    a.add_argument("--scores", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--min-size", type=int, default=2)
    a.set_defaults(func=cmd_ids)

    b = sub.add_parser("manifest", help="scores.json-shaped manifest from EXIF times")
    b.add_argument("--images", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--ids", help="also write the sequence-id list here")
    b.add_argument("--gap", type=float, default=1.0,
                   help="max seconds between frames of one burst")
    b.add_argument("--min-size", type=int, default=2)
    b.set_defaults(func=cmd_manifest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
