"""Teacher-VLM labelling harness (brief §9 #1).

Takes grouped sequences, calls a local Qwen2.5-VL through MLX with the research-grounded
prompt in prompts.py, and persists a per-frame score curve per sequence.

Teacher runs offline and never ships (§6). Output schema follows §9 #1:
    {sequence_id, frames[], scores[], teacher_model, prompt_hash}
plus the teacher's structured judgement, which is cheap to keep and useful for auditing.

Frames are downscaled before they reach the model: the originals are 6048x4032 and a
multi-image prompt at full resolution would be tens of thousands of vision tokens.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import prompts
import quality

MODEL_ID = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
# Anchor to the project root so the cache is shared no matter where the script is run from.
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "vlm_cache"


def load_groups(scores_json, min_size):
    """Read the duplicate-group file into temporally-ordered sequences."""
    raw = json.load(open(scores_json))
    groups = []
    for gi, g in enumerate(raw):
        if len(g) < min_size:
            continue
        # Order by capture time; filename is the tiebreak and the fallback.
        frames = sorted(g, key=lambda r: (r.get("timestamp", 0), os.path.basename(r["path"])))
        groups.append({
            "sequence_id": f"group_{gi:04d}",
            "n_frames": len(frames),
            "frames": [{"index": i,
                        "filename": os.path.basename(f["path"]),
                        "path": f["path"]}
                       for i, f in enumerate(frames)],
        })
    return groups


def prepare_images(seq, long_edge, crop_mode=None, scores_json=None):
    """Downscale (optionally subject-crop) frames, cached on disk between runs."""
    import cv2

    src = [f["path"] for f in seq["frames"]]

    if crop_mode:
        import crop
        out_dir = CACHE_DIR / f"crop-{crop_mode}-{long_edge}px" / seq["sequence_id"]
        done = [out_dir / f["filename"] for f in seq["frames"]]
        if all(d.exists() for d in done):
            return [str(d) for d in done], None
        box, _ = crop.compute_box(src, scores_json, crop_mode)
        written, box = crop.crop_sequence(src, out_dir, long_edge, box=box)
        return written, box

    out_dir = CACHE_DIR / f"{long_edge}px"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in seq["frames"]:
        dst = out_dir / f["filename"]
        if not dst.exists():
            img = cv2.imread(f["path"])
            if img is None:
                raise FileNotFoundError(f["path"])
            h, w = img.shape[:2]
            s = long_edge / max(h, w)
            if s < 1.0:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(dst))
    return paths, None


VIDEO_FPS = 2.0  # encode and sample at the same rate so every frame survives


def encode_video(image_paths, dst):
    """Write the frames as an mp4 so the model's native video path can be used.

    mlx_vlm's loader enforces min_frames=4 and rounds the sampled count to a multiple of
    frame_factor=2, so a sequence is only reproduced exactly when it already has an even
    number of frames and at least four. Callers must check `exact`.
    """
    import cv2

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(image_paths[0])
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
    for p in image_paths:
        img = cv2.imread(p)
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(img)
    writer.release()

    n = len(image_paths)
    return str(dst), (n >= 4 and n % 2 == 0)


JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_response(text, n_frames):
    """Pull the JSON object out of the model's reply and sanity-check the curve."""
    m = JSON_BLOCK.search(text)
    if not m:
        return None, "no JSON object in response"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"malformed JSON: {e}"

    frames = obj.get("frames")
    if not isinstance(frames, list) or not frames:
        return None, "missing frames array"

    # Normalise into a dense curve; the model occasionally skips or repeats an index.
    curve = [None] * n_frames
    for fr in frames:
        try:
            i = int(fr["index"])
            score = float(fr["peak_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < n_frames:
            curve[i] = max(0.0, min(100.0, score))

    if any(c is None for c in curve):
        missing = [i for i, c in enumerate(curve) if c is None]
        return None, f"no score for frame(s) {missing}"

    obj["_curve"] = curve
    obj["_argmax"] = max(range(n_frames), key=lambda i: curve[i])
    return obj, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="/Users/akshaysingh/Documents/cluster_app_final/"
                                        "Dupes Experiments/Z6III-JPEGs/scores.json")
    ap.add_argument("--out", default="data/labels.json")
    ap.add_argument("--variant", default="main", choices=sorted(prompts.VARIANTS))
    ap.add_argument("--min-size", type=int, default=2,
                    help="skip groups smaller than this (singletons cannot be ranked)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sequence-id", action="append",
                    help="label only these sequence ids (repeatable)")
    ap.add_argument("--long-edge", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repeats", type=int, default=1,
                    help="calls per sequence; >1 for the §9 #2 stability audit")
    ap.add_argument("--crop", choices=["face", "motion"],
                    help="crop to the subject region before sending to the model")
    ap.add_argument("--input-mode", default="images", choices=["images", "video"],
                    help="send frames as separate images or as one video clip")
    args = ap.parse_args()

    groups = load_groups(args.scores, args.min_size)
    if args.sequence_id:
        wanted = set(args.sequence_id)
        groups = [g for g in groups if g["sequence_id"] in wanted]
    if args.limit:
        groups = groups[:args.limit]
    if not groups:
        raise SystemExit("no sequences matched")

    print(f"{len(groups)} sequences | variant={args.variant} "
          f"| hash={prompts.prompt_hash(args.variant)} | repeats={args.repeats}")

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    print(f"loading {MODEL_ID} ...", flush=True)
    t0 = time.time()
    model, processor = load(MODEL_ID)
    config = model.config
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    results, failures = [], 0
    for n, seq in enumerate(groups, 1):
        images, box = prepare_images(seq, args.long_edge, args.crop, args.scores)
        text = prompts.build(args.variant, seq["n_frames"])

        video_path, video_exact = None, False
        if args.input_mode == "video":
            video_path, video_exact = encode_video(
                images, CACHE_DIR / "video" / f"{seq['sequence_id']}.mp4")

        runs = []
        for rep in range(args.repeats):
            if video_path:
                formatted = apply_chat_template(
                    processor, config, text, num_images=0,
                    video=video_path, fps=VIDEO_FPS,
                    max_pixels=args.long_edge * args.long_edge)
                call = dict(video=video_path)
            else:
                formatted = apply_chat_template(processor, config, text,
                                                num_images=len(images))
                call = dict(image=images)
            t1 = time.time()
            out = generate(model, processor, formatted, **call,
                           max_tokens=args.max_tokens,
                           temperature=args.temperature if rep == 0 else max(args.temperature, 0.7),
                           verbose=False)
            reply = out.text if hasattr(out, "text") else str(out)
            parsed, err = parse_response(reply, seq["n_frames"])
            runs.append({
                "repeat": rep,
                "ok": parsed is not None,
                "error": err,
                "elapsed_s": round(time.time() - t1, 1),
                "curve": parsed["_curve"] if parsed else None,
                "argmax": parsed["_argmax"] if parsed else None,
                "judgement": {k: v for k, v in parsed.items() if not k.startswith("_")}
                             if parsed else None,
                "raw": None if parsed else reply[:2000],
            })
            if parsed is None:
                failures += 1

        ok = [r for r in runs if r["ok"]]
        filenames = [f["filename"] for f in seq["frames"]]
        q = quality.for_frames(args.scores, filenames)
        usable = [quality.is_usable(x) if x else True for x in q]

        curve = ok[0]["curve"] if ok else None
        raw_pick = ok[0]["argmax"] if ok else None
        # The VLM scores peak-ness only; the dedicated blur model decides usability.
        gated_pick, target = None, None
        if curve:
            candidates = [i for i in range(len(curve)) if usable[i]]
            gated_pick = (max(candidates, key=lambda i: curve[i]) if candidates
                          else raw_pick)
            # §6 distils the CURVE, not the argmax, so the target has to agree with the
            # gated decision -- otherwise the student is trained to prefer a frame the
            # blur model rejected. Zero out unusable frames and renormalise to sum 1.
            masked = [c if usable[i] else 0.0 for i, c in enumerate(curve)]
            total = sum(masked)
            target = ([m / total for m in masked] if total > 0
                      else [1.0 / len(curve)] * len(curve))

        results.append({
            "sequence_id": seq["sequence_id"],
            "frames": filenames,
            "paths": [f["path"] for f in seq["frames"]],
            "n_frames": seq["n_frames"],
            "scores": curve,
            "target_curve": target,
            "quality": q,
            "usable": usable,
            "argmax_raw": raw_pick,
            "argmax_filename": filenames[raw_pick] if raw_pick is not None else None,
            "pick_index": gated_pick,
            "pick_filename": filenames[gated_pick] if gated_pick is not None else None,
            "gate_changed_pick": raw_pick != gated_pick,
            "teacher_model": MODEL_ID,
            "prompt_variant": args.variant,
            "prompt_hash": prompts.prompt_hash(args.variant),
            "long_edge": args.long_edge,
            "crop_mode": args.crop,
            "crop_box": box,
            "input_mode": args.input_mode,
            "video_frames_exact": video_exact if args.input_mode == "video" else None,
            "runs": runs,
        })

        r = results[-1]
        pick = r["pick_filename"] or "FAILED"
        flag = f"  (blur-gated from {r['argmax_filename']})" if r["gate_changed_pick"] else ""
        secs = sum(x["elapsed_s"] for x in runs)
        print(f"[{n}/{len(groups)}] {seq['sequence_id']} ({seq['n_frames']}f) "
              f"-> {pick}  {secs:.0f}s{flag}", flush=True)

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"teacher_model": MODEL_ID,
                   "prompt_variant": args.variant,
                   "prompt_hash": prompts.prompt_hash(args.variant),
                   "n_sequences": len(results),
                   "n_failed_calls": failures,
                   "sequences": results}, open(args.out, "w"), indent=2)

    print(f"\nwrote {args.out} | {len(results)} sequences, {failures} failed calls")


if __name__ == "__main__":
    main()
