# peak-moment

Selects the single best frame from a burst of sports photographs — the strike, the apex,
the moment of contact — and explains why it chose it.

Runs entirely locally. No hosted models.

## What it does

A burst goes in; one picked frame, a per-frame score curve, and a written reason come out.

```
burst frames ──> subject crop ──> pose + ball, tracked ──> kinematics ──> peak type + curve
                      ▲                                                          │
    face boxes ───────┘                                                          ▼
    blur / face / eyes / emotion ──────────────────────────────────────> gate, then pick
```

Two independent paths. Kinematics decide **where the peak is**; an existing culling
pipeline's `scores.json` decides **which frames are usable**. They meet only at selection,
so a soft frame can still be recognised as the kinematic peak — it just will not be handed
over.

## Peak types

Grounded in sports-photography practitioner sources rather than invented. Peak action is a
*kinematic turning point*, identifiable only by comparing a frame to its neighbours:

| | | detected as |
|---|---|---|
| **A** | ballistic apex | feet leave the ground; body momentarily still |
| **B** | moment of contact | ball reaches a limb *and separates* |
| **C** | maximal extension | limbs at furthest reach |
| **E** | reaction | no peak action, but a strong expression — celebrations are keepers |
| — | none | ordinary movement |

Types are resolved by an ordered ladder with evidence thresholds, not by whichever
detector scores highest. Each detector fires on almost any sequence, so order matters:
airborne is tested before contact because a basketball sits near a hand on every dribble
frame.

## Choosing the frame

The peak score says *where in the burst* to look. Which frame is actually handed over is a
relaxing ladder — each requirement is dropped only when no frame in the burst satisfies it:

1. frontal face, sharp face, ball in shot
2. frontal face, sharp face
3. face readable, sharp face, ball in shot
4. face readable, sharp face
5. frontal face, ball in shot (face soft)
6. frontal face
7. … down to "nothing clean available"

A turned-but-sharp face beats a frontal-but-blurred one. Every sequence records which rung
it landed on, so a compromise is visible rather than silent.

## Layout

| | |
|---|---|
| `src/crop.py` | subject crop; face-box chaining through time, EXIF-aware loading |
| `src/pose.py` | keypoints + ball, ByteTrack for persistent subject identity |
| `src/kinematics.py` | pan-invariant features: extension, ground clearance, limb speed |
| `src/context.py` | ball separation and defender convergence — is this a play? |
| `src/peak.py` | peak type, score curve, and frame selection |
| `src/quality.py` | reads blur / face / eyes / emotion from `scores.json` |
| `src/report.py` | annotated contact sheets |
| `src/html_report.py` | browsable review page |
| `src/label_tool.py` | correction tool; exports JSON for threshold fitting |
| `src/prepare.py` | builds the sequence-id list, or an EXIF manifest for albums with no `scores.json` |
| `src/measure.py` | classical sharpness and motion measurement |
| `src/label.py`, `src/prompts.py` | VLM labelling harness (superseded, see below) |

## Usage

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt

# 1. which duplicate groups are worth processing (singletons cannot be ranked)
python src/prepare.py ids --scores /path/to/scores.json --out ids.txt

# 2. run the pipeline
python src/pose.py   --scores /path/to/scores.json --ids-file ids.txt \
                     --out data/pose.json --crop-mode face --tag myalbum
python src/peak.py   --pose data/pose.json --scores /path/to/scores.json \
                     --out data/peak.json
python src/report.py --labels data/peak.json --out-dir data/verify --tag myalbum
python src/html_report.py --labels data/peak.json --sheets data/verify \
                     --out data/report.html --title "My album"
python src/label_tool.py --labels data/peak.json --crops pose_crops/myalbum \
                     --dataset myalbum --title "Review" --out data/label.html
```

Without a `scores.json`, build a manifest of the same shape from EXIF capture times and
run with `--crop-mode pose`; quality gating is then unavailable.

```bash
python src/prepare.py manifest --images /path/to/album --out manifest.json --ids ids.txt
python src/pose.py --scores manifest.json --ids-file ids.txt --out data/pose.json \
                   --crop-mode pose --tag myalbum
```

`docs/pipeline.html` is a standalone diagram of the flow and the decision ladder.

## Status and limits

**Thresholds are set by inspection, not fitted to labels.** There is no ground-truth set
yet. `src/label_tool.py` exists to produce one — it exports corrections keyed by peak type
and confidence, which is what the thresholds should be fitted against.

Known limits, all measured rather than assumed:

- The system finds extrema *within* a burst, and every burst has extrema. It will pick a
  frame from a sequence containing no peak at all.
- Ball detection with `yolo11n` runs 11–36% depending on sport. Volleyball is worst — a
  white ball against a pale gym — which suppresses type B there.
- Subject selection follows the culling pipeline's key face and occasionally lands on a
  referee rather than a player.
- A VLM was tried first as the frame-level labeller and dropped: across a 12-burst pilot a
  7B model returned linear ramps peaking on the last frame in 9 of 12 sequences. That code
  remains in `label.py` / `prompts.py` for reference.
