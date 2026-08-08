"""Teacher prompts for peak-moment scoring.

SCOPE: the VLM judges the PEAK MOMENT ONLY. Sharpness, blur and face quality come from
the existing culling pipeline's dedicated models (see quality.py) and are applied
afterwards as a gate. Two reasons:

  1. Measured on the reference burst, the 7B VLM reads a crisp crowd behind a blurred
     player as a sharp frame. That error survived 1024/1568/2048px and survived explicit
     comparative-sharpness instructions. Worse, it back-propagates into the semantics --
     having decided a frame was sharp, the model narrated a contact moment that was not
     there.
  2. Every quality criterion in the prompt is a criterion the model can anchor on
     instead of doing the temporal reasoning we actually need from it.

Grounded in sports-photography practitioner sources on what "peak action" means
*within a sequence*. The key finding:

  Peak of action is a KINEMATIC TURNING POINT -- the instant motion stops before
  reversing direction (Moose Peterson: "at the top and bottom of its travel as it
  stops for just a heartbeat before changing its direction of travel").

That is a comparative property. It cannot be read off one frame, which is exactly why
the brief's §2 insists on sequence scoring rather than per-frame classification.

Deliberate departure from the brief's §3 rubric: §3 says "maximal physical exertion",
which points at the WIND-UP -- loaded muscles, coiled body -- the very frame §3's own
criterion #1 says to reject. Replaced with an explicit three-way turning-point taxonomy.

Every prompt asks for a score over ALL frames, per §6 -- a soft curve, not an argmax.
"""

import hashlib
import json

PEAK_TAXONOMY = """\
A peak moment is a TURNING POINT in the motion, identifiable only by comparing a frame
to the frames around it. There are three kinds:

  A. BALLISTIC APEX - velocity reaches zero and reverses. The subject hangs, suspended,
     for a fraction of a second. Top of a jump, apex of a thrown or kicked ball, the
     highest point of a leap or dive. Visual tell: the core and face are frozen while
     extremities (hair, loose clothing, trailing feet) still show motion blur.

  B. MOMENT OF CONTACT - maximum force transfer between bodies or between a body and
     the ball. Foot striking the ball, bat on ball, hand on ball, the instant of a
     tackle or block. This is NOT a moment of stillness; velocity is near maximum.
     Visual tell: the two objects are touching, with no gap yet opened between them.
     If the ball has already separated and is travelling away, the contact is PAST.

  C. MAXIMAL EXTENSION - the pose extremum, the furthest reach of the movement. A
     diving save at full stretch, the finish-line lean, the top of a serve reach.
     Visual tell: limbs at their furthest extent; the next frame begins to fold back in.

Not the wind-up (muscles loaded, body coiled, preparing). Not the follow-through
(action complete, body recovering, subject disengaged from the ball).\
"""

BETWEEN_FRAMES = """\
The true peak often falls BETWEEN two captured frames and may not be present at all.
Moment-of-contact peaks last on the order of a thousandth of a second; even
professionals rarely land them. Score the best AVAILABLE frame. If no frame is close to
the true peak, say so and keep all scores low rather than forcing a confident winner.
Many bursts contain no peak at all -- players jogging, walking, standing. Say so.\
"""

QUALITY_DISCLAIMER = """\
Do NOT judge focus, sharpness, blur, exposure or image quality. Those are measured
separately by other means and will be applied after your answer. Score purely on WHERE
EACH FRAME SITS IN THE MOTION. A frame may be the kinematic peak even if it looks soft,
and a frame may be perfectly sharp and still be the wind-up. Ignore how the picture
looks and judge only what the body and the ball are doing.\
"""

OUTPUT_SPEC = """\
Return ONLY a JSON object, no prose outside it, in exactly this form:

{
  "sport": "<sport, or 'unknown'>",
  "action": "<the action unfolding across the sequence, one short phrase>",
  "peak_type": "<A|B|C|none>",
  "peak_present": <true|false>,
  "frames": [
    {"index": <int>, "peak_score": <0-100>,
     "phase": "<wind-up|approach|peak|follow-through|unrelated>"}
  ],
  "best_index": <int>,
  "runner_up_index": <int|null>,
  "confidence": <0-100>,
  "reasoning": "<2-3 sentences. Justify the winner AGAINST its immediate neighbours: what
                changes between them that makes this one the turning point.>"
}

Score EVERY frame exactly once, using the indices given. peak_score measures ONLY how
close that frame sits to the turning point. Near-peak frames should score high but below
the winner; frames unrelated to the action should score near zero. The shape of the curve
matters as much as which frame wins -- do not give every frame the same score unless the
sequence genuinely has no action in it.

If `peak_present` is false, still set `best_index` to the frame closest to any action and
set `confidence` to 0.\
"""

MAIN_PROMPT = """\
You are labelling a burst of sequential sports photographs to locate the peak moment.

The frames are given in temporal order and are numbered 0 to {last}. They show one
continuous piece of action, captured a fraction of a second apart.

{taxonomy}

{between}

{quality}

Work in this order:
  1. Identify the sport and the specific action.
  2. Decide which of the three turning-point kinds (A, B, C) this action has, or none.
  3. Track what is moving across consecutive frames -- the ball, the limbs, the body --
     and find where it reverses, makes contact, or reaches full extension.
  4. Score every frame by its distance from that turning point.

{output}\
"""

# Variants for the §9 #2 prompt-stability audit. Same definition, different framing
# and ordering, to measure how much the argmax moves when only wording changes.
VARIANTS = {
    "main": MAIN_PROMPT,

    "terse": """\
Find the peak-action frame in this {n}-frame sports burst, given in temporal order,
numbered 0 to {last}.

Peak = the turning point of the motion: where velocity reverses (apex of a jump or of
ball flight), where contact happens (foot/bat/hand on ball, tackle), or where the body
reaches maximal extension. Not the wind-up. Not the follow-through. It is a property of
position in the sequence, so compare the frames against each other rather than judging
any one alone. If the ball has already left the foot, contact is in the past.

{quality}

{between}

{output}\
""",

    "kinematic": """\
These {n} frames are consecutive samples of one continuous motion, ordered 0 to {last}.

Treat this as a physics problem. Track the moving subject and the ball across the
sequence and estimate, frame to frame, what the velocity is doing. The peak moment is
the extremum: the point where the dominant motion changes sign (a ballistic apex), the
point of impulse (contact between body and ball, or between players), or the point of
maximum displacement of the limbs from the body's centre (full extension).

Reason explicitly about direction of travel. Between each pair of adjacent frames, ask:
is the ball approaching the foot or leaving it? Is the body rising or falling? Are the
limbs opening or folding? The turning point is where an answer flips.

{quality}

{between}

{output}\
""",
}


def build(variant, n_frames, duration_s=None):
    if variant not in VARIANTS:
        raise KeyError(f"unknown prompt variant {variant!r}; have {sorted(VARIANTS)}")
    return VARIANTS[variant].format(
        n=n_frames,
        last=n_frames - 1,
        taxonomy=PEAK_TAXONOMY,
        between=BETWEEN_FRAMES,
        quality=QUALITY_DISCLAIMER,
        output=OUTPUT_SPEC,
    )


def prompt_hash(variant):
    """Stable identity for a prompt variant, for the labels.json provenance field.

    Hashes the unformatted template plus the shared blocks, so it changes when the
    wording changes but not when n_frames differs between sequences.
    """
    blob = json.dumps({
        "variant": variant,
        "template": VARIANTS[variant],
        "taxonomy": PEAK_TAXONOMY,
        "between": BETWEEN_FRAMES,
        "quality": QUALITY_DISCLAIMER,
        "output": OUTPUT_SPEC,
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
