"""Correction tool: review each burst, fix the pick where the pipeline is wrong, export JSON.

Every threshold in this pipeline was set by inspection rather than fitted to labels, and
the failure modes found so far (contact firing on ordinary dribbling, extension firing on
a defensive stance) are exactly the kind that only show up against human judgement. This
turns review into data.

Three states per sequence, and the distinction matters for analysis: UNREVIEWED is not
the same as CONFIRMED. Without an explicit confirm, an unmarked sequence is ambiguous
between "agreed" and "never looked at", and the error rate cannot be computed.

Frames are the per-sequence subject crops -- what the model actually saw -- so a bad crop
is visible as a bad crop rather than hidden behind a full-frame thumbnail.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CSS = """
:root{color-scheme:light dark;
 --bg:#FAF9F6;--card:#fff;--fg:#17161B;--mut:#6B6862;--hair:#E2DED6;
 --pick:#1D6699;--fix:#B5651D;--ok:#2C7F4F;--warn:#9A6114;
 --mono:ui-monospace,SFMono-Regular,Menlo,monospace;--fw:340px}
@media(prefers-color-scheme:dark){:root{
 --bg:#131317;--card:#1B1B21;--fg:#E9E7E2;--mut:#9A968E;--hair:#2E2E36;
 --pick:#62ACE4;--fix:#E09A4C;--ok:#58C482;--warn:#DFA548}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:20;background:var(--bg);
 border-bottom:1px solid var(--hair);padding:12px 18px}
h1{margin:0 0 3px;font-size:17px;font-weight:650}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:9px}
button{font:inherit;font-size:12.5px;padding:5px 12px;border-radius:7px;
 border:1px solid var(--hair);background:var(--card);color:var(--fg);cursor:pointer}
button:hover{border-color:var(--fg)}
button.on{border-color:var(--fg);font-weight:650}
button.primary{background:var(--fg);color:var(--bg);border-color:var(--fg);font-weight:650}
.count{font-family:var(--mono);font-size:12px;color:var(--mut)}
.prog{height:3px;background:var(--hair);border-radius:2px;overflow:hidden;flex-basis:100%}
.prog i{display:block;height:100%;background:var(--ok);width:0}
main{padding:14px 18px 120px;display:flex;flex-direction:column;gap:14px}
.seq{border:1px solid var(--hair);border-radius:10px;background:var(--card);overflow:hidden}
.seq:focus-visible{outline:2px solid var(--pick);outline-offset:2px}
.seq[data-state="confirmed"]{border-left:3px solid var(--ok)}
.seq[data-state="corrected"]{border-left:3px solid var(--fix)}
.seq[data-state="no_peak"]{border-left:3px solid var(--warn)}
.hd{display:flex;flex-wrap:wrap;gap:9px;align-items:baseline;padding:9px 12px;
 border-bottom:1px solid var(--hair)}
.sid{font-family:var(--mono);font-weight:650}
.meta{color:var(--mut);font-size:12.5px}
.why{flex-basis:100%;color:var(--mut);font-size:12px;font-family:var(--mono)}
.state{margin-left:auto;font-size:11.5px;font-family:var(--mono);letter-spacing:.04em}
.frames{display:flex;flex-wrap:wrap;gap:10px;padding:12px}
.fr{flex:0 0 auto;width:var(--fw,340px);border:2px solid transparent;border-radius:8px;
 padding:3px;cursor:pointer;background:none}
.fr img{display:block;width:100%;height:auto;border-radius:5px}
.fr .cap{font-family:var(--mono);font-size:11.5px;color:var(--mut);
 margin-top:5px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.fr.model{border-color:var(--pick)}
.fr.user{border-color:var(--fix);background:color-mix(in srgb,var(--fix) 12%,transparent)}
.fr:hover{border-color:var(--fg)}
.b{border:1px solid currentColor;border-radius:3px;padding:0 3px;font-size:9.5px}
.b.ball{color:var(--ok)} .b.blur{color:var(--fix)} .b.soft{color:var(--warn)}
.acts{display:flex;gap:7px;padding:0 12px 11px}
kbd{font-family:var(--mono);font-size:10px;border:1px solid var(--hair);
 border-radius:3px;padding:0 3px;color:var(--mut)}
.hint{padding:0 18px 22px;color:var(--mut);font-size:12.5px;max-width:74ch}
"""

JS = r"""
const KEY = 'peakcorr_' + DATA.dataset;
let marks = JSON.parse(localStorage.getItem(KEY) || '{}');
let filter = 'all';

function save(){ localStorage.setItem(KEY, JSON.stringify(marks)); paint(); }

function paint(){
  let done = 0;
  DATA.sequences.forEach(s => {
    const el = document.getElementById('s_' + s.sequence_id);
    const m = marks[s.sequence_id];
    const state = m ? m.verdict : 'unreviewed';
    if (m) done++;
    el.dataset.state = state;
    el.querySelector('.state').textContent =
      {unreviewed:'', confirmed:'CONFIRMED', corrected:'CORRECTED', no_peak:'NO PEAK'}[state];
    el.querySelectorAll('.fr').forEach((f, i) => {
      f.classList.toggle('user', !!m && m.verdict === 'corrected' && m.user_pick_index === i);
    });
    const show = filter === 'all'
      || (filter === 'todo' && !m)
      || (filter === 'done' && !!m)
      || (filter === 'fixed' && !!m && m.verdict !== 'confirmed');
    el.style.display = show ? '' : 'none';
  });
  document.getElementById('cnt').textContent =
    done + ' / ' + DATA.sequences.length + ' reviewed';
  document.querySelector('.prog i').style.width =
    (100 * done / DATA.sequences.length) + '%';
}

function mark(sid, verdict, idx){
  const s = DATA.byId[sid];
  if (verdict === null){ delete marks[sid]; save(); return; }
  marks[sid] = {
    sequence_id: sid,
    verdict: verdict,
    model_pick_index: s.pick_index,
    model_pick: s.frames[s.pick_index],
    user_pick_index: verdict === 'corrected' ? idx : (verdict === 'confirmed' ? s.pick_index : null),
    user_pick: verdict === 'corrected' ? s.frames[idx]
             : (verdict === 'confirmed' ? s.frames[s.pick_index] : null),
    peak_type: s.peak_type, confidence: s.confidence, n_frames: s.n_frames,
    reason: s.reason
  };
  save();
}

function exportJson(){
  const rows = DATA.sequences.filter(s => marks[s.sequence_id]).map(s => marks[s.sequence_id]);
  const out = {
    dataset: DATA.dataset,
    exported_at: new Date().toISOString(),
    n_sequences: DATA.sequences.length,
    n_reviewed: rows.length,
    n_corrected: rows.filter(r => r.verdict === 'corrected').length,
    n_no_peak: rows.filter(r => r.verdict === 'no_peak').length,
    n_confirmed: rows.filter(r => r.verdict === 'confirmed').length,
    reviews: rows
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)],
                                        {type:'application/json'}));
  a.download = 'corrections_' + DATA.dataset + '.json';
  a.click();
}

function nextTodo(){
  const el = DATA.sequences.find(s => !marks[s.sequence_id]);
  if (el) document.getElementById('s_' + el.sequence_id)
            .scrollIntoView({behavior:'smooth', block:'center'});
}

document.addEventListener('click', e => {
  const fr = e.target.closest('.fr');
  if (fr){ mark(fr.dataset.sid, 'corrected', +fr.dataset.i); return; }
  const b = e.target.closest('button[data-act]');
  if (!b) return;
  const {act, sid} = b.dataset;
  if (act === 'confirm') mark(sid, 'confirmed');
  else if (act === 'nopeak') mark(sid, 'no_peak');
  else if (act === 'clear') mark(sid, null);
});

document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey) return;
  const card = document.activeElement.closest?.('.seq');
  if (!card) return;
  const sid = card.dataset.sid;
  if (e.key >= '1' && e.key <= '9'){ mark(sid, 'corrected', +e.key - 1); e.preventDefault(); }
  else if (e.key === 'a'){ mark(sid, 'confirmed'); e.preventDefault(); }
  else if (e.key === 'x'){ mark(sid, 'no_peak'); e.preventDefault(); }
  else if (e.key === 'c'){ mark(sid, null); e.preventDefault(); }
});

document.querySelectorAll('button[data-filter]').forEach(b => b.onclick = () => {
  filter = b.dataset.filter;
  document.querySelectorAll('button[data-filter]').forEach(x =>
    x.classList.toggle('on', x === b));
  paint();
});
document.querySelectorAll('button[data-size]').forEach(b => b.onclick = () => {
  document.documentElement.style.setProperty('--fw', b.dataset.size + 'px');
  document.querySelectorAll('button[data-size]').forEach(x =>
    x.classList.toggle('on', x === b));
  localStorage.setItem('peakfw', b.dataset.size);
});
const savedFw = localStorage.getItem('peakfw');
if (savedFw){
  document.documentElement.style.setProperty('--fw', savedFw + 'px');
  document.querySelectorAll('button[data-size]').forEach(x =>
    x.classList.toggle('on', x.dataset.size === savedFw));
}
document.getElementById('exp').onclick = exportJson;
document.getElementById('nxt').onclick = nextTodo;
paint();
"""


def build(labels_path, crops_rel, dataset, title, out_path):
    seqs = json.load(open(labels_path))["sequences"]
    seqs.sort(key=lambda s: (not s.get("gate_changed_pick"), s.get("confidence", 0)))

    payload = {
        "dataset": dataset,
        "sequences": [{
            "sequence_id": s["sequence_id"], "frames": s["frames"],
            "pick_index": s["pick_index"], "peak_type": s["peak_type"],
            "confidence": s.get("confidence", 0), "n_frames": s["n_frames"],
            "reason": s.get("reason", ""),
        } for s in seqs],
    }

    cards = []
    for s in seqs:
        sid = s["sequence_id"]
        frames = []
        for i, name in enumerate(s["frames"]):
            badges = ""
            if (s.get("ball_contact") or [False] * s["n_frames"])[i]:
                badges += "<span class='b ball'>BALL</span>"
            if not s["usable"][i]:
                badges += "<span class='b blur'>REJECTED</span>"
            elif (s.get("face_tier") or [1] * s["n_frames"])[i] == 0:
                badges += "<span class='b soft'>SOFT FACE</span>"
            cls = "fr model" if i == s["pick_index"] else "fr"
            frames.append(
                f"<div class='{cls}' data-sid='{sid}' data-i='{i}'>"
                f"<img loading='lazy' src='{crops_rel}/{sid}/{name}' alt='frame {i}'>"
                f"<div class='cap'><span>{i + 1}. {name[:-4]}</span>{badges}</div></div>")

        cards.append(
            f"<div class='seq' id='s_{sid}' data-sid='{sid}' tabindex='0'>"
            f"<div class='hd'><span class='sid'>{sid}</span>"
            f"<span class='meta'>{s['peak_type']} &middot; {s['n_frames']} frames "
            f"&middot; conf {s.get('confidence', 0):.0f}</span>"
            f"<span class='state'></span>"
            f"<span class='why'>{s.get('reason', '')}</span></div>"
            f"<div class='frames'>{''.join(frames)}</div>"
            f"<div class='acts'>"
            f"<button data-act='confirm' data-sid='{sid}'>Pick is right <kbd>a</kbd></button>"
            f"<button data-act='nopeak' data-sid='{sid}'>No peak in this burst <kbd>x</kbd></button>"
            f"<button data-act='clear' data-sid='{sid}'>Clear <kbd>c</kbd></button>"
            f"</div></div>")

    html = f"""<title>{title}</title><style>{CSS}</style>
<header>
  <h1>{title}</h1>
  <div class='meta'>Click any frame to correct the pick. Progress saves in this browser.</div>
  <div class='bar'>
    <button data-filter='all' class='on'>All</button>
    <button data-filter='todo'>Not reviewed</button>
    <button data-filter='done'>Reviewed</button>
    <button data-filter='fixed'>Corrections only</button>
    <button id='nxt'>Next unreviewed</button>
    <span class='count'>size</span>
    <button data-size='240'>S</button>
    <button data-size='340' class='on'>M</button>
    <button data-size='480'>L</button>
    <button data-size='680'>XL</button>
    <span class='count' id='cnt'></span>
    <button id='exp' class='primary'>Export JSON</button>
    <div class='prog'><i></i></div>
  </div>
</header>
<div class='hint'>
  Blue outline is the pipeline's pick; orange is yours. Click the card first, then use
  <kbd>1</kbd>–<kbd>9</kbd> to pick a frame, <kbd>a</kbd> to agree, <kbd>x</kbd> for no
  peak, <kbd>c</kbd> to clear. Sorted least-confident first, so the likely mistakes come
  first. Marking agreement matters as much as correcting — without it I cannot tell an
  approved pick from an unreviewed one.
</div>
<main>{''.join(cards)}</main>
<script>const DATA = {json.dumps(payload)};
DATA.byId = Object.fromEntries(DATA.sequences.map(s => [s.sequence_id, s]));
{JS}</script>"""

    Path(out_path).write_text(html)
    print(f"wrote {out_path}  ({len(seqs)} sequences)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--crops", required=True, help="path to crops, relative to the html")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build(args.labels, args.crops, args.dataset, args.title, args.out)


if __name__ == "__main__":
    main()
