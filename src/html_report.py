"""Browsable HTML review page for one dataset's peak labels.

The JPEG contact sheets are referenced from disk rather than embedded: the two datasets
together run to ~100MB of imagery, far past what a single self-contained page can carry.
Keep the html next to the sheet directory and it opens straight from the filesystem.

Sorted least-confident first, because that is where review time is worth most.
"""

import argparse
import html
import json
from collections import Counter
from pathlib import Path

CSS = """
:root { color-scheme: light dark; --bg:#fff; --fg:#111; --mut:#666; --line:#e3e3e3;
        --card:#fafafa; --a:#0a7d32; --b:#8a5a00; --c:#0b5fa5; --n:#777; --e:#9a2f6b; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#141416; --fg:#eee; --mut:#9a9a9a; --line:#2c2c30; --card:#1c1c20;
          --a:#4bd07a; --b:#e0a63c; --c:#5aa9e6; --n:#8a8a8a; --e:#e07ab0; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:14px/1.5 ui-sans-serif,-apple-system,Segoe UI,Roboto,sans-serif; }
header { position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line);
         padding:14px 20px; z-index:10; }
h1 { margin:0 0 4px; font-size:19px; }
.sub { color:var(--mut); font-size:13px; }
.stats { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
.pill { border:1px solid var(--line); border-radius:999px; padding:3px 11px; font-size:12px;
        background:var(--card); cursor:pointer; user-select:none; }
.pill.on { border-color:var(--fg); font-weight:600; }
main { padding:16px 20px 60px; }
.seq { border:1px solid var(--line); border-radius:10px; margin-bottom:18px;
       background:var(--card); overflow:hidden; }
.hd { display:flex; flex-wrap:wrap; gap:10px; align-items:baseline;
      padding:10px 14px; border-bottom:1px solid var(--line); }
.id { font-weight:650; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.tag { font-size:11px; font-weight:700; letter-spacing:.04em; padding:2px 7px;
       border-radius:4px; border:1px solid currentColor; }
.A{color:var(--a)} .B{color:var(--b)} .C{color:var(--c)} .none{color:var(--n)} .E{color:var(--e)}
.why { color:var(--mut); font-size:12.5px; flex-basis:100%; }
.sheet { display:block; width:100%; height:auto; }
.warn { color:var(--b); font-size:12px; }
footer { color:var(--mut); font-size:12px; padding:0 20px 40px; max-width:70ch; }
"""

JS = """
const pills=[...document.querySelectorAll('.pill[data-f]')];
pills.forEach(p=>p.onclick=()=>{
  p.classList.toggle('on');
  const on=pills.filter(x=>x.classList.contains('on')).map(x=>x.dataset.f);
  document.querySelectorAll('.seq').forEach(s=>{
    s.style.display = (!on.length || on.includes(s.dataset.type)) ? '' : 'none';
  });
});
"""


def build(labels_path, sheets_dir, title, subtitle, out_path):
    data = json.load(open(labels_path))
    seqs = data["sequences"]
    seqs.sort(key=lambda s: (not s.get("gate_changed_pick"), s.get("confidence", 0)))

    sheets = {p.name.split("_", 1)[1][:-4]: p.name for p in Path(sheets_dir).glob("*.jpg")}
    types = Counter(s["peak_type"] for s in seqs)
    gates = Counter(s.get("gate_level", "n/a") for s in seqs)
    rel = Path(sheets_dir).name

    parts = [f"<title>{html.escape(title)}</title><style>{CSS}</style>",
             "<header>",
             f"<h1>{html.escape(title)}</h1>",
             f"<div class='sub'>{html.escape(subtitle)}</div>",
             "<div class='stats'>",
             f"<span class='pill'>{len(seqs)} sequences</span>"]
    for t in ("A", "B", "C", "E", "none"):
        if types.get(t):
            lbl = {"A": "A apex", "B": "B contact", "C": "C extension",
                   "E": "E reaction", "none": "none"}[t]
            parts.append(f"<span class='pill {t}' data-f='{t}'>{lbl}: {types[t]}</span>")
    av = [x for x in seqs if any(x.get("ball_contact") or [])]
    hit = sum(1 for x in av if x.get("pick_has_ball"))
    face = sum(1 for x in seqs if x.get("face_ok") and x["face_ok"][x["pick_index"]])
    sharp = sum(1 for x in seqs if x.get("pick_face_tier") == 2)
    softf = sum(1 for x in seqs if x.get("pick_face_tier") == 0)
    parts.append(f"<span class='pill'>pick shows face: {face}/{len(seqs)}</span>")
    parts.append(f"<span class='pill'>sharp face: {sharp} &middot; blurred face: {softf}</span>")
    eop = sum(1 for x in seqs if x.get("pick_eyes_tier") == 2)
    esh = sum(1 for x in seqs if x.get("pick_eyes_tier") == 0)
    parts.append(f"<span class='pill'>eyes open: {eop} &middot; eyes shut: {esh}</span>")
    if av:
        parts.append(f"<span class='pill'>pick on the ball: {hit}/{len(av)} "
                     f"(where a contact frame exists)</span>")
    parts.append("</div><div class='sub' style='margin-top:8px'>"
                 "Click a type to filter. Green = pick, red = rejected frame, BALL = ball in contact. "
                 "Sorted least-confident first.</div></header><main>")

    for s in seqs:
        fn = sheets.get(s["sequence_id"])
        if not fn:
            continue
        t = s["peak_type"]
        gate = s.get("gate_level", "")
        warn = ("<span class='warn'>face never visible</span>"
                if gate.startswith("sharp only") else
                "<span class='warn'>all frames rejected</span>"
                if gate.startswith("none") else "")
        parts.append(
            f"<div class='seq' data-type='{t}'><div class='hd'>"
            f"<span class='id'>{s['sequence_id']}</span>"
            f"<span class='tag {t}'>{t}</span>"
            f"<span class='sub'>{s['n_frames']} frames &middot; conf "
            f"{s.get('confidence', 0):.0f} &middot; pick "
            f"{html.escape(str(s.get('pick_filename')))}</span>{warn}"
            f"<span class='why'>{html.escape(str(s.get('reason', '')))}</span></div>"
            f"<img class='sheet' loading='lazy' src='{rel}/{html.escape(fn)}'></div>")

    parts.append("</main><footer>"
                 "Thresholds in this pipeline were set by inspection, not fitted to "
                 "labelled data. Treat the picks as proposals to verify, not as ground "
                 "truth. Frames outlined red were rejected by the blur model or because "
                 "the tracked subject's face was not visible. Among frames that pass those "
                 "gates, frames are preferred first for a sharp subject face, then for the "
                 "ball being in contact, then by kinematic score."
                 f"</footer><script>{JS}</script>")

    Path(out_path).write_text("\n".join(parts))
    print(f"wrote {out_path}  ({len(seqs)} sequences, {len(sheets)} sheets)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build(args.labels, args.sheets, args.title, args.subtitle, args.out)


if __name__ == "__main__":
    main()
