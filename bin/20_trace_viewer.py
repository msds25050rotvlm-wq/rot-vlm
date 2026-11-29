# CELL V: build a readable HTML viewer of every reasoning trace you have collected (no GPU, runs in seconds).
# Shows each run's thinking split into numbered paragraphs, tags each paragraph with which chain step it contains,
# marks every backtrack ("Wait", "Hmm", "Actually"), and prints the FULL question and options above each group.
# Output: rot_onebyone/traces.html  -> also copied to Drive. Download it and open in a browser.
import os, re, json, html, shutil, statistics

OUT = globals().get("OUT", "rot_onebyone")
D   = globals().get("D", "/content/drive/MyDrive/rot_onebyone")

# the shared sentence every family question starts with, and the instruction every one ends with
PRE  = ("A conducting loop of wire that is initially around a bar magnet is pulled away from the magnet to the right, "
        "as indicated in the figure, inducing a current in the loop.")
TAIL = "Think step by step, then give the letter of the correct answer."

# the 5-step chain + the two extra steps the force questions need
STEPS = [
    ("1 N on right",   r"north[^.\n]{0,40}\bright\b|\bN\b[^.\n]{0,25}right (?:end|side)|right[^.\n]{0,20}north pole"),
    ("2 lines leave N", r"(?:field )?lines? (?:come out|emerge|exit|leave|point out|emanate)[^.\n]{0,40}north|out of the north"),
    ("3 flux decreases", r"flux[^.\n]{0,40}(?:decreas|reduc|drop|less|weaken)|(?:decreas|reduc)[^.\n]{0,25}flux"),
    ("4 Lenz",          r"\bLenz"),
    ("5 induced right", r"induced[^.\n]{0,60}\bright\b|\bright\b[^.\n]{0,40}induced (?:field|current)"),
    ("+ attract/oppose", r"\battract|\boppos(?:e|es|ing|ition)\b"),
    ("+ 3rd law",       r"third law|equal and opposite|Newton"),
]
BACKTRACK_PAT = r"\b(?:Wait|Hmm|Actually|But hold on|Let me reconsider|I was wrong|on second thought)\b"
BACKTRACK = re.compile(BACKTRACK_PAT, re.I)
ONE = re.compile("|".join(f"(?P<s{i}>{p})" for i, (_, p) in enumerate(STEPS)) + f"|(?P<bt>{BACKTRACK_PAT})", re.I)

# --- 1. the question text and gold letter for every F-name, read from the family file ---
QINFO = {}
famf = f"{OUT}/magnet_family_8b.json"
if os.path.exists(famf):
    for q, v in json.load(open(famf)).items():
        QINFO[q] = (v["prompt"], v["gold"])

def qblock(name):
    """Render the actual question text and options for one F-name."""
    if name not in QINFO:
        return ""
    prompt, gold = QINFO[name]
    body = prompt.replace(PRE, "").replace(TAIL, "").strip()
    lines = [l.strip() for l in body.split("\n") if l.strip()]
    if not lines:
        return ""
    qtext, opts = lines[0], lines[1:]
    out = [f"<div class='q'><b>Question:</b> {html.escape(qtext)}<ul>"]
    for o in opts:
        m = re.match(r"^([A-H])[.)]\s*(.*)$", o)
        is_gold = bool(m) and m.group(1) == gold
        out.append(f"<li class='{'gold' if is_gold else ''}'>{html.escape(o)}"
                   f"{' &nbsp;&larr; correct' if is_gold else ''}</li>")
    out.append("</ul></div>")
    return "".join(out)

# --- 2. collect every run from every result file ---
def load_runs():
    rows = []
    if os.path.exists(famf):
        for q, v in json.load(open(famf)).items():
            for r in v["runs"]:
                rows.append({**r, "model": "8B", "qname": q, "cond": r.get("cond", "none"), "gold": v["gold"]})
    for f, tag in [("magnet_reuse_F4_8b.jsonl", "8B"), ("magnet_family_4b.jsonl", "4B"),
                   ("magnet_reuse_F4_4b.jsonl", "4B")]:
        p = f"{OUT}/{f}"
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            q = r.get("target") or r.get("q") or "?"
            rows.append({**r, "model": tag, "qname": q, "cond": r.get("cond", "none"),
                         "gold": r.get("gold", QINFO.get(q, ("", ""))[1])})
    return rows

rows = load_runs()
print(f"{len(rows)} runs loaded from {OUT}")

def mark(par):
    """Return (highlighted html, list of step names found) for one paragraph."""
    found = [name for name, pat in STEPS if re.search(pat, par, re.I)]
    out, last = [], 0
    for m in ONE.finditer(par):
        out.append(html.escape(par[last:m.start()]))
        if m.lastgroup == "bt":
            out.append(f'<b class="bt">{html.escape(m.group(0))}</b>')
        else:
            out.append(f'<span class="st">{html.escape(m.group(0))}</span>')
        last = m.end()
    out.append(html.escape(par[last:]))
    return "".join(out), found

CSS = """
body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px;line-height:1.55;background:#fff;color:#111}
h1{font-size:1.6rem} h2{font-size:1.2rem;margin:34px 0 6px;border-bottom:2px solid #333;padding-bottom:4px}
details{border:1px solid #ddd;border-radius:6px;margin:8px 0;padding:0}
summary{cursor:pointer;padding:9px 12px;background:#f6f7f9;font-family:ui-monospace,monospace;font-size:.86rem}
summary.ok{border-left:5px solid #1d8a4a} summary.bad{border-left:5px solid #c8323a}
.body{padding:10px 14px}
.par{margin:0 0 12px;display:grid;grid-template-columns:150px 1fr;gap:12px;align-items:start}
.tags{font-family:ui-monospace,monospace;font-size:.7rem;color:#555;text-align:right;padding-top:2px}
.tags i{display:block;background:#e7f0ff;border-radius:3px;padding:1px 4px;margin:0 0 2px;font-style:normal}
.n{color:#999;font-family:ui-monospace,monospace;font-size:.72rem}
.st{background:#d8ecd8} .bt{background:#ffd9d9;padding:0 3px;border-radius:3px}
.ans{background:#fff8d8;padding:8px 12px;border-radius:4px;margin-top:10px;white-space:pre-wrap}
.legend{background:#f6f7f9;padding:10px 14px;border-radius:6px;font-size:.88rem}
.q{background:#eef4ff;border-left:4px solid #2f5fa8;padding:10px 14px;border-radius:0 6px 6px 0;margin:0 0 10px}
.q ul{margin:6px 0 0;padding-left:20px} .q li{margin:1px 0}
.q li.gold{font-weight:600;color:#1d8a4a}
.pre{background:#f6f7f9;padding:10px 14px;border-radius:6px;font-size:.9rem;margin:10px 0 0}
"""

parts = [f"<!doctype html><meta charset='utf-8'><title>Reasoning traces</title><style>{CSS}</style>",
         "<h1>Reasoning traces, one paragraph at a time</h1>",
         "<div class='legend'><b>Green</b> = a chain step was found in that sentence. "
         "<b>Red</b> = a backtrack word (Wait, Hmm, Actually) &mdash; where the model doubted itself and restarted. "
         "The left column lists which steps that paragraph contains. Click any run to open it.</div>",
         f"<div class='pre'><b>Every question below is about the same figure, and each one begins with this sentence:</b><br>"
         f"&ldquo;{html.escape(PRE)}&rdquo;<br><span class='n'>Each also ends with: &ldquo;{html.escape(TAIL)}&rdquo;</span></div>"]

groups = {}
for r in rows:
    groups.setdefault((r["qname"], r["model"]), []).append(r)

for (qname, model) in sorted(groups, key=lambda k: (k[0], k[1])):
    rs = sorted(groups[(qname, model)], key=lambda x: (x.get("cond", ""), x.get("seed", 0)))
    parts.append(f"<h2>{html.escape(qname)} &nbsp;·&nbsp; {model}</h2>")
    parts.append(qblock(qname))
    for r in rs:
        think = r.get("thinking", "") or ""
        pars = [p.strip() for p in re.split(r"\n\s*\n", think) if p.strip()]
        nbt = len(BACKTRACK.findall(think))
        allf = set()
        ok = bool(r.get("correct"))
        head = (f"{r.get('cond','none'):22s} seed {r.get('seed','?')} | {r.get('total_tokens','?')} tokens | "
                f"{len(pars)} paragraphs | {nbt} backtracks | correct = {ok}")
        body = []
        for i, p in enumerate(pars, 1):
            h, found = mark(p)
            allf |= set(found)
            tags = "".join(f"<i>{t}</i>" for t in found)
            body.append(f"<div class='par'><div class='tags'><span class='n'>&para;{i}</span><br>{tags}</div><div>{h}</div></div>")
        ansd = html.escape(r.get("answer", "") or "(no answer: it hit the token limit)")
        body.append(f"<div class='ans'><b>Final answer:</b> {ansd}</div>")
        miss = [n for n, _ in STEPS if n not in allf]
        sub = (f"<div class='legend'>steps present: {', '.join(sorted(allf)) or 'none'}<br>"
               f"steps missing: {', '.join(miss) or 'none'}</div>")
        parts.append(f"<details><summary class='{'ok' if ok else 'bad'}'>{html.escape(head)}</summary>"
                     f"<div class='body'>{sub}{''.join(body)}</div></details>")

path = f"{OUT}/traces.html"
open(path, "w").write("\n".join(parts))
shutil.copytree(OUT, D, dirs_exist_ok=True)
print(f"written: {path}  (and copied to Drive)")

# --- 3. a quick numeric summary of where the chain breaks ---
print(f"\n{'question / model / condition':52s}  n  median paras  median backtracks  correct")
agg = {}
for r in rows:
    k = (r["qname"], r["model"], r.get("cond", "none"))
    th = r.get("thinking", "") or ""
    agg.setdefault(k, []).append((len([p for p in re.split(r'\n\s*\n', th) if p.strip()]),
                                  len(BACKTRACK.findall(th)), bool(r.get("correct"))))
for k in sorted(agg):
    v = agg[k]
    print(f"{' / '.join(k):52s} {len(v):2d}  {statistics.median(x[0] for x in v):6.0f}        "
          f"{statistics.median(x[1] for x in v):6.0f}            {sum(x[2] for x in v)}/{len(v)}")
