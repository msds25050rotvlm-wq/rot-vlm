# CELL Z: zero-GPU diagnostic. Two questions, answered from the runs already on disk.
#   A. WHY do the F7 think-placement runs fail? (answered the loop question / mis-grounded the figure / dropped the 3rd law)
#   B. Does a legitimate v2 memory even EXIST? i.e. did the model itself ever write a single clean sentence that states
#      a force DIRECTION or the loop-magnet geometry? If no such sentence exists, v2-by-selection is impossible and that
#      absence is itself the finding. We only ever SELECT the model's own sentences - we never write one.
# Ground truth for this figure (S left, N right, loop starts around the N end and is pulled RIGHT):
#   loop ends up to the RIGHT of the magnet | force on the LOOP = left (toward magnet) | force on the MAGNET = right (B)
# Needs only OUT (+ D to copy the report). No model, no GPU.
import os, re, json, shutil
OUT = globals().get("OUT", "rot_onebyone")
D   = globals().get("D", "/content/drive/MyDrive/rot_onebyone")
REPORT = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); REPORT.append(s)

fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
rows = [json.loads(l) for l in open(FILE_R)] if os.path.exists(FILE_R) else []
F7 = next(k for k in fam if k.startswith("F7"))
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"
def sentences(t):
    t = re.sub(r"^\s*\d+\.\s*", "", t, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]

# --- truth table for claims the model can make about this figure ---
GEO = [  # (pattern, is_true, label)
 (r"(?:loop|coil)\b[^.\n]{0,40}\bto the right of the (?:bar )?magnet",            True,  "loop right of magnet"),
 (r"(?:bar )?magnet\b[^.\n]{0,40}\bto the left of the (?:loop|coil)",             True,  "magnet left of loop"),
 (r"(?:magnet|it) is on the left",                                                True,  "magnet on the left"),
 (r"(?:loop|coil)\b[^.\n]{0,40}\bto the left of the (?:bar )?magnet",             False, "loop LEFT of magnet"),
 (r"(?:bar )?magnet\b[^.\n]{0,40}\bto the right of the (?:loop|coil)",            False, "magnet RIGHT of loop"),
]
FORCE = [
 (r"force on the (?:loop|coil)[^.\n]{0,60}\bleft(?:ward)?\b",                     True,  "force on LOOP = left"),
 (r"force on the (?:bar )?magnet[^.\n]{0,60}\bright(?:ward)?\b",                  True,  "force on MAGNET = right"),
 (r"(?:loop|coil)[^.\n]{0,40}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}magnet", True, "loop pulled toward magnet"),
 (r"(?:bar )?magnet[^.\n]{0,40}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}(?:loop|coil)", True, "magnet pulled toward loop"),
 (r"force on the (?:loop|coil)[^.\n]{0,60}\bright(?:ward)?\b",                    False, "force on LOOP = right"),
 (r"force on the (?:bar )?magnet[^.\n]{0,60}\bleft(?:ward)?\b",                   False, "force on MAGNET = left"),
]
THIRD = r"third law|equal and opposite|Newton"
BAD = re.compile(r"^\s*(?:wait|hmm|but|actually|alternatively|let'?s|suppose|if\b|imagine|maybe|perhaps)\b|\?"
                 r"|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b", re.I)
def hits(sent, table):
    return [(ok, lab) for pat, ok, lab in table if re.search(pat, sent, re.I)]

# ============ A. why do the F7 think runs fail? ============
say("=" * 100)
say("A. F7 think-placement runs, one line of diagnosis each (gold B = force on magnet to the RIGHT)")
say("=" * 100)
for cond in ["think_findings", "think_findings_bridge", "prompt_findings"]:
    rs = sorted([r for r in rows if r["target"] == F7 and r["cond"] == cond], key=lambda x: x["seed"])
    if not rs: continue
    say(f"\n--- {cond} ---")
    for r in rs:
        th, ans = r.get("thinking", ""), r.get("answer", "")
        both = th + "\n" + ans
        geo = [h for s in sentences(both) for h in hits(s, GEO)]
        frc = [h for s in sentences(both) for h in hits(s, FORCE)]
        flags = []
        if not re.search(THIRD, both, re.I):                       flags.append("NO 3rd law")
        if any(not ok for ok, _ in geo):                           flags.append("WRONG geometry")
        if any(not ok for ok, _ in frc):                           flags.append("WRONG force dir")
        # did it answer the neighbouring question (the force on the LOOP) instead?
        tail = " ".join(sentences(both)[-6:])
        if re.search(r"force on the (?:loop|coil)", tail, re.I) and not re.search(r"force on the (?:bar )?magnet", tail, re.I):
            flags.append("concludes about the LOOP, not the magnet")
        say(f"seed {r['seed']} | {r['total_tokens']:5d} tok | answer {letter(ans)} "
            f"{'OK ' if letter(ans) == r.get('gold', 'B') else 'BAD'} | " + (", ".join(flags) if flags else "no flag"))
        for ok, lab in dict.fromkeys(geo + frc):
            say(f"        {'TRUE ' if ok else 'FALSE'}  {lab}")
        if letter(ans) != r.get("gold", "B"):
            say("        tail: " + tail[-300:].replace("\n", " "))

# ============ B. does a selectable v2 sentence exist? ============
say("\n" + "=" * 100)
say("B. every DIRECTION-bearing force sentence and every GEOMETRY sentence the model wrote itself,")
say("   across all baseline runs of F0-F9 (correct + finished runs only). TRUE/FALSE is against the figure.")
say("=" * 100)
found = {}
for q, v in fam.items():
    for run in v["runs"]:
        if not (run.get("correct") and run.get("finished")): continue
        for s in sentences(run.get("thinking", "")):
            if BAD.search(s) or len(s) > 240: continue
            for ok, lab in hits(s, FORCE) + hits(s, GEO):
                found.setdefault((lab, ok), []).append((q, run["seed"], s))
if not found:
    say("\n>>> NOTHING. The model never wrote a clean sentence stating a force direction or the geometry.")
    say(">>> v2-by-selection is impossible; the finding is that its own traces do not store the direction.")
for (lab, ok), lst in sorted(found.items(), key=lambda kv: (not kv[0][1], kv[0][0])):
    say(f"\n[{'TRUE ' if ok else 'FALSE'}] {lab}  -  {len(lst)} sentence(s), from {len({q for q,_,_ in lst})} question(s)")
    seen = set()
    for q, seed, s in lst:
        if s in seen: continue
        seen.add(s); say(f"   {q:18s} seed {seed}: {s}")
        if len(seen) >= 4: break

# ============ C. how often is the model's own geometry wrong? ============
say("\n" + "=" * 100)
say("C. grounding error rate in the BASELINE runs (how often the model states a false geometry/force claim)")
say("=" * 100)
say(f"{'question':20s} runs  with TRUE claim  with FALSE claim")
for q, v in fam.items():
    t = f_ = 0
    for run in v["runs"]:
        both = run.get("thinking", "") + "\n" + run.get("answer", "")
        h = [x for s in sentences(both) for x in hits(s, GEO) + hits(s, FORCE)]
        t += any(ok for ok, _ in h); f_ += any(not ok for ok, _ in h)
    say(f"{q:20s} {len(v['runs']):4d}  {t:14d}  {f_:15d}")

say("\nNOTE: the question text itself already says 'pulled away from the magnet to the right', so the geometry is")
say("      ALREADY in every prompt. If the model still states a false geometry, adding scene facts to the memory")
say("      cannot be the fix - the only new thing a memory can supply is the worked-out force DIRECTION.")
open(f"{OUT}/v2_diagnostic.txt", "w").write("\n".join(REPORT))
shutil.copytree(OUT, D, dirs_exist_ok=True)
print(f"\nsaved to {OUT}/v2_diagnostic.txt")
