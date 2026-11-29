# CELL Q: re-score EVERY saved run with a strict answer parser and a "finished" requirement. No GPU, seconds.
# Why: the old scoring took the last capital letter A-H anywhere in the answer, and did not require the run to finish.
#      A sentence like "A force acts..." or an unfinished run could be scored wrongly. This checks all past results.
import os, re, json
from collections import defaultdict
OUT = globals().get("OUT", "rot_onebyone")

def old_letter(a):
    m = re.findall(r"\b([A-H])\b", a or ""); return m[-1] if m else "?"

def strict_letter(a):
    """explicit final answers first; only then a last-resort standalone letter that is not an English word"""
    a = a or ""
    for pat in [r"\\boxed\{\s*\(?([A-H])\)?\s*\}",                                   # \boxed{B}
                r"(?:final answer|answer)\s*\**\s*(?:is|:)?\s*\**\s*\(?([A-H])\)?(?![a-z])",  # Answer: B / **Answer**: B / answer is (B)
                r"\*\*\s*\(?([A-H])\)?[.)]?\s*\*\*",                                   # **B**
                r"(?:option|choice)\s+\(?([A-H])\)?(?![a-z])"]:                         # option B
        m = re.findall(pat, a, re.I)
        if m: return m[-1].upper()
    cands = [m for m in re.finditer(r"\b([A-H])\b", a)
             if not (m.group(1) == "A" and re.match(r"\s+[a-z]", a[m.end():m.end() + 2]))]   # skip the word "A"
    return cands[-1].group(1) if cands else "?"

def check(rows, label):
    changed, by = [], defaultdict(lambda: [0, 0, 0])
    for r in rows:
        gold, ans = r.get("gold"), r.get("answer", "")
        if not gold: continue
        fin = r.get("finished", True)
        old_ok = r.get("correct", old_letter(ans) == gold)
        new_ok = bool(fin) and strict_letter(ans) == gold
        key = (r.get("target") or r.get("img") or r.get("q"), r.get("cond", "none"))
        by[key][0] += 1; by[key][1] += old_ok; by[key][2] += new_ok
        if old_ok != new_ok or old_letter(ans) != strict_letter(ans):
            changed.append((key, r.get("seed"), fin, old_letter(ans), strict_letter(ans), old_ok, new_ok, ans[-160:]))
    print(f"\n=== {label}: {len(rows)} runs checked, {len(changed)} where the parsed letter or the score differs ===")
    for key, seed, fin, ol, sl, oo, no, tail in changed:
        print(f"  {str(key):60s} seed {seed} | finished={fin} | old {ol} -> strict {sl} | correct {oo} -> {no}")
        print(f"      answer ends: {tail!r}")
    moved = {k: v for k, v in by.items() if v[1] != v[2]}
    if moved:
        print("  conditions whose correct count changes:")
        for k, (n, o, s) in sorted(moved.items(), key=str):
            print(f"    {str(k):60s} {o}/{n} -> {s}/{n}")
    else:
        print("  no condition's correct count changes.")

fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
check([{**r, "gold": v["gold"], "target": q, "cond": "none"} for q, v in fam.items() for r in v["runs"]], "magnet baseline (family)")
for f, label in [("magnet_reuse_F4_8b.jsonl", "magnet reuse conditions (8B)"), ("multi_8b.jsonl", "multi-image runs (Cell M / M2 / MG)")]:
    p = f"{OUT}/{f}"
    if os.path.exists(p):
        check([json.loads(l) for l in open(p)], label)
