# CELL O: overlap map for the magnet family -- which reasoning steps does each run write out? (no GPU)
import json, re

res = json.load(open(f"{OUT}/magnet_family_8b.json"))
STEPS = {
  "N on right":     r"north (pole )?(is )?(on|at) the right|N (pole )?(is )?(on|at) the right|right end is (the )?(north|N)",
  "lines leave N":  r"(field lines|field) (emerge|exit|come out|go out|leave)|out of the north|from (the )?N(orth)? (pole )?to (the )?S(outh)?",
  "flux decreases": r"flux[^.]{0,60}decreas|decreas[^.]{0,40}flux",
  "Lenz":           r"lenz",
  "induced same":   r"same direction as the (original|magnet'?s?|external)|induced field[^.]{0,60}(to the right|same direction)",
  "right-hand":     r"right.hand",
  "attract/oppose": r"attract|oppos[^.]{0,30}motion|opposes the (motion|movement)",
  "3rd law":        r"newton'?s third|third law|equal and opposite",
}
names = list(STEPS)
print(f"{'question':17s}" + "".join(f"{n[:13]:>14s}" for n in names) + "   median think")
for qname, v in res.items():
    rs = [x for x in v["runs"] if x.get("thinking")]
    if not rs:
        continue
    cnt = [sum(bool(re.search(p, x["thinking"], re.I)) for x in rs) for p in STEPS.values()]
    th = sorted(x["think_tokens"] for x in rs)[len(rs) // 2]
    print(f"{qname:17s}" + "".join(f"{f'{c}/{len(rs)}':>14s}" for c in cnt) + f"   {th}")
print("\nRead each column: a step that appears in many questions is reasoning that is re-derived again and again (candidate for reuse).")
print("Keyword matching only: it shows that a step was written, not that it was correct.")
