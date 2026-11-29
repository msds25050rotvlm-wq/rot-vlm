# CELL 4-8B: crude overlap map for the 8B follow-up runs, next to the 4B numbers.
# Needs followups_candidate_3_8b.json (from Cell 8B-GAS) and followups_candidate_3.json (the 4B runs).
import json, re

OUT = "rot_onebyone"
f8 = json.load(open(f"{OUT}/followups_candidate_3_8b.json"))
f4 = json.load(open(f"{OUT}/followups_candidate_3.json"))

FACTS = {
    "speeds":    r"1,?200[\s\S]*?1,?000|1,?000[\s\S]*?1,?200",
    "mass30u":   r"\b30\s?u\b",
    "KE=1/2mv2": r"(?:1/2|½|0\.5)\)?\s*\*?\s*m(?=[\s\*v\(²^])",
    "(3/2)kT":   r"3/2\)?\s*\*?\s*k\s*\*?\s*T|\\frac\{3\}\{2\}\s*k",
    "squares":   r"1,?440,?000|1\.44\b|1,?000,?000",
    "KE->T":     r"temperature",
}
names = list(FACTS)

def show(res, label):
    print(f"\n===== {label} =====")
    print(f"{'run':16s}" + "".join(f"{n:>11s}" for n in names) + "   think_tok")
    tot = {n: 0 for n in names}; runs_n = 0
    for q, v in res.items():
        for x in sorted(v["runs"], key=lambda x: x["seed"]):
            f = {k: bool(re.search(p, x["thinking"], re.I)) for k, p in FACTS.items()}
            runs_n += 1
            for n in names: tot[n] += f[n]
            print(f"{q[:11]:11s} s{x['seed']}  " + "".join(f"{'X' if f[n] else '.':>11s}" for n in names) + f"   {x['think_tokens']}")
    print(f"share of the {runs_n} runs that re-state each fact: " + " | ".join(f"{n} {tot[n]}" for n in names))

show(f4, "4B (earlier runs)")
show(f8, "8B")
print("\nQ4 (mass only) is the question that needs the fewest facts; check whether the 8B still re-reads the speeds there.")
