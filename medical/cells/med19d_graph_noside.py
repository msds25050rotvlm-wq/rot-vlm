# MED STEP 19d (GPU, optional, not run yet): graph memory (Walk F, paper query) with the ONE-SIDE lines removed.
# A diagnostic test, not a new method: does a line like "Image 4's left kidney has a lesion" cause the
# "maybe only one side" doubt seen in graph seed 3? Run in the same session after med19b (uses T1, text, mem, wrap, tk,
# gen_labeled, FINAL, paths, case, letter, load, BOUT, MOUT). RUN=False prints the memory only.
import re, json, statistics as st
RUN = False
COND = "graph_F_noside"
side = lambda s: set(re.findall(r"\b(left|right) kidney", s, re.I))
both = re.compile(r"\bboth\b|\ball\b|bilateral|right and left|left and right", re.I)
keep = [n for n in T1 if not (len({x.lower() for x in side(text[n])}) == 1 and not both.search(text[n]))]
for n in T1:
    print(("KEEP " if n in keep else "DROP ") + text[n])
M = mem(keep)
print(f"\n===== {COND}: {tk(M)} tokens =====\n{M}")
if RUN:
    done = {r["seed"] for r in load(MOUT) if r["cond"] == COND}
    for seed in [0, 1, 2, 3, 4, 5]:
        if seed in done: continue
        r = gen_labeled(FINAL, paths, seed, 8192, hint=M)
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        rec = {"cond": COND, "seed": seed, "mem_tokens": tk(M), "pred": pred, "right": pred == case["answer"],
               "retrieved": [text[n] for n in keep], **r}
        with open(MOUT, "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{COND} seed {seed} | {r['total_tokens']:>5} tok | pred={pred} {'right' if rec['right'] else 'WRONG'}")
    for cond in ["none", "graph_F_findings", "graph_F_noopt", COND]:
        rs = [r for r in load(BOUT) + load(MOUT) if r["cond"] == cond]
        g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
        print(f"{cond:>17}: right {sum(r['right'] for r in rs)}/{len(rs)} | {[r['pred'] for r in rs]} | total {g + m:,.0f}")
