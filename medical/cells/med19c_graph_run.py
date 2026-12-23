# MED STEP 19c (GPU): run the two graph-retrieved memories from med19b. Same session (uses T1, T2, mem, text, gen_labeled,
# FINAL, paths, case, letter, load, tk, BOUT, MOUT). Saves to MOUT like every other condition, so the summary compares them.
#   graph_F_findings : Walk F on finding-steps only, the paper's query (full question)       -> 6 seeds
#   graph_F_noopt    : same, query = question without the answer options                     -> 3 seeds (set SEEDS_NOOPT)
import json, statistics as st

SEEDS_MAIN, SEEDS_NOOPT = [0, 1, 2, 3, 4, 5], [0, 1, 2]
RUNS = [("graph_F_findings", T1, SEEDS_MAIN), ("graph_F_noopt", T2, SEEDS_NOOPT)]

for cond, T, seeds in RUNS:
    M = mem(T)
    done = {r["seed"] for r in load(MOUT) if r["cond"] == cond}
    for seed in seeds:
        if seed in done:
            continue
        r = gen_labeled(FINAL, paths, seed, 8192, hint=M)
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        rec = {"cond": cond, "seed": seed, "mem_tokens": tk(M), "pred": pred, "right": pred == case["answer"],
               "retrieved": [text[n] for n in T], **r}
        with open(MOUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{cond} seed {seed} | {r['total_tokens']:>5} tok | pred={pred or '?'} {'right' if rec['right'] else 'WRONG'}"
              f"{'' if r['finished'] else ' | CAP HIT'}")

rows = load(BOUT) + load(MOUT)
print("\nSUMMARY (total = memory + generated)")
for cond in ["none", "own_seed0", "gold_findings", "graph_F_findings", "graph_F_noopt"]:
    rs = [r for r in rows if r["cond"] == cond]
    if rs:
        g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
        print(f"{cond:>17}: right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
              f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f}")
