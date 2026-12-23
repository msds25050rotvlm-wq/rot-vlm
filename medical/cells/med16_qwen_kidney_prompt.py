# MED STEP 16 (Qwen3-VL-4B-Thinking): same kidney memories, placed in the PROMPT instead of inside <think>.
# Run in the SAME session as med15 (uses own_text, GOLD, case, paths, FINAL, gen_labeled, tk, letter, load, BOUT, MOUT).
# On the magnet, findings in the prompt was the best condition (6/6).
#
# The memory text is exactly the same as in med15 (same sentences, word for word). Only its PLACE changes:
#   <think> version : inside the model's thinking, in its own voice, followed by the trust bridge
#   prompt version  : in the user message, after the clinical history and before the question; no bridge
#                     (the bridge is written in the model's voice, so it belongs only inside <think>)
# 2 conditions x 3 seeds = 6 runs (~30 min). Results go into the same file as med15, so the summary shows all five.
import json, statistics as st

PROMPT_LEAD = "Findings already worked out about these same images in earlier questions:\n"

def with_memory(body):
    head, q = FINAL.split("\n\nQuestion:", 1)
    return f"{head}\n\n{PROMPT_LEAD}{body}\n\nQuestion:{q}"

PMEM = {"own_prompt": own_text, "gold_prompt": GOLD}
for c, body in PMEM.items():
    print(f"================ {c} ({tk(body)} tokens of memory) - the full prompt the model sees ================")
    print(with_memory(body), "\n")

done = {(r["cond"], r["seed"]) for r in load(MOUT)}
for cond, body in PMEM.items():
    for seed in [0, 1, 2]:
        if (cond, seed) in done:
            continue
        r = gen_labeled(with_memory(body), paths, seed, 8192)          # no hint: nothing inside <think>
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        rec = {"cond": cond, "seed": seed, "mem_tokens": tk(body), "pred": pred, "right": pred == case["answer"], **r}
        with open(MOUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{cond:>13} seed {seed} | {r['total_tokens']:>5} tok | memory {rec['mem_tokens']:>3} | pred={pred or '?'} "
              f"{'right' if rec['right'] else 'WRONG'}{'' if r['finished'] else ' | CAP HIT'} ({r['seconds']}s)")

rows = load(BOUT) + load(MOUT)
print(f"\nSUMMARY (correct answer {case['answer']}; generated = thinking + answer; total = memory + generated)")
for cond, where in [("none", "-"), ("own_seed0", "<think>"), ("own_prompt", "prompt"), ("gold_findings", "<think>"), ("gold_prompt", "prompt")]:
    rs = [r for r in rows if r["cond"] == cond]
    if rs:
        g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
        print(f"{cond:>13} ({where:>7}): right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
              f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f} | per seed {[r['total_tokens'] for r in rs]}")
