# MED STEP 17 (Qwen3-VL-4B-Thinking): does the word "wedge" in the memory prime the wrong answer (D. renal infarction)?
# Run in the SAME session as med15/med16 (uses own_parts, wrap, MEM, case, paths, FINAL, gen_labeled, tk, letter, load, BOUT, MOUT).
#
# Same own memory as "own_seed0", inside <think> with the same bridge, but WITHOUT the two K5 sentences
# ("...not wedge-shaped"). Everything else is identical: K1-K4 sentences, word for word, same order.
# A wedge-shaped lesion is the classic sign of infarction, so even "not wedge-shaped" might put infarction in its mind.
#   3/3 and no D  -> the "wedge" mention was the problem
#   D still shows -> the cause is elsewhere; we read the traces
# 3 runs (~15 min).
import json, statistics as st

no_wedge_text = "\n".join(s for src, ss in own_parts.items() if not src.startswith("K5") for s in ss)
MEM_NW = wrap(no_wedge_text)
print(f"================ own_no_wedge: exactly what goes inside <think> ({tk(MEM_NW)} tokens) ================\n{MEM_NW}\n")
assert "wedge" not in MEM_NW.lower(), "a 'wedge' sentence is still in the memory - stop and tell Claude"

done = {(r["cond"], r["seed"]) for r in load(MOUT)}
for seed in [0, 1, 2]:
    if ("own_no_wedge", seed) in done:
        continue
    r = gen_labeled(FINAL, paths, seed, 8192, hint=MEM_NW)
    pred = letter(r["answer"]) or letter(r["thinking"][-400:])
    rec = {"cond": "own_no_wedge", "seed": seed, "mem_tokens": tk(MEM_NW), "pred": pred, "right": pred == case["answer"], **r}
    with open(MOUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"own_no_wedge seed {seed} | {r['total_tokens']:>5} tok | memory {rec['mem_tokens']:>3} | pred={pred or '?'} "
          f"{'right' if rec['right'] else 'WRONG'}{'' if r['finished'] else ' | CAP HIT'} ({r['seconds']}s)")

rows = load(BOUT) + load(MOUT)
print(f"\nSUMMARY (correct answer {case['answer']}; total = memory + generated)")
for cond, where in [("none", "-"), ("own_seed0", "<think>"), ("own_no_wedge", "<think>"), ("own_prompt", "prompt"),
                    ("gold_findings", "<think>"), ("gold_prompt", "prompt")]:
    rs = [r for r in rows if r["cond"] == cond]
    if rs:
        g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
        print(f"{cond:>13} ({where:>7}): right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
              f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f} | per seed {[r['total_tokens'] for r in rs]}")

# the two earlier D answers, to read later: where does infarction come in?
for r in rows:
    if r["pred"] == "D":
        i = r["thinking"].lower().find("infarct")
        print(f"\n--- {r['cond']} seed {r['seed']} (answered D): first mention of infarction, in context ---\n"
              f"{r['thinking'][max(0, i - 600): i + 400] if i >= 0 else '(never mentions infarction in thinking)'}")
