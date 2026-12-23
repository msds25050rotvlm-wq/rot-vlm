# MED STEP 13 (Qwen3-VL-4B-Thinking): the reuse test on the pancreas patient (case10728).
# Run in the SAME session as med12 (uses model4, gen_labeled, case, paths, D, OUT). If the session restarted,
# run med12 first: it skips the finished warm-ups and only reloads the model and the case.
#
# TWO PHASES:
#   RUN = False (first time): builds and PRINTS both memories, then stops. Read them.
#   RUN = True  (second time): runs the diagnosis question, 3 conditions x 3 seeds = 9 runs.
#
# Conditions (the diagnosis question is identical in all three; images labelled "Image 1..5" as in the warm-ups):
#   none          : no memory
#   own_correct   : Qwen's OWN THINKING, word for word, from only the warm-ups it got right
#                   (W6 no fever; W5 seed 1 no leak; W3 the observation "part is brighter", without its wrong explanation)
#   gold_findings : the expert summary's image facts as plain sentences (upper bound, like the magnet "Findings" row)
# Memory goes inside <think>, followed by the same trust bridge as the magnet (only "this same figure" -> "these same images").
import os, re, json, statistics as st

RUN = False
SEEDS, CAP = [0, 1, 2], 8192
MEM_OUT = f"{D}/memory_test_qwen4b.jsonl"

BRIDGE = ("Those are facts I already worked out correctly about these same images, so I will use them directly instead of "
          "recomputing them. This question is different, so I only need to work out what is still missing. First,")

# ---------- own_correct: select sentences from the THINKING of the correct warm-up runs (selection only, no rewriting) ----------
warm = {(r["w"], r["seed"]): r for r in map(json.loads, open(OUT))}
sents = lambda text: [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]

def pick(w, seed, must, avoid=(), k=2):
    """Sentences from that run's thinking that contain one of `must` words and none of `avoid`; the last k (its conclusion)."""
    found = [s for s in sents(warm[(w, seed)]["thinking"])
             if any(m in s.lower() for m in must) and not any(a in s.lower() for a in avoid)]
    return found[-k:]

own_parts = {
    "W6 seed 0 (no fever)": pick("W6", 0, ["fever"]),
    "W5 seed 1 (no leak)": pick("W5", 1, ["leak", "not enhanc", "non-enhanc"]),
    "W3 seed 0 (part is brighter, observation only)": pick("W3", 0, ["brighter"],
        avoid=["solid", "cystic", "necros", "tissue", "composition", "mix", "could indicate", "may suggest", "suggest"]),
}
own_text = "\n".join(s for v in own_parts.values() for s in v)

GOLD = ("The lump is a fluid collection, not uniform inside. Its centre is slightly brighter on the scans without dye, "
        "which suggests recent bleeding. After dye, only its wall enhances slightly. The early dye scan shows no leak, so it "
        "is not actively bleeding. It is separate from the liver and attached to the transverse colon, the duodenum and the "
        "head of the pancreas.")

wrap = lambda body: "Earlier, I examined these same images and worked out:\n" + body + "\n\n" + BRIDGE
MEM = {"none": "", "own_correct": wrap(own_text), "gold_findings": wrap(GOLD)}

print("================ own_correct: where each selected sentence comes from ================")
for src, ss in own_parts.items():
    print(f"\n[{src}]  {len(ss)} sentence(s)")
    for s in ss:
        print("   -", s)
    if not ss:
        print("   (nothing matched - tell Claude; this piece will be empty)")
for c in ["own_correct", "gold_findings"]:
    print(f"\n================ {c}: exactly what goes inside <think> ({tk(MEM[c])} tokens) ================\n{MEM[c]}")

# ---------- the diagnosis question (same wording as the baseline) ----------
opts = "\n".join(f"{k}. {v}" for k, v in case["options"].items())
FINAL = (f"These {len(paths)} images are from one patient's radiology case.\nClinical history: {case['history']}\n\n"
         f"Question: What is the most likely diagnosis?\nOptions:\n{opts}\n\nEnd with one line: 'Final answer: <letter>'.")

def letter(text):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(]?\s*([A-E])\b", text, flags=re.I)
    return m[-1].upper() if m else ""

if not RUN:
    print("\nRUN = False: memories printed only. Check them, then set RUN = True and run this cell again.")
else:
    done = set()
    if os.path.exists(MEM_OUT):
        for l in open(MEM_OUT):
            r = json.loads(l); done.add((r["cond"], r["seed"]))
    for cond in ["none", "own_correct", "gold_findings"]:
        for seed in SEEDS:
            if (cond, seed) in done:
                continue
            r = gen_labeled(FINAL, paths, seed, CAP, hint=MEM[cond])
            pred = letter(r["answer"]) or letter(r["thinking"][-400:])
            rec = {"cond": cond, "seed": seed, "mem_tokens": tk(MEM[cond]) if MEM[cond] else 0,
                   "pred": pred, "right": pred == case["answer"], **r}
            with open(MEM_OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{cond:>13} seed {seed} | {r['total_tokens']:>5} tok | memory {rec['mem_tokens']:>3} | pred={pred or '?'} "
                  f"{'right' if rec['right'] else 'WRONG'}{'' if r['finished'] else ' | CAP HIT'} ({r['seconds']}s)")

    rows = [json.loads(l) for l in open(MEM_OUT)]
    print(f"\nSUMMARY (correct answer {case['answer']}; generated = thinking + answer; total = memory + generated)")
    for cond in ["none", "own_correct", "gold_findings"]:
        rs = [r for r in rows if r["cond"] == cond]
        if rs:
            g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
            print(f"{cond:>13}: right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
                  f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f} | per seed {[r['total_tokens'] for r in rs]}")
