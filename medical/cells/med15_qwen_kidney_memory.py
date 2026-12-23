# MED STEP 15 (Qwen3-VL-4B-Thinking): reuse test on the KIDNEY patient (case10225, correct answer A. Renal lymphoma).
# Run in the SAME session as med14 (uses model4, gen_labeled, tk, letter, load, case, paths, D, WOUT, BOUT, FINAL).
#
# TWO PHASES:  RUN = False -> builds and PRINTS both memories, then stops.   RUN = True -> 6 diagnosis runs.
# Conditions (diagnosis question identical to the med14 baseline; scans labelled "Image 1..4"):
#   none           : already run in med14 (0/3, all C)
#   own_seed0      : Qwen's OWN THINKING, word for word, from the FIRST run (seed 0) of every warm-up K1-K5.
#                    No answer key is used to choose them (they all happen to be correct on this case).
#   gold_findings  : the expert summary's image facts as plain sentences (upper bound)
# Memory goes inside <think>, followed by the same trust bridge as the magnet ("this same figure" -> "these same images").
import os, re, json, statistics as st

RUN = False
SEEDS, CAP = [0, 1, 2], 8192
MOUT = f"{D}/memory_test_qwen4b.jsonl"

BRIDGE = ("Those are facts I already worked out correctly about these same images, so I will use them directly instead of "
          "recomputing them. This question is different, so I only need to work out what is still missing. First,")

warm = {(r["w"], r["seed"]): r for r in load(WOUT)}
sents = lambda text: [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]

# memory must state image facts only: never a sentence that names a diagnosis (that would push towards an answer)
DIAGNOSES = ["lymphoma", "pyelonephritis", "infarct", "metastas", "neoplas", "tumor", "tumour", "carcinoma", "abscess", "cancer"]

def pick(w, seed, must, avoid=(), need=(), k=2):
    """Last k sentences of that run's THINKING that contain a `must` word, any `need` word (if given),
    no `avoid` word and no diagnosis name. Selection only, no rewriting."""
    found = [s for s in sents(warm[(w, seed)]["thinking"])
             if any(m in s.lower() for m in must)
             and (not need or any(n in s.lower() for n in need))
             and not any(a in s.lower() for a in list(avoid) + DIAGNOSES)]
    return found[-k:]

own_parts = {
    "K1 seed 0 (several lesions)": pick("K1", 0, ["several", "multiple"]),
    "K2 seed 0 (both kidneys)":    pick("K2", 0, ["both"]),
    "K3 seed 0 (darker)":          pick("K3", 0, ["darker", "lower density", "hypodense", "lower attenuation"]),
    "K4 seed 0 (solid)":           pick("K4", 0, ["solid"]),
    # only sentences that SAY the lesions are not wedge-shaped (a negation), not ones that describe what a wedge would mean
    "K5 seed 0 (not wedge-shaped)": pick("K5", 0, ["wedge"], need=["no ", "not ", "none", "don't", "doesn't", "aren't", "isn't"],
                                         avoid=["characteristic", "can present", "typical", "would", "if ", "let's check", "let me check"]),
}
own_text = "\n".join(s for v in own_parts.values() for s in v)

GOLD = ("Ultrasound shows multiple hypoechoic nodules. On contrast CT there are multiple lesions in both kidneys, darker than "
        "the normal kidney, with low contrast enhancement and a diffuse distribution. The MRI shows the same multiple nodular areas.")

wrap = lambda body: "Earlier, I examined these same images and worked out:\n" + body + "\n\n" + BRIDGE
MEM = {"own_seed0": wrap(own_text), "gold_findings": wrap(GOLD)}

print("================ own_seed0: where each selected sentence comes from ================")
for src, ss in own_parts.items():
    print(f"\n[{src}]  {len(ss)} sentence(s)")
    for s in ss:
        print("   -", s)
    if not ss:
        print("   (nothing matched - tell Claude; this piece will be empty)")
for c in MEM:
    print(f"\n================ {c}: exactly what goes inside <think> ({tk(MEM[c])} tokens) ================\n{MEM[c]}")

if not RUN:
    print("\nRUN = False: memories printed only. Check them, then set RUN = True and run this cell again.")
else:
    done = {(r["cond"], r["seed"]) for r in load(MOUT)}
    for cond in MEM:
        for seed in SEEDS:
            if (cond, seed) in done:
                continue
            r = gen_labeled(FINAL, paths, seed, CAP, hint=MEM[cond])
            pred = letter(r["answer"]) or letter(r["thinking"][-400:])
            rec = {"cond": cond, "seed": seed, "mem_tokens": tk(MEM[cond]), "pred": pred, "right": pred == case["answer"], **r}
            with open(MOUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{cond:>13} seed {seed} | {r['total_tokens']:>5} tok | memory {rec['mem_tokens']:>3} | pred={pred or '?'} "
                  f"{'right' if rec['right'] else 'WRONG'}{'' if r['finished'] else ' | CAP HIT'} ({r['seconds']}s)")

    rows = load(BOUT) + load(MOUT)
    print(f"\nSUMMARY (correct answer {case['answer']}; generated = thinking + answer; total = memory + generated)")
    for cond in ["none", "own_seed0", "gold_findings"]:
        rs = [r for r in rows if r["cond"] == cond]
        if rs:
            g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
            print(f"{cond:>13}: right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
                  f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f} | per seed {[r['total_tokens'] for r in rs]}")
