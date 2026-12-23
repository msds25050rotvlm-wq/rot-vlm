# MED STEP 18 (Qwen3-VL-4B-Thinking): kidney patient, own memory with CONFIDENT, SELF-CONTAINED sentences only.
# Run in the SAME session as med15 (uses warm, sents, DIAGNOSES, wrap, case, paths, FINAL, gen_labeled, tk, letter, load, BOUT, MOUT).
#
# Why: in the failed own-memory run (seed 3) the model ignored its memory and re-examined the scans. The memory sounded
# unsure ("Let's assume ... darker", "maybe ... solid") and had fragments ("So the answer would be several.").
# Same rules as before (Qwen's own THINKING, word for word, selection only, no answer key, no diagnosis names), plus:
#   - skip hedged sentences (let's assume, maybe, perhaps, might, could, probably, not sure, I think, wait, questions)
#   - skip fragments: fewer than 7 words, or no anchor word (lesion, kidney, mass, image, CT, ultrasound, MRI ...)
#   - take the first warm-up run (seed 0); only if it has NO sentence that passes, look in seed 1, then seed 2
#     (a fixed rule, not the answer key)
# TWO PHASES: RUN = False prints the memory; RUN = True runs 6 seeds (0-5), compared with own_seed0 (4/6) and none (0/6).
import json, re, statistics as st

RUN = False
SEEDS, CAP = [0, 1, 2, 3, 4, 5], 8192

HEDGES = ["let's assume", "let me assume", "maybe", "perhaps", "might", "could", "possibly", "probably", "not sure",
          "i think", "wait", "so the answer would", "the answer would", "answer:", "let's check", "let me check", "?",
          # conditionals and "still deciding" phrases: they describe what to check, not what was found
          "if ", "would", "need to", "needs to", "the key is", "should", "let's see", "let me see", "whether"]
ANCHORS = ["lesion", "kidney", "mass", "image", "ct", "ultrasound", "mri", "abnormal", "nodule"]
words = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "an", "and", "of", "in", "on", "is", "are", "to", "with", "that", "this", "it", "as", "be"}

def confident(w, must, need=(), avoid=(), k=2):
    """Sentences from the run's THINKING that pass the filters, ranked by how closely they match that same run's
    OWN final answer (the model's own conclusion chooses which of its thinking sentences to keep; no answer key)."""
    for seed in [0, 1, 2]:
        run = warm[(w, seed)]
        found = [s for s in sents(run["thinking"])
                 if any(m in s.lower() for m in must)
                 and (not need or any(n in s.lower() for n in need))
                 and any(a in s.lower() for a in ANCHORS)
                 and len(s.split()) >= 7
                 and not any(h in s.lower() for h in HEDGES + list(avoid) + DIAGNOSES)]
        if found:
            target = words(run["answer"])
            best = sorted(found, key=lambda s: -len(words(s) & target) / max(1, len(words(s))))[:k]
            return seed, [s for s in found if s in best]          # keep their original order
    return None, []

NEG = ["no ", "not ", "none", "don't", "doesn't", "aren't", "isn't"]
parts = {
    "K1 several":    confident("K1", ["several", "multiple", "more than one"]),
    "K2 both":       confident("K2", ["both"]),
    "K3 darker":     confident("K3", ["darker", "lower density", "hypodense", "lower attenuation"]),
    "K4 solid":      confident("K4", ["solid"]),
    "K5 not wedge":  confident("K5", ["wedge"], need=NEG, avoid=["characteristic", "can present", "typical", "would", "if "]),
}
conf_text = "\n".join(s for _, ss in parts.values() for s in ss)
MEM_C = wrap(conf_text)

print("================ own_confident: where each sentence comes from ================")
for name, (seed, ss) in parts.items():
    print(f"\n[{name}]  from seed {seed}  ({len(ss)} sentence(s))")
    for s in ss:
        print("   -", s)
    if not ss:
        print("   (no confident sentence in any seed - this fact is left out)")
print(f"\n================ exactly what goes inside <think> ({tk(MEM_C)} tokens) ================\n{MEM_C}")

if not RUN:
    print("\nRUN = False: memory printed only. Check it, then set RUN = True and run this cell again.")
else:
    done = {r["seed"] for r in load(MOUT) if r["cond"] == "own_confident"}
    for seed in SEEDS:
        if seed in done:
            continue
        r = gen_labeled(FINAL, paths, seed, CAP, hint=MEM_C)
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        uses = any(x in r["thinking"].lower()[:1500] for x in ["earlier", "already", "worked out", "as noted", "from before"])
        rec = {"cond": "own_confident", "seed": seed, "mem_tokens": tk(MEM_C), "pred": pred, "right": pred == case["answer"],
               "refers_to_memory_early": uses, **r}
        with open(MOUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"own_confident seed {seed} | {r['total_tokens']:>5} tok | pred={pred or '?'} {'right' if rec['right'] else 'WRONG'}"
              f" | mentions its memory early: {'yes' if uses else 'no'}{'' if r['finished'] else ' | CAP HIT'}")

    rows = load(BOUT) + load(MOUT)
    print("\nSUMMARY (6 runs each where available; total = memory + generated)")
    for cond in ["none", "own_seed0", "own_confident", "gold_findings"]:
        rs = [r for r in rows if r["cond"] == cond]
        if rs:
            g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
            print(f"{cond:>14}: right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
                  f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f}")
