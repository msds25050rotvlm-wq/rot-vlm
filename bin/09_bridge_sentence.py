# CELL Y: same findings memory as Cell X, inside <think>, but with an explicit "this question is different" bridge.
# Why: in Cell X, findings inside <think> gave 2/6 on F7 (four seeds answered A = the force-on-the-LOOP answer).
#      Our bridge said only "That was some earlier reasoning of mine. First," - it never told the model the question changed.
#      Atique's bridge does ("This problem is different ... must redo every step"). If the bridge is what rescues the
#      <think> placement, this goes to 5-6/6; if it stays at A, the placement itself is broken for this model.
# Pre-registered: target F7 (then F1), memory identical to Cell X (read back from the saved rows), 6 seeds, cap 12,288.
# Needs gen_img, MAGNET_IMG, OUT, D, the 8B loaded, and Cell X's rows in magnet_reuse_F4_8b.jsonl.
import os, re, json, shutil, statistics, torch

CAP, SEEDS = 12288, [0, 1, 2, 3, 4, 5]
TARGET_PREFIXES = ["F7", "F1"]
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
rows = [json.loads(l) for l in open(FILE_R)]

def think_bridge(notes):
    return (notes + "\n\nThat was my reasoning on other questions about this same figure. "
            "This question is different, so I can reuse those facts but must answer this question on its own. First,")
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

done = {(r["target"], r["cond"], r["seed"]) for r in rows}
for pre in TARGET_PREFIXES:
    TARGET = next(k for k in fam if k.startswith(pre))
    base_prompt, gold = fam[TARGET]["prompt"], fam[TARGET]["gold"]
    # the exact memory Cell X used for this target (saved on every *_findings row)
    notes = next(r["memory"] for r in rows if r["target"] == TARGET and r["cond"] == "think_findings")
    print(f"\n===== target {TARGET} (gold {gold}) | memory = {tk(notes)} tokens (same as Cell X) =====")
    print(think_bridge(notes))
    for seed in SEEDS:
        if (TARGET, "think_findings_bridge", seed) in done:
            continue
        r = gen_img(base_prompt, MAGNET_IMG, seed, CAP, think_bridge(notes))
        r.update(target=TARGET, cond="think_findings_bridge", seed=seed, gold=gold, memory=notes,
                 correct=letter(r["answer"]) == gold)
        with open(FILE_R, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"think_findings_bridge seed {seed} | total {r['total_tokens']:6d} | finished = {r['finished']} | "
              f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- summary: the three findings placements side by side, with input tokens ---
rows = [json.loads(l) for l in open(FILE_R)]
for pre in TARGET_PREFIXES:
    TARGET = next(k for k in fam if k.startswith(pre)); gold = fam[TARGET]["gold"]
    print(f"\n=== {TARGET} (gold {gold}) ===")
    print(f"{'condition':24s} n  memory tok  median generated (range)   correct  letters by seed")
    none = sorted(fam[TARGET]["runs"] + [x for x in rows if x["target"] == TARGET and x["cond"] == "none"], key=lambda x: x["seed"])
    tot = [x["total_tokens"] for x in none]
    print(f"{'none':24s} {len(none)}  {'0':>10s}  {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(62) +
          f"{sum(letter(x['answer']) == gold for x in none)}/{len(none)}      " + " ".join(letter(x["answer"]) for x in none))
    for cond in ["prompt_findings", "think_findings", "think_findings_bridge"]:
        rs = sorted([x for x in rows if x["target"] == TARGET and x["cond"] == cond], key=lambda x: x["seed"])
        if not rs: continue
        tot = [x["total_tokens"] for x in rs]
        print(f"{cond:24s} {len(rs)}  {tk(rs[0].get('memory', '')):10d}  {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(62) +
              f"{sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}      " + " ".join(letter(x["answer"]) for x in rs))
print("\nF7: A = force on magnet to the left (= the force-on-the-LOOP answer), B = to the right (correct), C = zero.")
