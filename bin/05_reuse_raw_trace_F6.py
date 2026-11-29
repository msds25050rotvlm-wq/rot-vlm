# CELL R5: reuse the 8B's OWN correct F6 trace ("force on the loop") on F7 ("force on the magnet").
# Why: the F4 trace has the 5 shared steps but not the force step. The F6 trace has the 5 steps PLUS the force step.
#      If "reuse saves what overlaps" is right, F6 notes should save more on F7 than F4 notes did.
# Pre-registered (fixed before running):
#   source = the lowest-seed F6 run that is correct AND finished, answer-letter sentences removed (same rule as R3)
#   target = F7 | conditions: prompt_reusedF6_clean, think_reusedF6_clean | 6 seeds | cap 12,288
#   same wording as the F4 clean runs, so F4 notes vs F6 notes is a fair comparison
#   compared with the F7 rows already in magnet_reuse_F4_8b.jsonl (none, prompt_reused_clean, think_reused_clean)
# Needs gen_img, MAGNET_IMG, OUT, D and the 8B loaded (same session as R3; if Colab restarted, rerun the setup/splice cell first).
import os, re, json, shutil, statistics, torch

CAP, SEEDS, TARGET = 12288, [0, 1, 2, 3, 4, 5], "F7 force magnet"
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
F6 = next(k for k in fam if k.startswith("F6"))

# --- 1. the source: the model's own correct F6 trace, cleaned ---
src = next((x for x in sorted(fam[F6]["runs"], key=lambda x: x["seed"]) if x["correct"] and x["finished"]), None)
assert src, "no correct, finished F6 run"
ANS = re.compile(r"[^.\n]*\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b[^.\n]*[.\n]?", re.I)
SOURCE_F6 = ANS.sub("", src["thinking"])
print(f"source: {F6} seed {src['seed']} | {tk(src['thinking'])} -> {tk(SOURCE_F6)} tokens after cleaning | "
      f"answer-letter sentences left: {len(ANS.findall(SOURCE_F6))}")
for pat, what in [(r"force on the magnet|magnet (?:is|will be|would be) (?:pulled|pushed|attracted)", "talks about the force on the MAGNET (F7's answer may be in it)"),
                  (r"third law|equal and opposite", "uses Newton's third law (the step F7 needs)")]:
    if re.search(pat, SOURCE_F6, re.I):
        print("  NOTE: the source", what)
print("  source ends with:", SOURCE_F6[-300:].replace("\n", " "))

# --- 2. same wording as R3 ---
def prompt_with(notes, prompt):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + prompt
def think_with(notes):
    return notes + "\n\nThat was some earlier reasoning of mine. First,"
CONDS = {"prompt_reusedF6_clean": lambda p: (prompt_with(SOURCE_F6, p), ""),
         "think_reusedF6_clean":  lambda p: (p, think_with(SOURCE_F6))}
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

# --- 3. run (saved after every run; rerunning the cell skips what is done) ---
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"          # same file as R3, new condition names
done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))}
base_prompt, gold = fam[TARGET]["prompt"], fam[TARGET]["gold"]
for cond, make in CONDS.items():
    for seed in SEEDS:
        if (TARGET, cond, seed) in done:
            continue
        prompt, hint = make(base_prompt)
        r = gen_img(prompt, MAGNET_IMG, seed, CAP, hint)
        r.update(target=TARGET, cond=cond, seed=seed, correct=letter(r["answer"]) == gold)
        with open(FILE_R, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{cond:22s} seed {seed} | total {r['total_tokens']:6d} | finished = {r['finished']} | "
              f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- 4. summary: F4 notes vs F6 notes on F7 ---
rows = [json.loads(l) for l in open(FILE_R)]
print(f"\n=== {TARGET} (gold {gold}): F4 notes (no force step) vs F6 notes (with force step) ===")
print(f"{'condition':24s} n  median tokens (range)    correct  letters by seed")
for cond in ["none", "prompt_reused_clean", "prompt_reusedF6_clean", "think_reused_clean", "think_reusedF6_clean"]:
    rs = [x for x in rows if x["target"] == TARGET and x["cond"] == cond]
    if cond == "none":
        rs = fam[TARGET]["runs"] + rs
    if not rs:
        continue
    rs = sorted(rs, key=lambda x: x["seed"]); tot = [x["total_tokens"] for x in rs]
    print(f"{cond:24s} {len(rs)}  {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(52) +
          f"{sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}      " + " ".join(letter(x["answer"]) for x in rs))
print("\nA = 'to the left' (the usual mistake), B = 'to the right' (correct), C = 'zero'.")
