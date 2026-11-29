# CELL R3 (= R2 + clean texts): reuse the 8B's OWN correct F4 trace (the shared 5-step chain) on F1 and F7 -- in the prompt vs inside <think>.
# Pre-registered (fixed before running):
#   source = the lowest-seed F4 run that is correct AND finished, thinking text verbatim
#   targets = F1 (most wasted tokens) and F7 (the weak force step); F9 later if time allows
#   conditions: none (6 seeds: 0-2 already in magnet_family_8b.json + 3-5 here), prompt_reused, prompt_unrelated,
#               think_reused, think_unrelated  | 6 seeds each | cap 12,288 | same neutral wording for reused and unrelated
#   compare TOTAL generated tokens and letter accuracy; the injected text is input, reported separately
# Needs gen_img, MAGNET_IMG, OUT, D, magnet_family_8b.json and the 8B loaded (tk too, if defined; otherwise it is built below).
import os, re, json, shutil, statistics, torch

CAP = 12288
SEEDS = [0, 1, 2, 3, 4, 5]
TARGETS = ["F1 poles", "F7 force magnet"]
RUN_NOW = [("F7 force magnet", c) for c in ["prompt_reused_clean", "prompt_unrelated_clean", "none",
                                           "think_reused_clean", "think_unrelated_clean"]]   # F7 first; F1 clean controls later
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])

fam = json.load(open(f"{OUT}/magnet_family_8b.json"))

# --- 1. the source: the model's own correct F4 trace ---
src = next((x for x in sorted(fam["F4 induced field"]["runs"], key=lambda x: x["seed"])
            if x["correct"] and x["finished"]), None)
assert src, "no correct, finished F4 run"
SOURCE = src["thinking"]
print(f"source: F4 seed {src['seed']} | {tk(SOURCE)} tokens")
for pat, what in [(r"force on the magnet", "mentions the force on the magnet (F7's answer may leak)"),
                  (r"north[^.]{0,40}right|N[^.]{0,20}right end", "states north is on the right (this IS F1's answer)")]:
    if re.search(pat, SOURCE, re.I):
        print("  NOTE: the source", what)

# --- 2. a length-matched unrelated control: the 8B's own correct gas-image reasoning ---
gas_file = f"{OUT}/followups_candidate_3_8b.json"
if not os.path.exists(gas_file):
    gas_file = f"{OUT}/followups_candidate_3.json"; print("WARNING: using the 4B gas traces for the control")
gas = json.load(open(gas_file))
parts, used, target = [], 0, tk(SOURCE)
for g in gas.values():
    for x in g["runs"]:
        if x.get("correct") and x.get("finished", True) and x.get("thinking") and used < 0.9 * target:
            n = tk(x["thinking"])
            if used + n <= 1.3 * target:
                parts.append(x["thinking"]); used += n
UNRELATED = "\n\n".join(parts)
print(f"unrelated control: {used} tokens (source {target})")
if not (0.7 * target <= used <= 1.3 * target):
    print("WARNING: the control is not within 30% of the source length; report it")

# --- 2b. remove every sentence that names an answer letter, from BOTH texts (fixed before running F7) ---
ANS = re.compile(r"[^.\n]*\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b[^.\n]*[.\n]?", re.I)
SOURCE_C, UNRELATED_C = ANS.sub("", SOURCE), ANS.sub("", UNRELATED)
for name, before, after in [("source", SOURCE, SOURCE_C), ("unrelated", UNRELATED, UNRELATED_C)]:
    left = [m.group(0) for m in ANS.finditer(after)]
    print(f"clean {name}: {tk(before)} -> {tk(after)} tokens | answer-letter sentences left: {len(left)}")
if not (0.7 * tk(SOURCE_C) <= tk(UNRELATED_C) <= 1.3 * tk(SOURCE_C)):
    print("WARNING: the clean control is not within 30% of the clean source length; report it")

# --- 3. the same neutral wording for reused and unrelated ---
def prompt_with(notes, prompt):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + prompt
def think_with(notes):
    return notes + "\n\nThat was some earlier reasoning of mine. First,"

CONDS = {"prompt_reused":    lambda p: (prompt_with(SOURCE, p), ""),
         "prompt_unrelated": lambda p: (prompt_with(UNRELATED, p), ""),
         "think_reused":     lambda p: (p, think_with(SOURCE)),
         "think_unrelated":  lambda p: (p, think_with(UNRELATED)),
         "prompt_reused_clean":    lambda p: (prompt_with(SOURCE_C, p), ""),
         "prompt_unrelated_clean": lambda p: (prompt_with(UNRELATED_C, p), ""),
         "think_reused_clean":     lambda p: (p, think_with(SOURCE_C)),
         "think_unrelated_clean":  lambda p: (p, think_with(UNRELATED_C)),
         "none":             lambda p: (p, "")}

def letter_ok(answer, gold):
    m = re.findall(r"\b([A-H])\b", answer)
    return bool(m) and m[-1] == gold

# --- 4. run what RUN_NOW asks for ---
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))} if os.path.exists(FILE_R) else set()
for target_q, cond in RUN_NOW:
    base_prompt, gold = fam[target_q]["prompt"], fam[target_q]["gold"]
    for seed in SEEDS:
        if cond == "none" and seed < 3:
            continue                                   # seeds 0-2 already exist in magnet_family_8b.json
        if (target_q, cond, seed) in done:
            continue
        prompt, hint = CONDS[cond](base_prompt)
        r = gen_img(prompt, MAGNET_IMG, seed, CAP, hint)
        r.update(target=target_q, cond=cond, seed=seed, correct=letter_ok(r["answer"], gold))
        with open(FILE_R, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{target_q:16s} {cond:16s} seed {seed} | total {r['total_tokens']:6d} | finished = {r['finished']} | "
              f"correct = {r['correct']} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- 5. summary (none = family seeds 0-2 + new seeds 3-5) ---
rows = [json.loads(l) for l in open(FILE_R)] if os.path.exists(FILE_R) else []
print("\n=== total generated tokens (the injected notes are input and are not counted) ===")
for target_q in TARGETS:
    print(f"\n{target_q} (gold {fam[target_q]['gold']})")
    for cond in ["none", "prompt_reused", "prompt_unrelated", "think_reused", "think_unrelated",
                 "prompt_reused_clean", "prompt_unrelated_clean", "think_reused_clean", "think_unrelated_clean"]:
        rs = [x for x in rows if x["target"] == target_q and x["cond"] == cond]
        if cond == "none":
            rs = fam[target_q]["runs"] + rs
        if not rs:
            continue
        tot = [x["total_tokens"] for x in rs]
        print(f"  {cond:16s} n={len(rs)} | median {statistics.median(tot):6.0f} (range {min(tot)}-{max(tot)}) | "
              f"finished {sum(x['finished'] for x in rs)}/{len(rs)} | correct {sum(bool(x['correct']) for x in rs)}/{len(rs)}")
print("\nThe *_clean conditions use texts with every answer-letter sentence removed. Compare clean with clean.")
