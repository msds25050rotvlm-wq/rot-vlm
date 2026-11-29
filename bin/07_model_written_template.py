# CELL T: RoT+TI on the VLM -- the paper's own way of reusing thoughts, built from the 8B's OWN reasoning.
# The paper (Sec 4.5, App. D) does NOT splice a raw trace. It inserts a step TEMPLATE inside <think>, framed as
# "I need to follow the given steps to guide me ... I will modify the steps to match the problem", and compares with the
# same template placed in the prompt (RoT). This cell does exactly that, with a template the 8B writes from its own F6 trace.
# Pre-registered (fixed before running):
#   template source = the lowest-seed F6 run that is correct AND finished (same source as R5)
#   the 8B turns that trace into numbered method steps; NO final answers or directions allowed in the template
#   the template is generated ONCE, saved, printed, and the cell STOPS so you can check it; rerun the cell to start the runs
#   targets F7 then F1 | conditions rot_prompt (template in the user message) and rot_ti (template inside <think>, paper wording)
#   6 seeds | cap 12,288 | compared with none, prompt_reusedF6_clean, think_reusedF6_clean already in magnet_reuse_F4_8b.jsonl
# Needs the RESTORE cell (gen_img, MAGNET_IMG, OUT, D, model8, processor8, tk).
import os, re, json, shutil, statistics, torch
from PIL import Image

CAP, SEEDS = 12288, [0, 1, 2, 3, 4, 5]
RUN_NOW = [("F7 force magnet", "rot_prompt"), ("F7 force magnet", "rot_ti"),
           ("F1 poles", "rot_prompt"), ("F1 poles", "rot_ti")]
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
FILE_T = f"{OUT}/magnet_template_F6_8b.json"
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
F6 = next(k for k in fam if k.startswith("F6"))
ANS = re.compile(r"[^.\n]*\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b[^.\n]*[.\n]?", re.I)

# --- 1. the template: the 8B rewrites its own F6 trace as method steps (generated once, then fixed) ---
if not os.path.exists(FILE_T):
    src = next(x for x in sorted(fam[F6]["runs"], key=lambda x: x["seed"]) if x["correct"] and x["finished"])
    ask = ("Below is reasoning I wrote earlier while solving a question about this figure. Rewrite it as a short, general "
           "template of numbered method steps that could guide the solution of OTHER questions about the same figure.\n"
           "Rules: write 'Step 1:', 'Step 2:', ... (4 to 7 steps). Each step names the physics principle and what to check in "
           "the figure. Do NOT state any final answer, any force direction, or any option letter. "
           "Output only the steps, nothing else.\n\nMy earlier reasoning:\n" + src["thinking"])
    r = gen_img(ask, MAGNET_IMG, 0, 4096, "")
    template = r["answer"].strip()
    template = ANS.sub("", template)
    json.dump({"source": F6, "source_seed": src["seed"], "template": template, "gen_tokens": r["total_tokens"]}, open(FILE_T, "w"))
    shutil.copytree(OUT, D, dirs_exist_ok=True)
    print(f"TEMPLATE written from {F6} seed {src['seed']} ({r['total_tokens']} tokens to write it; template = {tk(template)} tokens)\n")
    print(template)
    print("\n>>> CHECK IT: numbered steps, no 'left'/'right' answers, no option letters. "
          "If it leaks the answer, delete the file magnet_template_F6_8b.json on Drive and in rot_onebyone, and rerun. "
          "If it is fine, rerun this cell to start the runs.")
    raise SystemExit

T = json.load(open(FILE_T))["template"]
print(f"template loaded ({tk(T)} tokens):\n{T}\n")
for w in ["to the left", "to the right", "leftward", "rightward"]:
    if w in T.lower():
        print(f"WARNING: template contains '{w}' -- it may leak a direction; report this")

# --- 2. the paper's wording, verbatim (App. D) ---
INSTR = ("You are given a template to solve the problem. Use the given steps if applicable otherwise use them to guide "
         "your reasoning and present the solution steps logically to solve this problem: ")
def rot_prompt(q):          # RoT: template in the user message, <think> starts empty
    return INSTR + T + "\nProblem: " + q, ""
def rot_ti(q):              # RoT+TI: instruction + problem in the user message, template inside <think>
    hint = ("I need to follow the given steps to guide me in reasoning to solve the problem. I will follow each step and "
            "modify the steps to make them match the problem and then solve the problem accordingly. The template is. "
            + T + " Strictly following the given steps for guidance, I will now solve the problem starting from the step 1. Using step 1")
    return INSTR + "Problem: " + q, hint
CONDS = {"rot_prompt": rot_prompt, "rot_ti": rot_ti}
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

# --- 3. run ---
done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))}
for target_q, cond in RUN_NOW:
    base_prompt, gold = fam[target_q]["prompt"], fam[target_q]["gold"]
    for seed in SEEDS:
        if (target_q, cond, seed) in done:
            continue
        prompt, hint = CONDS[cond](base_prompt)
        r = gen_img(prompt, MAGNET_IMG, seed, CAP, hint)
        r.update(target=target_q, cond=cond, seed=seed, correct=letter(r["answer"]) == gold)
        with open(FILE_R, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{target_q:16s} {cond:11s} seed {seed} | total {r['total_tokens']:6d} | finished = {r['finished']} | "
              f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- 4. summary: raw trace vs template, prompt vs <think> ---
rows = [json.loads(l) for l in open(FILE_R)]
for target_q in ["F7 force magnet", "F1 poles"]:
    gold = fam[target_q]["gold"]
    print(f"\n=== {target_q} (gold {gold}) ===")
    print(f"{'condition':24s} {'what':34s} n  median (range)          correct  letters")
    for cond, what in [("none", "no help"),
                       ("prompt_reusedF6_clean", "raw F6 trace, prompt"), ("think_reusedF6_clean", "raw F6 trace, <think>"),
                       ("prompt_reused", "raw F4 trace, prompt"), ("think_reused", "raw F4 trace, <think>"),
                       ("rot_prompt", "F6 template, prompt (RoT)"), ("rot_ti", "F6 template, <think> (RoT+TI)")]:
        rs = [x for x in rows if x["target"] == target_q and x["cond"] == cond]
        if cond == "none":
            rs = fam[target_q]["runs"] + rs
        if not rs:
            continue
        rs = sorted(rs, key=lambda x: x["seed"]); tot = [x["total_tokens"] for x in rs]
        print(f"{cond:24s} {what:34s} {len(rs)}  {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(84) +
              f"{sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}      " + " ".join(letter(x["answer"]) for x in rs))
