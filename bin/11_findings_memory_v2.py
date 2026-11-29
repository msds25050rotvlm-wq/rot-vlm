# CELL X2: v2 memory for F7. Same rule as before - we only SELECT sentences the model itself wrote, never write any.
# Two memories, to keep two different questions apart:
#   version A "composition": the base chain + ONE added premise ("the force on the loop is to the left"),
#        with every sentence that states the force on the MAGNET removed. The model must do the last step itself.
#        -> this is the honest test of reasoning reuse.
#   version B "retrieval": version A plus a sentence that states the force on the magnet (F7's answer),
#        taken from another question's trace. -> the easy upper bound, labelled as one.
# Each memory is tested in both places, same wording as before:
#   in the question ("Here are some notes from my earlier work") and inside <think> with the frame-shift bridge.
# Change to the picker (this is the fix): when several sentences state the same step, prefer the plain, unhedged one
#   (no "if / would / should / suppose"), strip a leading "So," / "Therefore," / "Hence,", and prefer one that names
#   a direction where the step is about a direction.
# Needs gen_img, MAGNET_IMG, OUT, D, the 8B loaded.
import os, re, json, shutil, statistics, torch

CAP, SEEDS, TARGET_PREFIX = 12288, [0, 1, 2, 3, 4, 5], "F7"
RUN = ["prompt_v2comp", "think_v2comp_bridge", "prompt_v2retr", "think_v2retr_bridge"]   # trim this list if GPU is tight
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))
TARGET = next(k for k in fam if k.startswith(TARGET_PREFIX))
base_prompt, gold = fam[TARGET]["prompt"], fam[TARGET]["gold"]

# --- the chain we want the memory to state, in order. needs_dir = the step is about a direction ---
STEPS = [
    ("N on right",     r"north pole[^.\n]{0,30}\bright\b|\bN\b[^.\n]{0,25}right (?:end|side)|right[^.\n]{0,20}north pole", False),
    ("lines leave N",  r"(?:field )?lines? (?:come out|emerge|exit|leave|point out|emanate)[^.\n]{0,40}north|out of the north", False),
    ("field at loop",  r"field[^.\n]{0,50}at the (?:loop|position of the loop)[^.\n]{0,40}\bright(?:ward)?\b(?!-hand)", True),
    ("flux decreases", r"flux[^.\n]{0,60}(?:decreas|reduc|drop|less|weaken)", False),
    ("Lenz",           r"\bLenz", False),
    ("induced right",  r"induced[^.\n]{0,60}\bright(?:ward)?\b(?!-hand)", True),
    ("force on loop",  r"force on the (?:loop|coil)[^.\n]{0,60}\bleft(?:ward)?\b"
                       r"|(?:loop|coil)[^.\n]{0,50}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}magnet", True),
    ("3rd law",        r"third law|equal and opposite", False),
]
ANSWER_STEP = ("force on magnet", r"force on (?:the )?(?:bar )?magnet[^.\n]{0,60}\bright(?:ward)?\b"
                                  r"|(?:bar )?magnet[^.\n]{0,40}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}(?:loop|coil)", True)
# anything that hands F7 its answer - removed from version A whatever step it was picked for
EXCL = re.compile(r"force on (?:the )?(?:bar )?magnet[^.\n]{0,100}\b(?:right|left)(?:ward)?\b"
                  r"|(?:bar )?magnet[^.\n]{0,40}(?:is |gets )?(?:attracted|pulled|pushed|moves?)[^.\n]{0,40}"
                  r"(?:(?:toward|towards)[^.\n]{0,20}(?:loop|coil)|to the (?:right|left))", re.I)
HEDGE = re.compile(r"\b(?:if|would|should|suppose|maybe|might|perhaps|seems|probably|let'?s|assume)\b", re.I)
BAD   = re.compile(r"^\s*(?:wait|hmm|but|actually|alternatively|let'?s|suppose|if\b|imagine|maybe|perhaps)\b|\?"
                   r"|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b", re.I)
LEAD  = re.compile(r"^(?:-\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+|okay,?\s+)+", re.I)
DIR   = re.compile(r"\b(?:left|right)(?:ward)?\b", re.I)

def sentences(t):
    t = re.sub(r"^\s*\d+\.\s*", "", t, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]
def clean(s):
    s = LEAD.sub("", s).strip()
    return s[0].upper() + s[1:] if s else s
def score(s, needs_dir):
    sc = len(s) / 120.0 + 3 * len(HEDGE.findall(s)) + s.count("(")
    if needs_dir and not DIR.search(s): sc += 5
    return sc

# --- candidate pool: every correct, finished baseline run EXCEPT the target question's own ---
pool = []
for q, v in fam.items():
    if q == TARGET: continue
    for run in v["runs"]:
        if not (run.get("correct") and run.get("finished")): continue
        for s in sentences(run.get("thinking", "")):
            if BAD.search(s) or len(s) > 240: continue
            pool.append((q, run["seed"], clean(s)))
print(f"candidate pool: {len(pool)} clean sentences from {len({q for q,_,_ in pool})} other questions\n")

def pick(step, pat, needs_dir, forbid_answer):
    cands = [(score(s, needs_dir), q, sd, s) for q, sd, s in pool
             if re.search(pat, s, re.I) and not (forbid_answer and EXCL.search(s))]
    if not cands: return None
    sc, q, sd, s = min(cands, key=lambda c: c[0])
    print(f"  [{step:16s}] {q} seed {sd}: {s}")
    return s

MEM = {}
for name, use_answer in [("v2comp", False), ("v2retr", True)]:
    print(f"--- memory {name} ---")
    steps = STEPS + ([ANSWER_STEP] if use_answer else [])
    lines, seen = [], set()
    for step, pat, nd in steps:
        s = pick(step, pat, nd, forbid_answer=not use_answer)
        if s and s not in seen:
            lines.append("- " + s); seen.add(s)
        elif not s:
            print(f"  [{step:16s}] -- nothing selectable --")
    MEM[name] = "\n".join(lines)
    print(f"  => {len(lines)} sentences, {tk(MEM[name])} tokens\n")
assert not EXCL.search(MEM["v2comp"]), "version A still contains the answer - check EXCL"
print("version A (composition) does NOT state the force on the magnet. Good.\n")

# --- same wording as every earlier condition ---
def prompt_with(notes, p):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + p
def think_bridge(notes):
    return (notes + "\n\nThat was my reasoning on other questions about this same figure. "
            "This question is different, so I can reuse those facts but must answer this question on its own. First,")
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"
def final_sign(th, ans):
    """what the run CONCLUDED about the interaction - this is the thing that decides the answer"""
    tail = " ".join(sentences(th + "\n" + ans)[-6:])
    a, r = bool(re.search(r"attract", tail, re.I)), bool(re.search(r"repel|repuls", tail, re.I))
    return "attract" if a and not r else "repel" if r and not a else "both" if a and r else "-"

CONDS = {"prompt_v2comp":       lambda p: (prompt_with(MEM["v2comp"], p), ""),
         "think_v2comp_bridge": lambda p: (p, think_bridge(MEM["v2comp"])),
         "prompt_v2retr":       lambda p: (prompt_with(MEM["v2retr"], p), ""),
         "think_v2retr_bridge": lambda p: (p, think_bridge(MEM["v2retr"]))}
FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))} if os.path.exists(FILE_R) else set()
for cond in RUN:
    for seed in SEEDS:
        if (TARGET, cond, seed) in done: continue
        prompt, hint = CONDS[cond](base_prompt)
        r = gen_img(prompt, MAGNET_IMG, seed, CAP, hint)
        r.update(target=TARGET, cond=cond, seed=seed, gold=gold,
                 memory=MEM["v2retr"] if "retr" in cond else MEM["v2comp"], correct=letter(r["answer"]) == gold)
        with open(FILE_R, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{cond:22s} seed {seed} | total {r['total_tokens']:6d} | answer {letter(r['answer'])} | "
              f"correct = {r['correct']} | concluded {final_sign(r['thinking'], r['answer'])} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- summary: everything we have on F7, with the input cost and what each run concluded ---
rows = [json.loads(l) for l in open(FILE_R)]
ORDER = ["none", "prompt_reused_clean", "prompt_reusedF6_clean", "think_reusedF6_clean", "rot_prompt", "rot_ti",
         "prompt_findings", "think_findings", "think_findings_bridge",
         "prompt_v2comp", "think_v2comp_bridge", "prompt_v2retr", "think_v2retr_bridge"]
print(f"\n=== {TARGET} (gold {gold} = force on the magnet is to the RIGHT) ===")
print(f"{'condition':24s} n  memory  median generated (range)   correct  concluded repel  letters")
for cond in ORDER:
    rs = fam[TARGET]["runs"] + [x for x in rows if x["target"] == TARGET and x["cond"] == "none"] if cond == "none" \
         else [x for x in rows if x["target"] == TARGET and x["cond"] == cond]
    if not rs: continue
    rs = sorted(rs, key=lambda x: x["seed"]); tot = [x["total_tokens"] for x in rs]
    rep = sum(final_sign(x.get("thinking", ""), x.get("answer", "")) == "repel" for x in rs)
    print(f"{cond:24s} {len(rs)}  {tk(rs[0].get('memory', '')):6d}  {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(60)
          + f"{sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}      {rep}/{len(rs)}            "
          + " ".join(letter(x["answer"]) for x in rs))
print("\nA = to the left (wrong), B = to the right (correct), C = zero.")
print("'concluded repel' is the mechanism check: if the wrong answers stop when the runs stop concluding 'repel',")
print("the missing premise was the cause. v2retr is the upper bound - its memory contains the answer.")
