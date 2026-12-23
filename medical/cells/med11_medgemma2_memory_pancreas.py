# MED STEP 11: FIRST MEMORY TEST with MedGemma 2, on the pancreas patient (case10728).
# Why this case: MedGemma's own checklist got the deciding facts right (fluid collection, rim enhancement),
# and with NO memory it reached the right diagnosis (E) but needed 8,122 tokens. Can its own earlier thinking
# get it to the same answer in fewer tokens?
#
# Conditions (memory = MedGemma's OWN checklist THINKING, verbatim, selection only, placed at the start of its thought block):
#   none        : no memory (seed 0 already exists from med10; we add seed 1 because single runs vary)
#   own_all     : its thinking from all 5 checklist questions (includes its WRONG "liver" location)
#   own_checked : only the 3 checklist answers it got right (nature, number, contrast), hand-checked like walk_E
# Run in the same Kaggle session (uses mg, mgp, gen_mg, mtk, picked, D). 5 runs, roughly 1-1.5 hours in total.
import os, re, json, statistics as st

CASE = "case10728"
FILE_MGD = f"{D}/diagnosis_medgemma2.jsonl"
FILE_MG = f"{D}/checklist_medgemma2.jsonl"
OUT = f"{D}/memory_medgemma2_{CASE}.jsonl"
CAP = 8192
PLAN = [("none", 1), ("own_all", 0), ("own_checked", 0), ("own_all", 1), ("own_checked", 1)]

BRIDGE = ("Those are facts I already worked out about these same images, so I will use them directly instead of "
          "re-examining everything. This question is different, so I only need to work out what is still missing. First,")
FINAL = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
         "Question: What is the most likely diagnosis?\nOptions:\n{opts}\n\n"
         "End with one line: 'Final answer: <letter>'.")

def letter(text):            # now also reads 'Final answer: <D>' (MedGemma's format)
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(]?\s*([A-E])\b", text, flags=re.I)
    return m[-1].upper() if m else ""

c = next(x for x in picked if x["case"] == CASE)
check = {r["q"]: r for r in map(json.loads, open(FILE_MG)) if r["case"] == CASE}

def excerpt(r):
    """Selection only, no rewriting: the last 2 blocks of its thinking, where it states what it concluded."""
    blocks = [b.strip() for b in r["thinking"].split("\n\n") if b.strip()]
    return "\n\n".join(blocks[-2:])

def memory(keys):
    parts = [f"Q: {check[k]['question']}\n{excerpt(check[k])}" for k in keys]
    return "Earlier, I examined these same images:\n\n" + "\n\n".join(parts) + "\n\n" + BRIDGE

MEM = {"none": "",
       "own_all": memory(["location", "nature", "number", "contrast", "organ"]),
       "own_checked": memory(["nature", "number", "contrast"])}
for k in ["own_all", "own_checked"]:
    print(f"\n========== {k} memory: {mtk(MEM[k])} tokens ==========\n{MEM[k]}")

done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["cond"], r["seed"])] = r

opts = "\n".join(f"{k}. {v}" for k, v in c["options"].items())
prompt = FINAL.format(n=len(c["images"]), h=c["history"], opts=opts)
print(f"\n{CASE} | gold {c['answer']}. {c['answer_text']}")
for cond, seed in PLAN:
    r = done.get((cond, seed))
    if r is None:
        r = gen_mg(prompt, [i["path"] for i in c["images"]], seed, CAP, hint=MEM[cond])
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        r = {"case": CASE, "cond": cond, "seed": seed, "mem_tokens": mtk(MEM[cond]) if MEM[cond] else 0,
             "gold": c["answer"], "pred": pred, "right": pred == c["answer"], **r}
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
    print(f"{cond:>11} seed {seed} | {r['total_tokens']:>5} tok | memory {r['mem_tokens']:>4} | pred={r['pred'] or '?'} "
          f"{'✓' if r['right'] else '✗'}{'' if r['finished'] else ' CAP HIT'} ({r['seconds']}s)")

# summary, including the seed-0 no-memory run from med10
rows = [json.loads(l) for l in open(OUT)]
r0 = next(json.loads(l) for l in open(FILE_MGD) if json.loads(l)["case"] == CASE)
rows.append({"cond": "none", "seed": 0, "mem_tokens": 0, "total_tokens": r0["total_tokens"],
             "right": letter(r0["answer"]) == c["answer"]})
print("\nSUMMARY (generated = thinking + answer; total = memory + generated)")
for cond in ["none", "own_all", "own_checked"]:
    rs = [r for r in rows if r["cond"] == cond]
    if rs:
        g = st.median([r["total_tokens"] for r in rs])
        print(f"{cond:>11}: right {sum(r['right'] for r in rs)}/{len(rs)} | median generated {g:,.0f} | "
              f"memory {rs[0]['mem_tokens']:,} | total {g + rs[0]['mem_tokens']:,.0f} | per seed {[r['total_tokens'] for r in rs]}")
