# MED STEP 10: MedGemma 2 E4B on the SAME 6 diagnosis questions as Qwen-4B (no memory, seed 0, same prompt).
# Run in the same Kaggle session as med9 (uses mg, mgp, gen_mg, picked, D). ~30-40 min.
# Prints each result next to Qwen-4B's, then a summary: does MedGemma think long, and is it more accurate?
import os, re, json, statistics as st

FILE_Q = f"{D}/screen_medthink_4b.jsonl"            # Qwen-4B results (part == "final")
FILE_MGD = f"{D}/diagnosis_medgemma2.jsonl"
SEED, CAP = 0, 8192

FINAL = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
         "Question: What is the most likely diagnosis?\nOptions:\n{opts}\n\n"
         "End with one line: 'Final answer: <letter>'.")

def letter(text):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*\(?([A-E])\b", text, flags=re.I)
    return m[-1].upper() if m else ""

qwen = {r["case"]: r for r in map(json.loads, open(FILE_Q)) if r["part"] == "final"}
done = {}
if os.path.exists(FILE_MGD):
    for l in open(FILE_MGD):
        r = json.loads(l); done[r["case"]] = r

for c in picked:
    r = done.get(c["case"])
    if r is None:
        opts = "\n".join(f"{k}. {v}" for k, v in c["options"].items())
        r = gen_mg(FINAL.format(n=len(c["images"]), h=c["history"], opts=opts), [i["path"] for i in c["images"]], SEED, CAP)
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        r = {"case": c["case"], "gold": c["answer"], "pred": pred, "right": pred == c["answer"], **r}
        with open(FILE_MGD, "a") as f:
            f.write(json.dumps(r) + "\n")
    q = qwen.get(c["case"], {})
    print(f"{c['case']} | gold {c['answer']} | Qwen-4B {q.get('total_tokens','?'):>5} tok pred={q.get('pred','?')} "
          f"{'✓' if q.get('right') else '✗'} | MedGemma {r['total_tokens']:>5} tok pred={r['pred'] or '?'} "
          f"{'✓' if r['right'] else '✗'}{'' if r['finished'] else ' CAP HIT'} ({r['seconds']}s)")

rows = [json.loads(l) for l in open(FILE_MGD)]
qs = [qwen[r["case"]] for r in rows if r["case"] in qwen]
print(f"\nQwen-4B : right {sum(q['right'] for q in qs)}/{len(qs)} | median {st.median([q['total_tokens'] for q in qs]):,.0f} tok"
      f" | >= 2,000 tok: {sum(q['total_tokens'] >= 2000 for q in qs)}/{len(qs)}")
print(f"MedGemma: right {sum(r['right'] for r in rows)}/{len(rows)} | median {st.median([r['total_tokens'] for r in rows]):,.0f} tok"
      f" | >= 2,000 tok: {sum(r['total_tokens'] >= 2000 for r in rows)}/{len(rows)}")

# save MedGemma's diagnosis thinking to a text file, so we can read where its tokens go (like we did for Qwen)
with open(f"{D}/final_thinking_medgemma2.txt", "w") as f:
    for r in rows:
        f.write(f"\n\n################ {r['case']} | {r['total_tokens']} tok | gold={r['gold']} pred={r['pred']}\n")
        f.write(r["thinking"] + "\n\n--- ANSWER ---\n" + r["answer"])
print("thinking saved to", f"{D}/final_thinking_medgemma2.txt")
