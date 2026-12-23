# MED STEP 2 (4B, T4): run every picked question ONCE with NO memory, and record how long the model thinks.
# Goal: find images where several questions make the model think a lot -> that is where reuse could save tokens.
# Safe to re-run: each finished run is appended to Drive straight away and skipped next time.
import os, json, re, statistics as st

FILE = f"{D}/screen_4b.jsonl"
SEED, CAP = 0, 8192            # one seed only (screening), and a lower cap than the magnet runs to save time
MAX_Q = 6                       # at most 6 questions per image for today

PROMPT = ("Look at this radiology image and answer the question.\n"
          "Question: {q}\n"
          "End with one line: 'Final answer: <yes / no / a few words>'.")

done = set()
if os.path.exists(FILE):
    for line in open(FILE):
        r = json.loads(line); done.add((r["image"], r["qi"]))

def final_answer(text):
    m = re.findall(r"final answer\s*[:：]\s*(.+)", text, flags=re.I)
    return (m[-1] if m else text.strip().split("\n")[-1]).strip().strip("*. ").lower()

def score(pred, gold):
    """yes/no: exact. Open answers: loose word match, so mark these 'check' and look at them by hand."""
    gold = gold.lower().strip()
    if gold in ("yes", "no"):
        return "right" if pred.startswith(gold) else "wrong"
    return "match?" if (gold in pred or pred in gold) and pred else "check"

for h, v in picked.items():
    for qi, qa in enumerate(v["qas"][:MAX_Q]):
        if (h, qi) in done:
            continue
        r = gen_img(PROMPT.format(q=qa["question"]), v["path"], SEED, CAP)
        pred = final_answer(r["answer"] or r["thinking"][-300:])
        rec = {"image": h, "qi": qi, "question": qa["question"], "gold": qa["answer"], "pred": pred,
               "score": score(pred, qa["answer"]), "seed": SEED, "cap": CAP, **r}
        with open(FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{h} Q{qi} | {r['total_tokens']:>5} tok | {r['seconds']:>5}s | {'' if r['finished'] else 'CAP HIT | '}"
              f"gold={qa['answer']!r} pred={pred[:40]!r} -> {rec['score']}")

# ---------- summary: which images make the model think the most, over several questions? ----------
rows = [json.loads(l) for l in open(FILE)]
print("\nPER IMAGE")
for h in picked:
    rs = [r for r in rows if r["image"] == h]
    if not rs: continue
    toks = [r["total_tokens"] for r in rs]
    long_q = sum(t >= 2000 for t in toks)
    print(f"{h}: {len(rs)} questions | median {st.median(toks):,.0f} tok | max {max(toks):,} | "
          f"{long_q} questions >= 2,000 tok | right {sum(r['score']=='right' for r in rs)}, "
          f"wrong {sum(r['score']=='wrong' for r in rs)}, open-to-check {sum(r['score'] in ('check','match?') for r in rs)}")
print("\nA good image for the reuse test = several questions with long thinking (>= 2,000 tokens).")
