# CELL F: a family of questions about the SAME magnet image, no hints, 3 seeds each.
# Needs gen_img, MAGNET_PROMPT, MAGNET_IMG, OUT, D and the 8B loaded (same session as the splice cell).
# The original full question is NOT rerun: its 6 no-hint runs are read from magnet_reuse_8b.jsonl.
import os, re, json, shutil, statistics, torch

SEEDS = [0, 1, 2]
CAP = 12288                     # same cap as every other magnet run
FILE_F = f"{OUT}/magnet_family_8b.json"
TAIL = "\nThink step by step, then give the letter of the correct answer."
PRE = ("A conducting loop of wire that is initially around a bar magnet is pulled away from the magnet to the right, "
       "as indicated in the figure, inducing a current in the loop. ")

# (name, question, options, gold) -- gold letters are mixed on purpose; check every one against the picture yourself
FAMILY = [
  ("F1 poles",        "Which end of the bar magnet is its north pole?",
                      ["the left end", "the right end", "the figure does not show the poles"], "B"),
  ("F2 field",        "Before the loop moves, which way does the magnet's own field point as it passes through the loop?",
                      ["up", "to the left", "to the right", "down"], "C"),
  ("F3 flux",         "As the loop is pulled to the right, what happens to the magnetic flux through the loop?",
                      ["it decreases", "it increases", "it stays the same"], "A"),
  ("F4 induced field","What is the direction of the magnetic field at the center of the loop due to the induced current?",
                      ["to the left", "the induced field is zero", "to the right"], "C"),
  ("F5 current",      "Seen by someone standing to the right of the loop and looking left toward the magnet, which way does the induced current flow around the loop?",
                      ["clockwise", "counterclockwise", "there is no induced current"], "B"),
  ("F6 force loop",   "What is the direction of the magnetic force on the loop?",
                      ["to the right", "zero", "to the left"], "C"),
  ("F7 force magnet", "What is the direction of the magnetic force on the magnet?",
                      ["to the left", "to the right", "zero"], "B"),
  ("F8 pushed in",    "Suppose instead the loop were pushed to the left, further onto the magnet. What would be the direction of the magnetic field at the center of the loop due to the induced current?",
                      ["to the right", "to the left", "the induced field would be zero"], "B"),
  ("F9 flipped",      "Suppose instead the magnet were turned around, so its north pole is on the left, and the loop is again pulled away to the right. What would be the direction of the force on the magnet?",
                      ["to the right", "to the left", "zero"], "A"),
]

def build(q, opts):
    return PRE + q + "\n" + "\n".join(f"{'ABCDEFGH'[j]}. {o}" for j, o in enumerate(opts)) + TAIL

def letter_ok(answer, gold):
    m = re.findall(r"\b([A-H])\b", answer)
    return bool(m) and m[-1] == gold

res = json.load(open(FILE_F)) if os.path.exists(FILE_F) else {}
for name, q, opts, gold in FAMILY:
    prompt = build(q, opts)
    res.setdefault(name, {"prompt": prompt, "gold": gold, "runs": []})
    for s in SEEDS:
        if any(x["seed"] == s for x in res[name]["runs"]):
            continue
        r = gen_img(prompt, MAGNET_IMG, s, CAP, "")
        r.update(seed=s, correct=letter_ok(r["answer"], gold))
        res[name]["runs"].append(r)
        print(f"{name:16s} seed {s} | total {r['total_tokens']:6d} | thinking {r['think_tokens']:6d} | "
              f"finished = {r['finished']} | correct = {r['correct']} | {r['seconds']}s")
        json.dump(res, open(FILE_F, "w"))
        torch.cuda.empty_cache()
    shutil.copytree(OUT, D, dirs_exist_ok=True)

# add the original full question from the earlier no-hint runs
base = [x for x in map(json.loads, open(f"{OUT}/magnet_reuse_8b.jsonl")) if x["cond"] == "none"]
res["F0 full question"] = {"prompt": MAGNET_PROMPT, "gold": "A", "runs": base}
json.dump(res, open(FILE_F, "w")); shutil.copytree(OUT, D, dirs_exist_ok=True)

print(f"\n{'question':17s} n  finished  correct  median tokens (range)")
for name, v in res.items():
    rs = v["runs"]; tot = [x["total_tokens"] for x in rs]
    print(f"{name:17s} {len(rs)}  {sum(x['finished'] for x in rs)}/{len(rs)}       {sum(bool(x['correct']) for x in rs)}/{len(rs)}"
          f"      {statistics.median(tot):7.0f} ({min(tot)}-{max(tot)})")
