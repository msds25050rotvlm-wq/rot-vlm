# MED STEP 3 (4B, T4): screen Step-CoT chest X-rays. Each X-ray has 7 questions that form a diagnostic chain:
#   1 abnormal radiodensity? -> 2 distribution -> 3 pattern -> 4 location -> 5 morphology -> 6 secondary signs -> 7 diagnosis
# Later questions build on earlier ones, which is exactly where reusing the model's own earlier reasoning could save tokens.
# Run in the SAME session as med1 (it uses model4, gen_img and D from there). Safe to re-run: finished runs are skipped.
# The full dataset is ~35 GB, so we download ONLY data.json (~38 MB) and the few X-ray images we pick.
import os, json, re, random, statistics as st
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "fl-15o/Step-CoT"
S = f"{D}/stepcot"; os.makedirs(f"{S}/images", exist_ok=True)
FILE = f"{S}/screen_stepcot_4b.jsonl"
N_CASES, SEED, CAP = 3, 0, 8192          # 3 X-rays x 7 questions = 21 runs (about 15-25 minutes at T4 speed)

# ---------- 1. Read the questions ----------
data = json.load(open(hf_hub_download(REPO, "data.json", repo_type="dataset")))
cases = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
print(f"{len(cases)} cases | fields: {list(cases[0].keys())}")
print("example image_path:", cases[0].get("image_path"))

# ---------- 2. Pick X-rays: abnormal (step 1 is not 'No abnormality') with all 7 steps answered, one per source ----------
PICK = f"{S}/picked_cases.json"
if not os.path.exists(PICK):
    blank = lambda a: str(a).strip().lower() in ("n/a", "no answer", "", "none")
    ok = [c for c in cases if len(c["vqa_chain"]) == 7
          and not any(blank(s["answer"]) for s in c["vqa_chain"])
          and "no abnormal" not in str(c["vqa_chain"][0]["answer"]).lower()]
    print(f"{len(ok)} abnormal cases with all 7 steps answered")
    random.seed(0); random.shuffle(ok)
    picked, seen = [], set()
    for c in ok:                                   # one case per source dataset, for variety
        if c.get("origin") not in seen:
            picked.append(c); seen.add(c.get("origin"))
        if len(picked) == N_CASES: break
    # find each image's real path inside the repo by file name, then download just that file
    repo_files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith("images")]
    by_name = {os.path.basename(f): f for f in repo_files}
    for c in picked:
        remote = by_name[os.path.basename(c["image_path"])]
        local = hf_hub_download(REPO, remote, repo_type="dataset")
        c["local_image"] = f"{S}/images/{os.path.basename(remote)}"
        os.system(f'cp "{local}" "{c["local_image"]}"')
    json.dump(picked, open(PICK, "w"), indent=1)
picked = json.load(open(PICK))

for c in picked:
    print(f"\n=== case {c['patient_id']}  (source: {c.get('origin')}) ===")
    for s in c["vqa_chain"]:
        print(f"  {s['step']}: {s['question']}  ->  {s['answer']}")

# ---------- 3. Ask each question once, no memory ----------
PROMPT = ("Look at this chest X-ray and answer the multiple-choice question.\n"
          "Question: {q}\nOptions:\n{opts}\n"
          "End with one line: 'Final answer: <copy the chosen option exactly>'.")
norm = lambda s: re.sub(r"^\s*[A-Z]?\d*\.\s*", "", str(s)).strip().lower()     # "A1. Increased opacity" -> "increased opacity"

def final_answer(text):
    m = re.findall(r"final answer\s*[:：]\s*(.+)", text, flags=re.I)
    return m[-1].strip().strip("*. ") if m else ""

done = set()
if os.path.exists(FILE):
    for line in open(FILE):
        r = json.loads(line); done.add((r["case"], r["step"]))

for c in picked:
    for s in c["vqa_chain"]:
        if (c["patient_id"], s["step"]) in done:
            continue
        opts = "\n".join(str(o) for o in s["options"])
        r = gen_img(PROMPT.format(q=s["question"], opts=opts), c["local_image"], SEED, CAP)
        pred = final_answer(r["answer"]) or final_answer(r["thinking"][-400:])
        right = bool(pred) and norm(s["answer"]) in norm(pred)
        rec = {"case": c["patient_id"], "step": s["step"], "question": s["question"], "gold": s["answer"],
               "pred": pred, "right": right, "seed": SEED, "cap": CAP, **r}
        with open(FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{c['patient_id']} {s['step']} | {r['total_tokens']:>5} tok | {r['seconds']:>5}s | "
              f"{'' if r['finished'] else 'CAP HIT | '}gold={s['answer']!r} pred={pred[:45]!r} -> {'right' if right else 'WRONG'}")

# ---------- 4. Summary ----------
rows = [json.loads(l) for l in open(FILE)]
print("\nPER X-RAY")
for c in picked:
    rs = [r for r in rows if r["case"] == c["patient_id"]]
    if not rs: continue
    toks = [r["total_tokens"] for r in rs]
    print(f"{c['patient_id']}: {len(rs)} q | median {st.median(toks):,.0f} tok | max {max(toks):,} | "
          f">=2,000 tok: {sum(t >= 2000 for t in toks)} | right {sum(r['right'] for r in rs)}/{len(rs)}")
print("\nPER STEP (all X-rays) - does thinking grow toward the diagnosis?")
for k in sorted({r["step"] for r in rows}):
    rs = [r for r in rows if r["step"] == k]
    print(f"{k}: median {st.median([r['total_tokens'] for r in rs]):,.0f} tok | right {sum(r['right'] for r in rs)}/{len(rs)}")
