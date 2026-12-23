# MED STEP 8 (4B): CHECKLIST warm-ups on the two long, wrong cases.
# Why: in its diagnosis thinking, the model looped between two options because it was missing ONE image fact:
#   case10728 (pancreas, 4,503 tok): neoplasia vs haematoma  -> needs: fluid collection? attached to which organ?
#   case10225 (kidney,   4,338 tok): pyelonephritis vs infarction -> needs: how many lesions? one kidney or both?
# These 5 questions are a generic radiology reading checklist: the SAME for every case, they never show the
# diagnosis options, and they ask the model NOT to diagnose -> no answer leakage.
# Each question sees ALL the case's images + the clinical history (like a radiologist reading the whole study).
# Run in the same Kaggle session as med6 (uses gen, picked, D). 5 questions x 2 cases = 10 runs (~20-40 min).
import os, json

CASES = ["case10728", "case10225"]
FILE3 = f"{D}/checklist_4b.jsonl"
SEED, CAP = 0, 4096

CHECKLIST = {
    "location":  "Where is the main abnormality: which organ or region, and which structure is it arising from or attached to?",
    "nature":    "Is the main abnormality solid, fluid-filled (cystic), or mixed? Describe what its contents look like.",
    "number":    "Is there a single lesion or are there multiple lesions? Is it on one side or on both sides?",
    "contrast":  "If any images are contrast-enhanced: does the lesion enhance, and how (only its wall/rim, the whole lesion, or not at all)?",
    "organ":     "Apart from the lesion itself, does the affected organ look normal (size, shape, contents)?",
}
PROMPT = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
          "Question: {q}\n"
          "Answer only this question in 2-3 sentences, based on the images. Do not give a diagnosis.")

done = set()
if os.path.exists(FILE3):
    for l in open(FILE3):
        r = json.loads(l); done.add((r["case"], r["q"]))

for c in picked:
    if c["case"] not in CASES:
        continue
    print(f"\n################ {c['case']}  (answer: {c['answer_text']})")
    print("RADIOLOGIST'S NOTES (reference, never shown to the model):")
    for k, im in enumerate(c["images"], 1):
        print(f"  img{k}: {im['caption']}")
    for qk, q in CHECKLIST.items():
        if (c["case"], qk) in done:
            r = next(json.loads(l) for l in open(FILE3) if json.loads(l)["case"] == c["case"] and json.loads(l)["q"] == qk)
        else:
            r = gen(PROMPT.format(n=len(c["images"]), h=c["history"], q=q), [i["path"] for i in c["images"]], SEED, CAP)
            r = {"case": c["case"], "q": qk, "question": q, **r}
            with open(FILE3, "a") as f:
                f.write(json.dumps(r) + "\n")
        print(f"\n[{qk}] {r['total_tokens']} tok | {r['seconds']}s\n  Q: {q}\n  MODEL: {(r['answer'] or r['thinking'][-500:])[:500]}")
