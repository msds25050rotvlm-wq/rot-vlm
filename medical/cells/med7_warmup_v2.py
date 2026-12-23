# MED STEP 7 (4B): better warm-up question. Same model, same images; only the warm-up wording changes:
#   OLD: "Describe the key ABNORMAL radiological findings in this image."    (no history -> it invents abnormalities)
#   NEW: clinical history + "Describe what this image shows ..."            (like a radiologist reading with the history)
# Run in the same Kaggle session as med6 (uses gen, picked, D). Results go to a NEW file, old ones are untouched.
# Prints the model's new description next to the radiologist's caption, so we can grade it straight away.
import os, json

CASES = ["case10367"]            # start with the pregnancy case (all 4 old warm-ups were wrong). Later: [c["case"] for c in picked]
FILE2 = f"{D}/warmups_v2_4b.jsonl"
SEED = 0

WARM2 = ("This is image {k} of {n} from one patient's radiology case ({mod}, {sub}).\n"
         "Clinical history: {h}\n\n"
         "Describe what this image shows: the body region and structures visible, and any findings that are "
         "relevant to this patient (say clearly if something looks normal). Answer in a few sentences.")

done = set()
if os.path.exists(FILE2):
    for l in open(FILE2):
        r = json.loads(l); done.add((r["case"], r["img"]))

old = {(r["case"], r["img"]): r for r in map(json.loads, open(FILE)) if r["part"] == "warm"}

for c in picked:
    if c["case"] not in CASES:
        continue
    n = len(c["images"])
    for k, im in enumerate(c["images"], 1):
        if (c["case"], k) not in done:
            r = gen(WARM2.format(k=k, n=n, mod=im["modality"], sub=im["sub"], h=c["history"]), [im["path"]], SEED, 4096)
            rec = {"case": c["case"], "img": k, "caption": im["caption"], **r}
            with open(FILE2, "a") as f:
                f.write(json.dumps(rec) + "\n")
        else:
            rec = next(json.loads(l) for l in open(FILE2) if json.loads(l)["case"] == c["case"] and json.loads(l)["img"] == k)
        o = old.get((c["case"], k), {})
        print(f"\n=== {c['case']} image {k}  | old {o.get('total_tokens', '?')} tok -> new {rec['total_tokens']} tok")
        print("RADIOLOGIST:", im["caption"])
        print("OLD MODEL  :", (o.get("answer") or "")[:350])
        print("NEW MODEL  :", (rec["answer"] or rec["thinking"][-600:])[:600])
