# MED STEP 12 (Qwen3-VL-4B-Thinking): warm-up questions W1-W6 on the pancreas patient (case10728), 3 seeds each.
# Kaggle: new notebook, Accelerator "GPU T4 x2" (or one T4), Internet ON. Works on Colab too (saves to Drive).
# If the model fails to load with "unrecognized model type qwen3_vl":  !pip install -q -U transformers accelerate  then restart.
#
# What it does:
#   1. Downloads ONLY this patient from MedThinkVQA (5 CT scans + history) - no zip needed.
#   2. Prints the expert summary (IMAGING_FINDINGS) FOR YOU, to fill the W1 answer key. The model never sees it.
#   3. Asks W1-W6, 3 seeds each (18 runs). Each warm-up sees all 5 scans (labelled Image 1..5) + the history,
#      and is told not to give a diagnosis, so no warm-up names the answer.
#   4. Prints every answer next to the answer key, so we can grade them together. Thinking is saved for the memory.
# Safe to re-run: finished runs are saved immediately and skipped.
import os, json, time, statistics as st, torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForMultimodalLM as AutoVLM

# ---------- where to save ----------
if os.path.exists("/kaggle/working"):
    D = "/kaggle/working/rot_med/pancreas"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    D = "/content/drive/MyDrive/rot_med/pancreas"
os.makedirs(D, exist_ok=True)
CASE_FILE, OUT = f"{D}/case10728.json", f"{D}/warmups_qwen4b.jsonl"
SEEDS, CAP = [0, 1, 2], 6144

# ---------- 1. the patient ----------
if not os.path.exists(CASE_FILE):
    for row in load_dataset("bio-nlp-umass/MedThinkVQA", split="test", streaming=True):
        if row["title"] == "Case number 10728":
            n = int(row["image_count"])
            imgs = []
            for k in range(1, n + 1):
                key = f"image_{k:02d}"
                path = f"{D}/case10728_{k}.png"
                row[key].convert("RGB").save(path)
                imgs.append({"path": path, "caption": row[f"{key}_caption"], "sub": row[f"{key}_sub_modality"]})
            case = {"history": row["CLINICAL_HISTORY"], "options": row["options"], "answer": row["correct_answer"],
                    "answer_text": row["correct_answer_text"], "imaging_findings": row["IMAGING_FINDINGS"],
                    "discussion": row["discussion"], "images": imgs}
            json.dump(case, open(CASE_FILE, "w"), indent=1)
            break
case = json.load(open(CASE_FILE))
paths = [i["path"] for i in case["images"]]

print("=== FOR YOU ONLY (never shown to the model) ===")
print("EXPERT SUMMARY (IMAGING_FINDINGS):\n", case["imaging_findings"], "\n")
for k, im in enumerate(case["images"], 1):
    print(f"Image {k}: {im['sub']}  |  radiologist: {im['caption']}")

# which images were taken after dye, read from the dataset's own labels
dye = [k for k, im in enumerate(case["images"], 1) if "contrast" in im["sub"].lower() and "non" not in im["sub"].lower()]
nodye = [k for k in range(1, len(paths) + 1) if k not in dye]
print("\nafter dye:", dye, "| without dye:", nodye, " <- check this matches the labels above")
def fmt(ks):                      # [2, 4, 5] -> "2, 4 and 5"
    ks = [str(k) for k in ks]
    return ks[0] if len(ks) == 1 else ", ".join(ks[:-1]) + " and " + ks[-1]

# ---------- 2. the warm-ups ----------
WARM = {
    "W1": "Is the large lump inside the liver, or separate from it? Which organ is it closest to?",
    "W2": "Is the lump solid, fluid-filled, or mixed?",
    "W3": f"On the scans taken without contrast dye (images {fmt(nodye)}), is the inside of the lump the same brightness throughout, "
          f"or is part of it brighter? What could that mean?",
    "W4": f"Images {fmt(dye)} were taken after contrast dye. What lights up: the whole lump, only its wall, or nothing?",
    "W5": "Image 4 is an early scan after contrast dye. Does the dye leak into the lump?",
    "W6": "Which facts in the clinical history argue against an infection?",
}
KEY = {"W1": "(fill in from the expert summary above)", "W2": "fluid collection (inhomogeneous)",
       "W3": "slightly brighter centre = recent bleeding", "W4": "only the wall enhances",
       "W5": "no leak (no active bleeding)", "W6": "no fever"}
PROMPT = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
          "Question: {q}\nAnswer only this question in 2-3 sentences, based on the images. Do not give a diagnosis.")

# ---------- model ----------
if "model4" not in globals():
    NAME4 = "Qwen/Qwen3-VL-4B-Thinking"
    processor4 = AutoProcessor.from_pretrained(NAME4)
    model4 = AutoVLM.from_pretrained(NAME4, dtype=torch.float16, device_map="auto").eval()
    print("4B loaded")
tk = lambda s: len(processor4.tokenizer(s, add_special_tokens=False)["input_ids"])

def gen_labeled(prompt, img_paths, seed, cap, hint=""):
    """Each image is preceded by 'Image k:' so questions can refer to image numbers."""
    torch.manual_seed(seed)
    content = []
    for k in range(len(img_paths)):
        content += [{"type": "text", "text": f"Image {k + 1}:"}, {"type": "image"}]
    content.append({"type": "text", "text": prompt})
    text = processor4.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
    if hint:
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += hint
    inputs = processor4(text=[text], images=[Image.open(p).convert("RGB") for p in img_paths], return_tensors="pt").to(model4.device)
    t0 = time.time()
    with torch.no_grad():
        out = model4.generate(**inputs, max_new_tokens=cap, do_sample=True)
    g = out[0][inputs["input_ids"].shape[-1]:]
    dec = processor4.decode(g, skip_special_tokens=False)
    for t in ["<|im_end|>", "<|endoftext|>", "<think>"]:
        dec = dec.replace(t, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    return {"total_tokens": int(g.shape[0]), "think_tokens": tk(thinking), "finished": bool(g.shape[0] < cap),
            "seconds": round(time.time() - t0, 1), "thinking": thinking.strip(), "answer": answer.strip()}

done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done.add((r["w"], r["seed"]))

for w, q in WARM.items():
    for seed in SEEDS:
        if (w, seed) in done:
            continue
        r = gen_labeled(PROMPT.format(n=len(paths), h=case["history"], q=q), paths, seed, CAP)
        with open(OUT, "a") as f:
            f.write(json.dumps({"w": w, "seed": seed, "question": q, **r}) + "\n")
        print(f"{w} seed {seed} | {r['total_tokens']:>5} tok | {r['seconds']}s{'' if r['finished'] else ' | CAP HIT'}")

# ---------- 3. answers next to the key, for grading ----------
rows = [json.loads(l) for l in open(OUT)]
for w, q in WARM.items():
    print(f"\n#################### {w}: {q}\nKEY: {KEY[w]}")
    for r in sorted((r for r in rows if r["w"] == w), key=lambda r: r["seed"]):
        print(f"  seed {r['seed']} ({r['total_tokens']} tok): {(r['answer'] or r['thinking'][-400:])[:450]}")
print("\nwarm-up tokens: median", st.median([r["total_tokens"] for r in rows]), "| total", sum(r["total_tokens"] for r in rows))
