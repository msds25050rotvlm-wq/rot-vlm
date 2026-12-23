# MED STEP 14 (Qwen3-VL-4B-Thinking): the KIDNEY patient (case10225, correct answer A. Renal lymphoma).
# Same Kaggle session is fine (reuses the loaded model); a fresh session works too.
# One cell, three parts, so the GPU keeps working while we grade:
#   1. downloads the patient and prints the expert summary FOR YOU (answer key; never shown to the model)
#   2. warm-ups K1-K5, 3 seeds each (15 short runs)
#   3. the diagnosis question with NO memory, 3 seeds, scans labelled "Image 1..4" (the baseline for the memory test)
# Safe to re-run: every finished run is saved and skipped.
#
# Why these warm-ups (from Qwen's own kidney trace on 15 Dec, 4,338 tokens, answered C):
#   it looped between pyelonephritis and infarction, talked about "a lesion in the right kidney",
#   and dismissed lymphoma without ever counting the lesions or checking both kidneys.
#   The deciding visible facts: MULTIPLE lesions, in BOTH kidneys, darker than normal kidney, solid.
import os, re, json, time, statistics as st, torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForMultimodalLM as AutoVLM

if os.path.exists("/kaggle/working"):
    D = "/kaggle/working/rot_med/kidney"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    D = "/content/drive/MyDrive/rot_med/kidney"
os.makedirs(D, exist_ok=True)
CASE_ID, TITLE = "case10225", "Case number 10225"
CASE_FILE, WOUT, BOUT = f"{D}/{CASE_ID}.json", f"{D}/warmups_qwen4b.jsonl", f"{D}/baseline_qwen4b.jsonl"
SEEDS = [0, 1, 2]

# ---------- 1. the patient ----------
if not os.path.exists(CASE_FILE):
    for row in load_dataset("bio-nlp-umass/MedThinkVQA", split="test", streaming=True):
        if row["title"] == TITLE:
            imgs = []
            for k in range(1, int(row["image_count"]) + 1):
                key = f"image_{k:02d}"
                path = f"{D}/{CASE_ID}_{k}.png"
                row[key].convert("RGB").save(path)
                imgs.append({"path": path, "caption": row[f"{key}_caption"], "mod": row[f"{key}_modality"], "sub": row[f"{key}_sub_modality"]})
            json.dump({"history": row["CLINICAL_HISTORY"], "options": row["options"], "answer": row["correct_answer"],
                       "answer_text": row["correct_answer_text"], "imaging_findings": row["IMAGING_FINDINGS"],
                       "discussion": row["discussion"], "images": imgs}, open(CASE_FILE, "w"), indent=1)
            break
case = json.load(open(CASE_FILE))
paths = [i["path"] for i in case["images"]]
print("=== FOR YOU ONLY (never shown to the model) ===")
print("HISTORY:", case["history"])
print("OPTIONS:", case["options"], "| correct:", case["answer"], case["answer_text"])
print("\nEXPERT SUMMARY (IMAGING_FINDINGS):\n", case["imaging_findings"], "\n")
for k, im in enumerate(case["images"], 1):
    print(f"Image {k}: {im['mod']} / {im['sub']}  |  radiologist: {im['caption']}")

# ---------- model + labelled generation (defined only if the session doesn't have them) ----------
if "model4" not in globals():
    NAME4 = "Qwen/Qwen3-VL-4B-Thinking"
    processor4 = AutoProcessor.from_pretrained(NAME4)
    model4 = AutoVLM.from_pretrained(NAME4, dtype=torch.float16, device_map="auto").eval()
    print("4B loaded")
tk = lambda s: len(processor4.tokenizer(s, add_special_tokens=False)["input_ids"])

if "gen_labeled" not in globals():
    def gen_labeled(prompt, img_paths, seed, cap, hint=""):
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

def letter(text):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*[<\(]?\s*([A-E])\b", text, flags=re.I)
    return m[-1].upper() if m else ""

def load(f):
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []

# ---------- 2. warm-ups (none of them names a diagnosis) ----------
WARM = {
    "K1": "How many separate lesions can you see in the kidneys: one, or several?",
    "K2": "Are the lesions in one kidney only, or in both kidneys?",
    "K3": "On the CT scans after contrast dye, are the lesions darker than, the same as, or brighter than the normal kidney tissue around them?",
    "K4": "Do the lesions look solid, or fluid-filled like cysts?",
    "K5": "Do any of the lesions look wedge-shaped, with the point of the wedge towards the centre of the kidney?",
}
WPROMPT = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
           "Question: {q}\nAnswer only this question in 2-3 sentences, based on the images. Do not give a diagnosis.")
done = {(r["w"], r["seed"]) for r in load(WOUT)}
for w, q in WARM.items():
    for seed in SEEDS:
        if (w, seed) in done:
            continue
        r = gen_labeled(WPROMPT.format(n=len(paths), h=case["history"], q=q), paths, seed, 6144)
        with open(WOUT, "a") as f:
            f.write(json.dumps({"w": w, "seed": seed, "question": q, **r}) + "\n")
        print(f"{w} seed {seed} | {r['total_tokens']:>5} tok | {r['seconds']}s")

rows = load(WOUT)
for w, q in WARM.items():
    print(f"\n#################### {w}: {q}")
    for r in sorted((r for r in rows if r["w"] == w), key=lambda r: r["seed"]):
        print(f"  seed {r['seed']} ({r['total_tokens']} tok): {(r['answer'] or r['thinking'][-400:])[:400]}")

# ---------- 3. baseline: the diagnosis question, no memory ----------
opts = "\n".join(f"{k}. {v}" for k, v in case["options"].items())
FINAL = (f"These {len(paths)} images are from one patient's radiology case.\nClinical history: {case['history']}\n\n"
         f"Question: What is the most likely diagnosis?\nOptions:\n{opts}\n\nEnd with one line: 'Final answer: <letter>'.")
done = {r["seed"] for r in load(BOUT)}
print("\n=== BASELINE (no memory) ===")
for seed in SEEDS:
    if seed in done:
        continue
    r = gen_labeled(FINAL, paths, seed, 8192)
    pred = letter(r["answer"]) or letter(r["thinking"][-400:])
    with open(BOUT, "a") as f:
        f.write(json.dumps({"cond": "none", "seed": seed, "mem_tokens": 0, "pred": pred, "right": pred == case["answer"], **r}) + "\n")
    print(f"none seed {seed} | {r['total_tokens']:>5} tok | pred={pred or '?'} {'right' if pred == case['answer'] else 'WRONG'}{'' if r['finished'] else ' | CAP HIT'} ({r['seconds']}s)")
b = load(BOUT)
print(f"\nBASELINE: right {sum(r['right'] for r in b)}/{len(b)} | answers {[r['pred'] or '?' for r in b]} | "
      f"median {st.median([r['total_tokens'] for r in b]):,.0f} tok | per seed {[r['total_tokens'] for r in b]}")
