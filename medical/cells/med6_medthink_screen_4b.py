# MED STEP 6 (4B): screen MedThinkVQA. Works on Colab (saves to Drive) or Kaggle (saves to /kaggle/working).
# Kaggle: Settings -> Accelerator "GPU T4 x2" (or one T4), Internet ON. Colab: T4 runtime.
# If loading fails with "unrecognized model type qwen3_vl":  !pip install -q -U transformers accelerate  then restart.
#
# Each case = a patient: clinical history + 4-5 images + a 5-option diagnosis question.
#   PART A (the hard question): all images + history + options -> diagnosis. No memory.  -> does it think >= 2,000 tokens?
#   PART B (warm-ups): ONE image at a time, "describe the key findings". Saved for the memory test later.
#                      Compared with the radiologist's caption for that image -> are the warm-ups mostly correct?
# We do NOT give the model IMAGING_FINDINGS (the expert integrated summary) or the discussion: they give away the answer.
# Safe to re-run: every finished run is saved immediately and skipped next time.
import os, re, json, time, statistics as st, torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForMultimodalLM as AutoVLM

# ---------- where to save ----------
if os.path.exists("/kaggle/working"):
    D = "/kaggle/working/rot_med/medthink"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    D = "/content/drive/MyDrive/rot_med/medthink"
os.makedirs(f"{D}/images", exist_ok=True)
FILE = f"{D}/screen_medthink_4b.jsonl"
N_CASES, SEED, CAP = 6, 0, 8192
print("saving to", D, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

# ---------- model (same settings as all the 4B runs) ----------
if "model4" not in globals():
    NAME4 = "Qwen/Qwen3-VL-4B-Thinking"
    processor4 = AutoProcessor.from_pretrained(NAME4)
    model4 = AutoVLM.from_pretrained(NAME4, dtype=torch.float16, device_map="auto").eval()
    print("4B loaded |", f"{torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU 0")
tk = lambda s: len(processor4.tokenizer(s, add_special_tokens=False)["input_ids"])

def gen(prompt, img_paths, seed, cap, hint=""):
    """Like gen_img, but accepts SEVERAL images (all placed before the text)."""
    torch.manual_seed(seed)
    content = [{"type": "image"} for _ in img_paths] + [{"type": "text", "text": prompt}]
    text = processor4.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
    if hint:
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += hint
    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    inputs = processor4(text=[text], images=imgs, return_tensors="pt").to(model4.device)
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

# ---------- pick cases: 4-5 images, one time point (not follow-up studies) ----------
PICK = f"{D}/picked_cases.json"
if not os.path.exists(PICK):
    ds = load_dataset("bio-nlp-umass/MedThinkVQA", split="test", streaming=True)   # only downloads what we read
    picked = []
    for row in ds:
        n = int(row["image_count"] or 0)
        if not (4 <= n <= 5) or str(row["is_longitudinal"]) == "True":
            continue
        cid = row["title"].replace("Case number ", "case")
        imgs = []
        for k in range(1, n + 1):
            key = f"image_{k:02d}"
            path = f"{D}/images/{cid}_{k}.png"
            row[key].convert("RGB").save(path)
            imgs.append({"path": path, "caption": row[f"{key}_caption"],
                         "modality": row[f"{key}_modality"], "sub": row[f"{key}_sub_modality"]})
        picked.append({"case": cid, "history": row["CLINICAL_HISTORY"], "options": row["options"],
                       "answer": row["correct_answer"], "answer_text": row["correct_answer_text"], "images": imgs})
        if len(picked) == N_CASES:
            break
    json.dump(picked, open(PICK, "w"), indent=1)
picked = json.load(open(PICK))
for c in picked:
    print(f"{c['case']}: {len(c['images'])} images ({', '.join(i['modality'] for i in c['images'])}) | answer {c['answer']}. {c['answer_text']}")

# ---------- prompts ----------
FINAL = ("These {n} images are from one patient's radiology case.\nClinical history: {h}\n\n"
         "Question: What is the most likely diagnosis?\nOptions:\n{opts}\n\n"
         "End with one line: 'Final answer: <letter>'.")
WARM = ("This is one image from a patient's radiology case ({mod}, {sub}).\n"
        "Describe the key abnormal radiological findings in this image in a few sentences.")

def letter(text):
    m = re.findall(r"final answer\s*[:：]?\s*\**\s*\(?([A-E])\b", text, flags=re.I)
    return m[-1].upper() if m else ""

STOP = set("the and with of in on at to a an is are was were this that there for from by as or be been seen image images "
           "note notice shows showed which also both left right arrow arrows".split())
words = lambda s: {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 3 and w not in STOP}
overlap = lambda cap, ans: len(words(cap) & words(ans)) / max(1, len(words(cap)))   # rough: share of caption words mentioned

done = set()
if os.path.exists(FILE):
    for l in open(FILE):
        r = json.loads(l); done.add((r["case"], r["part"], r.get("img", 0)))

def save(rec):
    with open(FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")

# PART A first for every case: this is the go / no-go number
for c in picked:
    if (c["case"], "final", 0) in done: continue
    opts = "\n".join(f"{k}. {v}" for k, v in c["options"].items())
    r = gen(FINAL.format(n=len(c["images"]), h=c["history"], opts=opts), [i["path"] for i in c["images"]], SEED, CAP)
    pred = letter(r["answer"]) or letter(r["thinking"][-400:])
    save({"case": c["case"], "part": "final", "img": 0, "gold": c["answer"], "pred": pred, "right": pred == c["answer"], **r})
    print(f"FINAL {c['case']} | {r['total_tokens']:>5} tok | {r['seconds']:>5}s | {'' if r['finished'] else 'CAP HIT | '}"
          f"gold={c['answer']} pred={pred or '?'} -> {'right' if pred == c['answer'] else 'WRONG'}")

# PART B: one warm-up per image
for c in picked:
    for k, im in enumerate(c["images"], 1):
        if (c["case"], "warm", k) in done: continue
        r = gen(WARM.format(mod=im["modality"], sub=im["sub"]), [im["path"]], SEED, 4096)
        ov = overlap(im["caption"], r["answer"] or r["thinking"][-800:])
        save({"case": c["case"], "part": "warm", "img": k, "caption": im["caption"], "overlap": round(ov, 2), **r})
        print(f"WARM  {c['case']} img{k} | {r['total_tokens']:>5} tok | {r['seconds']:>5}s | caption-word overlap {ov:.0%}")

# ---------- summary ----------
rows = [json.loads(l) for l in open(FILE)]
fin = [r for r in rows if r["part"] == "final"]; wrm = [r for r in rows if r["part"] == "warm"]
print(f"\nFINAL (diagnosis): right {sum(r['right'] for r in fin)}/{len(fin)} | median {st.median([r['total_tokens'] for r in fin]):,.0f} tok"
      f" | >= 2,000 tok: {sum(r['total_tokens'] >= 2000 for r in fin)}/{len(fin)} | cap hits {sum(not r['finished'] for r in fin)}")
if wrm:
    print(f"WARM-UPS: {len(wrm)} | median {st.median([r['total_tokens'] for r in wrm]):,.0f} tok | "
          f"median caption-word overlap {st.median([r['overlap'] for r in wrm]):.0%}")
print("\nFor the hand check, print one case's warm-ups next to the radiologist captions:")
print("   for r in rows:\n       if r['part']=='warm' and r['case']==picked[0]['case']: print(r['img'], 'CAPTION:', r['caption'], '\\n   MODEL:', r['answer'][:500], '\\n')")
