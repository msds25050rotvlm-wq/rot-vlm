# MED STEP 1 (4B, T4): load the model + download VQA-RAD + pick a few images that have MANY questions each.
# Runtime > Change runtime type > T4 GPU first. Saves everything to MyDrive/rot_med so a disconnect loses nothing.
# If the model fails to load with "unrecognized model type qwen3_vl", run this once and restart the session:
#   !pip install -q -U transformers accelerate
from google.colab import drive
drive.mount("/content/drive")
import os, json, time, hashlib, random, torch
from collections import defaultdict
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForMultimodalLM as AutoVLM

D = "/content/drive/MyDrive/rot_med"; os.makedirs(f"{D}/images", exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0), f"| {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ---------- 1. The model (same as the magnet 4B runs: float16 because T4s have no fast bfloat16) ----------
if "model4" not in globals():
    NAME4 = "Qwen/Qwen3-VL-4B-Thinking"
    processor4 = AutoProcessor.from_pretrained(NAME4)
    model4 = AutoVLM.from_pretrained(NAME4, dtype=torch.float16, device_map="auto").eval()
    print("4B loaded |", f"{torch.cuda.memory_allocated() / 1e9:.1f} GB used on the GPU")
tk = lambda s: len(processor4.tokenizer(s, add_special_tokens=False)["input_ids"])

def gen_img(prompt, img_path, seed, cap, hint=""):
    """Same as before: one image + text, optional memory placed inside <think>, counts generated tokens."""
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor4.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if hint:
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += hint
    inputs = processor4(text=[text], images=[Image.open(img_path).convert("RGB")], return_tensors="pt").to(model4.device)
    t0 = time.time()
    with torch.no_grad():
        out = model4.generate(**inputs, max_new_tokens=cap, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = processor4.decode(gen, skip_special_tokens=False)
    for t in ["<|im_end|>", "<|endoftext|>", "<think>"]:
        dec = dec.replace(t, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    return {"total_tokens": int(gen.shape[0]), "think_tokens": tk(thinking), "finished": bool(gen.shape[0] < cap),
            "seconds": round(time.time() - t0, 1), "thinking": thinking.strip(), "answer": answer.strip()}

# ---------- 2. VQA-RAD: 315 radiology images, ~2,244 clinician-written questions (CC0 licence) ----------
# The dataset stores the picture inside every row, so the same image appears many times.
# We group rows by a fingerprint (hash) of the pixels to find "one image -> many questions".
PICK = f"{D}/picked_images.json"
if not os.path.exists(PICK):
    ds = load_dataset("flaviagiammarino/vqa-rad")
    groups, pics = defaultdict(list), {}
    for split in ["train", "test"]:
        for r in ds[split]:
            img = r["image"].convert("RGB")
            h = hashlib.md5(img.tobytes()).hexdigest()[:10]
            pics.setdefault(h, img)
            qa = {"question": r["question"].strip(), "answer": str(r["answer"]).strip()}
            if qa not in groups[h]:                       # drop the few exact duplicates
                groups[h].append(qa)
    counts = sorted(len(v) for v in groups.values())
    print(f"{len(groups)} distinct images | questions per image: min {counts[0]}, median {counts[len(counts)//2]}, max {counts[-1]}")

    # keep images with at least 6 questions AND at least 2 open (non yes/no) questions -> more room for shared reasoning
    is_yn = lambda a: a.lower() in ("yes", "no")
    good = [h for h, v in groups.items() if len(v) >= 6 and sum(not is_yn(q["answer"]) for q in v) >= 2]
    random.seed(0); random.shuffle(good)
    N_IMAGES = 4                                          # small on purpose: the T4 is slow
    picked = {}
    for h in good[:N_IMAGES]:
        path = f"{D}/images/vqarad_{h}.png"
        pics[h].save(path)
        picked[h] = {"path": path, "qas": groups[h]}
    json.dump(picked, open(PICK, "w"), indent=1)
    print(f"{len(good)} images qualify; saved {len(picked)}")

picked = json.load(open(PICK))
for h, v in picked.items():
    print(f"\n=== image {h}  ({len(v['qas'])} questions) ===")
    for i, qa in enumerate(v["qas"]):
        print(f"  Q{i}: {qa['question']}   ->  {qa['answer']}")
print("\nready")
