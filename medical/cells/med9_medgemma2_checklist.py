# MED STEP 9: the SAME 10 checklist questions, but with MedGemma 2 E4B (medical model, thinking mode ON).
# Prints MedGemma's answer next to the 4B's answer and the radiologist's notes, so you can compare row by row.
#
# BEFORE RUNNING (Kaggle, "GPU T4 x2", Internet ON):
#  1. MedGemma is gated: open https://huggingface.co/google/medgemma-2-E4B-it while logged in to Hugging Face
#     and accept the terms (Health AI Developer Foundations). Then make a token: huggingface.co -> Settings -> Access Tokens (read).
#  2. Kaggle: Add-ons -> Secrets -> add a secret named HF_TOKEN with that token, and tick it for this notebook.
#  3. MedGemma 2 is built on Gemma 4, which needs a new transformers. Run this ONCE in its own cell, then
#     restart the session (Run -> Restart):      !pip install -q -U transformers accelerate
#  4. Then run this cell. It does NOT need the Qwen model; it reads the picked cases and the 4B answers from /kaggle/working.
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"     # must be set before torch touches the GPU
import re, json, time, torch
from PIL import Image
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForMultimodalLM as AutoVLM

D = "/kaggle/working/rot_med/medthink" if os.path.exists("/kaggle/working") else "/content/drive/MyDrive/rot_med/medthink"
picked = json.load(open(f"{D}/picked_cases.json"))
FILE3 = f"{D}/checklist_4b.jsonl"                       # the 4B answers, for side-by-side comparison
FILE_MG = f"{D}/checklist_medgemma2.jsonl"
CASES = ["case10728", "case10225"]
SEED, CAP = 0, 4096

# ---------- login (Kaggle secret, or Colab userdata) ----------
from huggingface_hub import login
try:
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    try:
        from google.colab import userdata
        login(userdata.get("HF_TOKEN"))
    except Exception as e:
        print("No HF_TOKEN found - the download will fail if the model is gated:", repr(e)[:120])

# ---------- model ----------
# T4s have no fast bfloat16. float16 is fast, but Gemma models are sometimes unstable in float16.
# The sanity check below catches that: if it prints garbage / empty text / a NaN error, set DTYPE = torch.bfloat16 and rerun (slower).
DTYPE = torch.float16
if "mg" not in globals():
    NAME = "google/medgemma-2-E4B-it"
    mgp = AutoProcessor.from_pretrained(NAME)
    # spread the model evenly over the two T4s so each keeps ~2 GB free for the thinking (it is ~23 GB in total)
    mg = AutoVLM.from_pretrained(NAME, dtype=DTYPE, device_map="auto",
                                 max_memory={0: "12GiB", 1: "12GiB", "cpu": "30GiB"}).eval()
    print("MedGemma 2 E4B loaded |", [f"GPU{i}: {torch.cuda.memory_allocated(i)/1e9:.1f} GB" for i in range(torch.cuda.device_count())])
mtk = lambda s: len(mgp.tokenizer(s, add_special_tokens=False)["input_ids"])

def gen_mg(prompt, img_paths, seed, cap, hint=""):
    """Thinking ON. Gemma 4 format: the answer is '<|channel>thought ... <channel|> final answer'.
    hint (for the later memory test) is placed at the START of the thought block, like inside <think> for Qwen."""
    torch.manual_seed(seed)
    content = [{"type": "image"} for _ in img_paths] + [{"type": "text", "text": prompt}]
    text = mgp.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    if hint:
        text += "<|channel>thought\n" + hint
    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    inputs = mgp(text=text, images=imgs if imgs else None, return_tensors="pt").to(mg.device)
    t0 = time.time()
    with torch.no_grad():
        out = mg.generate(**inputs, max_new_tokens=cap, do_sample=True)
    g = out[0][inputs["input_ids"].shape[-1]:]
    dec = mgp.decode(g, skip_special_tokens=False)
    body = dec.split("<|channel>thought", 1)[-1]
    thinking, answer = body.split("<channel|>", 1) if "<channel|>" in body else (body, "")
    for t in ["<turn|>", "<eos>", "<|turn>"]:
        answer = answer.replace(t, "")
    return {"total_tokens": int(g.shape[0]), "think_tokens": mtk(thinking), "finished": bool(g.shape[0] < cap),
            "seconds": round(time.time() - t0, 1), "thinking": thinking.strip(), "answer": answer.strip(), "raw_head": dec[:200]}

# ---------- sanity check: one short question on one image ----------
s = gen_mg("What imaging modality is this, and which body region does it show? One sentence.", [picked[0]["images"][0]["path"]], 0, 512)
print("SANITY | raw start:", repr(s["raw_head"][:120]), "\n       | answer:", s["answer"][:200], f"| {s['total_tokens']} tok")

# ---------- the same checklist and prompt as the 4B run ----------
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

qwen = {(r["case"], r["q"]): r for r in map(json.loads, open(FILE3))} if os.path.exists(FILE3) else {}
done = {}
if os.path.exists(FILE_MG):
    for l in open(FILE_MG):
        r = json.loads(l); done[(r["case"], r["q"])] = r

for c in picked:
    if c["case"] not in CASES:
        continue
    print(f"\n################ {c['case']}  (answer: {c['answer_text']})")
    for k, im in enumerate(c["images"], 1):
        print(f"  RADIOLOGIST img{k}: {im['caption']}")
    for qk, q in CHECKLIST.items():
        r = done.get((c["case"], qk))
        if r is None:
            r = gen_mg(PROMPT.format(n=len(c["images"]), h=c["history"], q=q), [i["path"] for i in c["images"]], SEED, CAP)
            r = {"case": c["case"], "q": qk, "question": q, **r}
            with open(FILE_MG, "a") as f:
                f.write(json.dumps(r) + "\n")
        o = qwen.get((c["case"], qk), {})
        print(f"\n[{qk}]  Qwen-4B {o.get('total_tokens', '?')} tok | MedGemma {r['total_tokens']} tok ({r['seconds']}s)")
        print("  QWEN-4B :", (o.get("answer") or "")[:300])
        print("  MEDGEMMA:", (r["answer"] or r["thinking"][-400:])[:400])
