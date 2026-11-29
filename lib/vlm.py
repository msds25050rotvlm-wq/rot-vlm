"""Model loading and one-run generation for a thinking VLM (Qwen3-VL-*-Thinking).

gen_img(prompt, img_path, seed, cap, hint) is the single generation function every experiment in bin/ uses.
  - prompt : the user text (memory placed in the prompt is already part of it)
  - hint   : text prefilled INSIDE <think>; the model continues its own thinking from there ("" = no prefill)
  - returns: thinking, answer, total_tokens (generated only, never the prefilled hint), think_tokens,
             finished (stopped before the cap), seconds
"""
import time
import torch
from PIL import Image

MODEL = None
PROCESSOR = None


def load_model(name="Qwen/Qwen3-VL-8B-Thinking"):
    """Load the model in bfloat16 on the available GPU and register it for gen_img / tk."""
    global MODEL, PROCESSOR
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:                                   # newer transformers name
        from transformers import AutoModelForMultimodalLM as AutoVLM
    PROCESSOR = AutoProcessor.from_pretrained(name)
    MODEL = AutoVLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded {name} on {MODEL.device}")
    return MODEL, PROCESSOR


def tk(text):
    """Number of tokens in `text` under the model's tokenizer (used for memory size and added input)."""
    return len(PROCESSOR.tokenizer(text, add_special_tokens=False)["input_ids"])


def gen_img(prompt, img_path, seed, cap, hint=""):
    """One sampled run on one image. Seeded, so a (prompt, image, seed, hint) tuple is reproducible on the same setup."""
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = PROCESSOR.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if hint:
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += hint                                      # the hint is input, not output: it is not counted below
    img = Image.open(img_path).convert("RGB")
    inputs = PROCESSOR(text=[text], images=[img], return_tensors="pt").to(MODEL.device)
    t0 = time.time()
    with torch.no_grad():
        out = MODEL.generate(**inputs, max_new_tokens=cap, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = PROCESSOR.decode(gen, skip_special_tokens=False)
    for t in ["<|im_end|>", "<|endoftext|>", "<think>"]:
        dec = dec.replace(t, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    return {"thinking": thinking.strip(), "answer": answer.strip(),
            "total_tokens": int(gen.shape[0]), "think_tokens": tk(thinking),
            "finished": bool(gen.shape[0] < cap), "seconds": round(time.time() - t0, 1)}
