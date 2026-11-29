# CELL 8B: the four-wire MMMU question on Qwen3-VL-8B-Thinking, plain (no hint), 2 seeds.
# Self-contained: it rebuilds the wire image and prompt itself (earlier cells overwrote the old variables).
# It loads the 8B model under NEW names (model8, processor8) and keeps your 4B model loaded.
# If you get an out-of-memory error, run:  del model; import gc; gc.collect(); torch.cuda.empty_cache()  and rerun.
import os, re, ast, json, time, shutil, gc, torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

OUT = "rot_onebyone"; os.makedirs(OUT + "/images", exist_ok=True)
D = "/content/drive/MyDrive/rot_onebyone"
SEEDS = [0, 1]
MAX_NEW_TOKENS = 8192            # same cap as the 4B runs, so the comparison is fair

# --- 1. rebuild the four-wire question exactly as before ---
wire_path = f"{OUT}/images/wire.png"
wire_prompt = wire_gold = None
for row in load_dataset("MMMU/MMMU", "Physics", split="validation"):
    if (row["question_type"] != "multiple-choice" or row["image_1"] is None
            or row["image_2"] is not None or row["topic_difficulty"] not in {"Hard", "Medium"}):
        continue
    row["image_1"].convert("RGB").save(wire_path)
    q = row["question"].replace("<image 1>", "the image").removeprefix("the image").removesuffix("the image").strip()
    opts = ast.literal_eval(row["options"])
    wire_prompt = q + "\n" + "\n".join(f"{'ABCDEFGHIJ'[j]}. {x}" for j, x in enumerate(opts))
    wire_prompt += "\nThink step by step, then give the letter of the correct answer."
    wire_gold = row["answer"]
    break
assert wire_prompt.startswith("For the four identical current-carrying wires"), "wrong question: tell Claude what it printed"
assert wire_gold == "A", f"gold is {wire_gold}, expected A"
print("question OK, gold =", wire_gold)

# --- 2. load the 8B model next to the 4B one ---
NAME8 = "Qwen/Qwen3-VL-8B-Thinking"
processor8 = AutoProcessor.from_pretrained(NAME8)
model8 = AutoModelForMultimodalLM.from_pretrained(NAME8, dtype=torch.bfloat16, device_map="auto")   # torch_dtype= on older versions
model8.eval()
print("8B loaded on", model8.device)
print("generation settings:", {k: getattr(model8.generation_config, k, None) for k in ["do_sample", "temperature", "top_p", "top_k", "repetition_penalty"]})

# --- 3. run it ---
def run8(seed):
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image", "path": wire_path}, {"type": "text", "text": wire_prompt}]}]
    inputs = processor8.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt").to(model8.device)
    t0 = time.time()
    with torch.no_grad():
        out = model8.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = processor8.decode(gen, skip_special_tokens=False)
    for tok in ["<|im_end|>", "<|endoftext|>"]:
        dec = dec.replace(tok, "")
    dec = dec.replace("<think>", "").strip()
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    m = re.findall(r"\b([A-J])\b", answer)
    return {"seed": seed, "tokens": int(gen.shape[0]), "finished": bool(gen.shape[0] < MAX_NEW_TOKENS),
            "seconds": round(time.time() - t0, 1), "thinking": thinking.strip(), "answer": answer.strip(),
            "waits": len(re.findall(r"\bWait\b", dec)), "correct": bool(m) and m[-1] == wire_gold}

runs8 = []
for s in SEEDS:
    res = run8(s)
    runs8.append(res)
    print(f"8B seed {s}: {res['tokens']} tokens | {res['waits']} waits | finished={res['finished']} | correct={res['correct']} | {res['seconds']}s")
    torch.cuda.empty_cache()

json.dump({"prompt": wire_prompt, "gold": wire_gold, "model": NAME8, "runs": runs8}, open(f"{OUT}/study_wire_8b.json", "w"))
lines = [f"# Four-wire question, {NAME8}, plain (no hint)\n", f"**Prompt:** {wire_prompt}\n", f"**Gold:** {wire_gold}\n"]
for res in runs8:
    lines.append(f"\n---\n## Seed {res['seed']} | {res['tokens']} tokens | finished={res['finished']} | correct={res['correct']}\n")
    for k, p in enumerate([p.strip() for p in res["thinking"].split("\n\n") if p.strip()], 1):
        lines.append(f"**[{k}]** {p}\n")
    lines.append(f"\n**Final answer:** {res['answer']}\n")
open(f"{OUT}/study_wire_8b.md", "w").write("\n".join(lines))
shutil.copytree(OUT, D, dirs_exist_ok=True)

print("\n4B plain runs for comparison: both hit 8192 tokens, no answer (111 and 113 waits)")
for res in runs8:
    print(f"\n[8B seed {res['seed']}] thinking starts:", res["thinking"][:300].replace("\n", " "))
    print(f"[8B seed {res['seed']}] answer starts:  ", (res["answer"][:300] or "(no answer: hit the cap)").replace("\n", " "))
