# CELL 8B-GAS: the same gas-image questions (Q1-Q5, 3 seeds, no hints) on Qwen3-VL-8B-Thinking.
# Needs `model8` and `processor8` already loaded (Cell 8B) and followups_candidate_3.json from the 4B run.
import os, re, json, time, shutil, statistics, torch
from datasets import load_dataset
from PIL import Image

OUT = "rot_onebyone"; D = "/content/drive/MyDrive/rot_onebyone"
SEEDS = [0, 1, 2]
MAX_NEW_TOKENS = 4096
assert "model8" in globals(), "load the 8B model first (run Cell 8B)"
if os.path.exists(D):
    shutil.copytree(D, OUT, dirs_exist_ok=True)
SRC = f"{OUT}/followups_candidate_3.json"
assert os.path.exists(SRC), "followups_candidate_3.json not found (it holds the 4B runs and the exact prompts)"
f4 = json.load(open(SRC))

# the gas image (4th physics image with a picture in ScienceQA validation)
gas_path = f"{OUT}/images/gas.png"
if not os.path.exists(gas_path):
    os.makedirs(OUT + "/images", exist_ok=True)
    n = 0
    for row in load_dataset("derek-thomas/ScienceQA", split="validation", streaming=True):
        if row["image"] is None or row["topic"] != "physics":
            continue
        if n == 3:
            row["image"].convert("RGB").save(gas_path); assert "gas" in row["hint"]; break
        n += 1

FACTS = {"speeds": r"1,?200[\s\S]*?1,?000|1,?000[\s\S]*?1,?200", "mass30u": r"\b30\s?u\b",
         "KE=1/2mv2": r"(?:1/2|½|0\.5)\)?\s*\*?\s*m(?=[\s\*v\(²^])", "(3/2)kT": r"3/2\)?\s*\*?\s*k\s*\*?\s*T",
         "squares": r"1,?440,?000|1\.44\b|1,?000,?000"}

def run8(prompt, gold, seed):
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image", "path": gas_path}, {"type": "text", "text": prompt}]}]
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
    m = re.findall(r"\b([A-H])\b", answer)
    return {"seed": seed, "tokens": int(gen.shape[0]),
            "think_tokens": len(processor8.tokenizer(thinking, add_special_tokens=False)["input_ids"]),
            "finished": bool(gen.shape[0] < MAX_NEW_TOKENS), "seconds": round(time.time() - t0, 1),
            "thinking": thinking.strip(), "answer": answer.strip(), "waits": len(re.findall(r"\bWait\b", dec)),
            "correct": bool(m) and m[-1] == gold}

R8 = f"{OUT}/followups_candidate_3_8b.json"
res8 = json.load(open(R8)) if os.path.exists(R8) else {}
for name, v in f4.items():
    res8.setdefault(name, {"prompt": v["prompt"], "gold": v["gold"], "runs": []})
    for s in SEEDS:
        if any(x["seed"] == s for x in res8[name]["runs"]):
            continue
        r = run8(v["prompt"], v["gold"], s)
        res8[name]["runs"].append(r)
        print(f"8B {name} seed {s}: {r['tokens']} tok ({r['think_tokens']} thinking) | {r['waits']} waits | finished={r['finished']} | correct={r['correct']}")
        json.dump(res8, open(R8, "w"))
        torch.cuda.empty_cache()
shutil.copytree(OUT, D, dirs_exist_ok=True)

print("\n=== 4B vs 8B, same questions and seeds (thinking tokens per seed) ===")
for name in f4:
    t4 = [x["think_tokens"] for x in f4[name]["runs"]]
    t8 = [x["think_tokens"] for x in sorted(res8[name]["runs"], key=lambda x: x["seed"])]
    c8 = sum(x["correct"] for x in res8[name]["runs"])
    print(f"{name:11s} 4B {t4} | 8B {t8} | 8B correct {c8}/{len(t8)}")

print("\n=== facts the 8B model re-states, runs out of 3 ===")
print(f"{'':11s}" + "".join(f"{k:>11s}" for k in FACTS))
for name in f4:
    rs = res8[name]["runs"]
    print(f"{name:11s}" + "".join(f"{sum(bool(re.search(p, x['thinking'], re.I)) for x in rs):>11d}" for p in FACTS.values()))
