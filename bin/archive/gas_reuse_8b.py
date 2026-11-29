# CELL T-8B: does reusing the 8B's OWN Q2 reasoning (inside <think>) change the cost of Q3?
# Pre-registered: source = the 8B's Q2 seed-0 thinking, unedited | ONE neutral wrapper for every hint, which makes no claim
# about relatedness and gives no instruction | a wrapper-only control | 5 seeds | cap 4,096 | compare TOTAL tokens.
# Needs the 8B loaded as model8/processor8, followups_candidate_3_8b.json (Cell 8B-GAS) and followups_candidate_3.json.
import os, re, json, time, shutil, statistics, torch
from PIL import Image

OUT = "rot_onebyone"; D = "/content/drive/MyDrive/rot_onebyone"
assert "model8" in globals(), "load the 8B first"
f8 = json.load(open(f"{OUT}/followups_candidate_3_8b.json"))
f4 = json.load(open(f"{OUT}/followups_candidate_3.json"))          # only used for the exact prompts and gold letters
gas_path = f"{OUT}/images/gas.png"
assert os.path.exists(gas_path), "gas.png missing: run Cell 8B-GAS first (it creates it)"

TARGET = "Q3 lower T"
SEEDS = list(range(5))
MAX_NEW_TOKENS = 4096
SOURCE = f8["Q2 KE"]["runs"][0]["thinking"]                       # the 8B's own reasoning, fixed before running

IRR_LONG = ("Okay, let's see. The question is about a food web with grass, a rabbit, a fox and a hawk. I need to figure out "
 "which organism is a producer. First, I remember that producers make their own food, usually through photosynthesis. "
 "Grass is a plant, so it makes food from sunlight. Rabbits eat grass, so a rabbit is a primary consumer. Foxes eat rabbits, "
 "so a fox is a secondary consumer. The hawk eats foxes, so it is at the top. Wait, let me check the arrows. In a food web, "
 "arrows point from the organism that is eaten to the organism that eats it. So the arrow from grass to rabbit means the "
 "rabbit eats the grass. That fits. Now, the options: A. fox, B. grass, C. rabbit. Producers are at the bottom of the food web "
 "because they do not eat other organisms. The fox eats the rabbit, so it is not a producer. The rabbit eats the grass, so it is "
 "not a producer. The grass does not eat anything in the diagram; nothing has an arrow pointing into it. So the grass is the "
 "producer. Wait, could the hawk be a producer? No, hawks are animals and animals cannot make their own food. Let me double-check "
 "by thinking about energy. Energy enters the food web from the sun, and only producers can capture it. The grass captures the "
 "energy and passes it to the rabbit, then to the fox, and then to the hawk. Everything is consistent. "
 "Let me also recall how much energy moves between levels. Only about ten percent of the energy at one level is passed to the next, "
 "because most of it is used for movement and staying warm, or is lost as heat. So the grass holds the most energy, the rabbit holds "
 "less, the fox holds even less, and the hawk holds the least. That is why there are usually many more plants than hawks. Wait, does "
 "that change which organism is the producer? No, it only describes how much energy each level has. Let me re-read the question once "
 "more. It asks which organism is a producer, not which one has the most energy, so the definition is what matters. A producer makes "
 "its own food from sunlight, and only the grass does that. So the answer should be B, grass.")

tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
def trim_to(text, n_tokens):                                       # cut at a sentence end so the control matches the source length
    out = ""
    for s in re.split(r"(?<=[.?!])\s+", text):
        if tk((out + " " + s).strip()) > n_tokens:
            break
        out = (out + " " + s).strip()
    return out or text
IRR = trim_to(IRR_LONG, tk(SOURCE))
print("injected length (tokens): reused =", tk(SOURCE), "| irrelevant =", tk(IRR),
      "(keep within about 30% of each other; if the irrelevant one is much shorter, tell Claude)")

WRAP = "Earlier I reasoned as follows:\n{}\n"                       # no relatedness claim, no instruction, no closing sentence
HINTS = {"none": None, "wrapper_only": WRAP.format("(nothing yet)"),
         "irrelevant": WRAP.format(IRR), "reused": WRAP.format(SOURCE)}
FACTS = {"speeds": r"1,?200[\s\S]*?1,?000|1,?000[\s\S]*?1,?200", "mass": r"\b30\s?u\b",
         "KE=1/2mv2": r"(?:1/2|½|0\.5)\)?\s*\*?\s*m(?=[\s\*v\(²^])", "(3/2)kT": r"3/2\)?\s*\*?\s*k\s*\*?\s*T",
         "squares": r"1,?440,?000|1\.44\b|1,?000,?000"}

def run_hint(prompt, hint, seed):
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image", "path": gas_path}, {"type": "text", "text": prompt}]}]
    text = processor8.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    if hint:
        text += hint                                               # inside the thinking, part of the prompt (not counted below)
    img = Image.open(gas_path).convert("RGB")
    inputs = processor8(text=[text], images=[img], return_tensors="pt").to(model8.device)
    with torch.no_grad():
        out = model8.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = processor8.decode(gen, skip_special_tokens=False)
    for t_ in ["<|im_end|>", "<|endoftext|>"]:
        dec = dec.replace(t_, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    n_think = tk(thinking)
    return {"total_tokens": int(gen.shape[0]), "think_tokens": n_think, "skipped": n_think == 0,
            "finished": bool(gen.shape[0] < MAX_NEW_TOKENS), "answer": answer.strip(), "thinking": thinking.strip(),
            "waits": len(re.findall(r"\bWait\b", dec)),
            "facts": sum(bool(re.search(p, thinking, re.I)) for p in FACTS.values())}

RUNS = f"{OUT}/transfer_runs_8b.jsonl"
done = {(r["cond"], r["seed"]) for r in map(json.loads, open(RUNS))} if os.path.exists(RUNS) else set()
prompt, gold = f4[TARGET]["prompt"], f4[TARGET]["gold"]
for cond, hint in HINTS.items():
    for seed in SEEDS:
        if (cond, seed) in done:
            continue
        r = run_hint(prompt, hint, seed)
        m = re.findall(r"\b([A-H])\b", r["answer"])
        r.update(target=TARGET, cond=cond, seed=seed, correct=bool(m) and m[-1] == gold)
        with open(RUNS, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(TARGET, cond, "seed", seed, "| total", r["total_tokens"], "| thinking", r["think_tokens"],
              "| skipped =", r["skipped"], "| finished =", r["finished"], "| waits", r["waits"], "| correct =", r["correct"])
        torch.cuda.empty_cache()
    shutil.copytree(OUT, D, dirs_exist_ok=True)

rows = [json.loads(l) for l in open(RUNS)]
print("\n=== 8B,", TARGET, ": total tokens = thinking + answer (the hint is not counted) ===")
for cond in HINTS:
    rs = [x for x in rows if x["cond"] == cond]
    if not rs:
        continue
    tot = [x["total_tokens"] for x in rs]
    print(f"{cond:13s} n={len(rs)} | median total {statistics.median(tot):6.0f} (range {min(tot)}-{max(tot)}) | "
          f"median thinking {statistics.median(x['think_tokens'] for x in rs):5.0f} | skipped {sum(x['skipped'] for x in rs)}/{len(rs)} | "
          f"capped {sum(not x['finished'] for x in rs)}/{len(rs)} | waits {statistics.mean(x['waits'] for x in rs):4.1f} | "
          f"facts {statistics.mean(x['facts'] for x in rs):3.1f}/5 | correct {sum(x['correct'] for x in rs)}/{len(rs)}")
