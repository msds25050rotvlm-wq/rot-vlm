# CELL W2: does injecting the 8B's OWN sub-question reasoning (inside <think>) cut the ~15,000-token full question?
# Pre-registered (fixed before running):
#   reusable traces = the first correct, finished run (seed 0, else seed 1) of S2, S3, S4 and S5, verbatim and unedited
#   one neutral wrapper for every condition | conditions: reused / wrapper_only / unrelated | seeds 0 and 1 | cap 16,384
#   baseline = the plain 8B runs already saved in wires_8b.jsonl (same prompt, same cap) | compare TOTAL tokens, finished, correct
# Needs the SETUP cell, Cell W1 (wire_subq_8b.json), and the 8B loaded as model8/processor8.
import os, re, json, shutil, statistics, torch
from PIL import Image
assert "model8" in globals() and "WIRE_PROMPT" in globals(), "run the SETUP cell and load the 8B first"

CAP = 16384
SEEDS = [0, 1]
RUN_NOW = ["reused"]          # run this first; then ["wrapper_only"], then ["unrelated"] (each is about 15 to 30 minutes per seed)
tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])

def first_good(runs):
    for x in sorted(runs, key=lambda x: x["seed"]):
        if x["correct"] and x["finished"]:
            return x
    return None

# --- 1. the reusable sub-question traces (the 8B's own) ---
sub = json.load(open(f"{OUT}/wire_subq_8b.json"))
reused_traces = []
for name in ["S2 attract", "S3 left wire", "S4 top wire", "S5 top+bottom"]:
    g = first_good(sub[name]["runs"]) if name in sub else None
    if g is None:
        print(f"WARNING: no correct, finished run for {name}; it is left out")
        continue
    reused_traces.append(g["thinking"])
    print(f"{name}: using seed {g['seed']} ({g['think_tokens']} thinking tokens)")

# --- 2. a same-style control: the 8B's own reasoning about the OTHER (gas) image, same number of traces ---
gas_file = f"{OUT}/followups_candidate_3_8b.json"
if not os.path.exists(gas_file):
    gas_file = f"{OUT}/followups_candidate_3.json"
    print("WARNING: using the 4B gas traces for the control (the 8B gas file was not found)")
gas = json.load(open(gas_file))
unrelated_traces = []
for name in ["Q1 speed", "Q2 KE", "Q3 lower T", "Q5 mass x2"][:len(reused_traces)]:
    g = first_good(gas[name]["runs"])
    if g:
        unrelated_traces.append(g["thinking"])

WRAP = "Earlier I reasoned as follows:\n{}\n"        # no relatedness claim, no instruction, no closing sentence
HINTS = {"reused": WRAP.format("\n\n".join(reused_traces)),
         "wrapper_only": WRAP.format("(nothing yet)"),
         "unrelated": WRAP.format("\n\n".join(unrelated_traces))}
print("\ninjected length (tokens): reused =", tk("\n\n".join(reused_traces)),
      "| unrelated =", tk("\n\n".join(unrelated_traces)), "(keep within about 30% of each other)")

def run_hint_img(prompt, image_path, hint, seed, max_new):
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image", "path": image_path}, {"type": "text", "text": prompt}]}]
    text = processor8.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    text += hint                                      # inside the thinking, part of the prompt (not counted below)
    img = Image.open(image_path).convert("RGB")
    inputs = processor8(text=[text], images=[img], return_tensors="pt").to(model8.device)
    with torch.no_grad():
        out = model8.generate(**inputs, max_new_tokens=max_new, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = processor8.decode(gen, skip_special_tokens=False)
    for t_ in ["<|im_end|>", "<|endoftext|>"]:
        dec = dec.replace(t_, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    n_think = tk(thinking)
    m = re.findall(r"\b([A-J])\b", answer)
    return {"total_tokens": int(gen.shape[0]), "think_tokens": n_think, "skipped": n_think == 0,
            "finished": bool(gen.shape[0] < max_new), "answer": answer.strip(), "thinking": thinking.strip(),
            "waits": len(re.findall(r"\bWait\b", dec)), "correct": bool(m) and m[-1] == WIRE_GOLD}

FILE_W = f"{OUT}/wire_reuse_8b.jsonl"
done = {(r["cond"], r["seed"]) for r in map(json.loads, open(FILE_W))} if os.path.exists(FILE_W) else set()
for cond in RUN_NOW:
    for seed in SEEDS:
        if (cond, seed) in done:
            continue
        r = run_hint_img(WIRE_PROMPT, WIRE_IMG, HINTS[cond], seed, CAP)
        r.update(cond=cond, seed=seed)
        with open(FILE_W, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"8B wire | {cond} seed {seed} | total {r['total_tokens']} | thinking {r['think_tokens']} | skipped = {r['skipped']} | "
              f"waits {r['waits']} | finished = {r['finished']} | correct = {r['correct']}")
        print("   answer ends:", (r["answer"][-250:] or "(no answer: hit the cap)").replace("\n", " "))
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

print("\n=== four-wire question on the 8B: total tokens (thinking + answer; the injected text is not counted) ===")
plain = f"{OUT}/wires_8b.jsonl"
groups = [("plain (no hint)", [json.loads(l) for l in open(plain)] if os.path.exists(plain) else [])]
allw = [json.loads(l) for l in open(FILE_W)] if os.path.exists(FILE_W) else []
groups += [(c, [x for x in allw if x["cond"] == c]) for c in HINTS]
for label, rows in groups:
    if not rows:
        continue
    tot = [x["total_tokens"] for x in rows]
    print(f"{label:16s} n={len(rows)} | totals {sorted(tot)} | finished {sum(x['finished'] for x in rows)}/{len(rows)} | "
          f"correct {sum(bool(x['correct']) for x in rows)}/{len(rows)} | waits {statistics.mean(x['waits'] for x in rows):5.1f}")
