# CELL S: the same magnet experiments on the smaller models (Qwen3-VL-4B-Thinking and 2B-Thinking).
# Self-contained: it does not need gen_img or the 8B. It reads the 8B's question family so the prompts are identical.
# Pre-registered (fixed before running, same rules as the 8B):
#   stage 1 "family":  the full question (F0) + F1-F9, 3 seeds each, cap 12,288, no hints   -> overlap / cost per question
#   stage 2 "reuse":   source = THIS model's own lowest-seed F4 run that is correct AND finished, answer-letter sentences removed
#                      (if seeds 0-2 have none, F4 seeds 3-5 are tried; if still none, reuse is skipped and that is reported)
#                      targets F1 and F7 | none (seeds 3-5 added to the family's 0-2), prompt_reused_clean, think_reused_clean | 6 seeds
#   same wording as the 8B runs | counts generated tokens only
# One model at a time: it loads it, runs, saves after every run, then frees the GPU. Rerunning the cell skips finished runs.
import os, re, json, time, shutil, statistics, gc, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

OUT = "rot_onebyone"; D = "/content/drive/MyDrive/rot_onebyone"     # mount Drive first
RUN_MODELS = ["4B"]              # then ["2B"]; each model is several hours
STAGES = ["family", "reuse"]
CAP = 12288
NAMES = {"4B": "Qwen/Qwen3-VL-4B-Thinking", "2B": "Qwen/Qwen3-VL-2B-Thinking"}

fam8 = json.load(open(f"{OUT}/magnet_family_8b.json"))
QS = {k: (v["prompt"], v["gold"]) for k, v in fam8.items()}            # F0-F9, identical prompts to the 8B
IMG_PATH = MAGNET_IMG if "MAGNET_IMG" in globals() else next(
    (f"{OUT}/images/{f}" for f in os.listdir(f"{OUT}/images") if "magnet" in f.lower()), None)
assert IMG_PATH, "magnet image not found: set MAGNET_IMG = '<path to the magnet image>' and rerun"
IMG = Image.open(IMG_PATH).convert("RGB")
print("image:", IMG_PATH, "| questions:", list(QS))

ANS = re.compile(r"[^.\n]*\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b[^.\n]*[.\n]?", re.I)
def prompt_with(notes, prompt):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + prompt
def think_with(notes):
    return notes + "\n\nThat was some earlier reasoning of mine. First,"
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

def gen_any(model_, proc_, prompt, seed, hint=""):
    """One run; `hint` is placed inside <think> and the model continues from it. Counts generated tokens only."""
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc_.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if hint:
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        text += hint
    inputs = proc_(text=[text], images=[IMG], return_tensors="pt").to(model_.device)
    t0 = time.time()
    with torch.no_grad():
        out = model_.generate(**inputs, max_new_tokens=CAP, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = proc_.decode(gen, skip_special_tokens=False)
    for t in ["<|im_end|>", "<|endoftext|>", "<think>"]:
        dec = dec.replace(t, "")
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    return {"total_tokens": int(gen.shape[0]), "finished": bool(gen.shape[0] < CAP), "seconds": round(time.time() - t0, 1),
            "thinking": thinking.strip(), "answer": answer.strip()}

def load_rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

def run_and_save(path, model_, proc_, key, q, cond, seed, prompt, hint, gold):
    r = gen_any(model_, proc_, prompt, seed, hint)
    r.update(q=q, cond=cond, seed=seed, letter=letter(r["answer"]), correct=letter(r["answer"]) == gold)
    with open(path, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{key} {q:17s} {cond:20s} seed {seed} | total {r['total_tokens']:6d} | finished = {r['finished']} | "
          f"answer {r['letter']} | correct = {r['correct']} | {r['seconds']}s")
    torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)
    return r

for key in RUN_MODELS:
    tag = key.lower()
    proc_ = AutoProcessor.from_pretrained(NAMES[key])
    model_ = AutoModelForMultimodalLM.from_pretrained(NAMES[key], dtype=torch.bfloat16, device_map="auto").eval()   # torch_dtype= on older versions
    print(f"\n{key} loaded")
    FILE_FAM, FILE_RE = f"{OUT}/magnet_family_{tag}.jsonl", f"{OUT}/magnet_reuse_F4_{tag}.jsonl"

    # --- stage 1: the question family, 3 seeds, no hints ---
    if "family" in STAGES:
        done = {(r["q"], r["seed"]) for r in load_rows(FILE_FAM)}
        for q, (prompt, gold) in QS.items():
            for seed in [0, 1, 2]:
                if (q, seed) not in done:
                    run_and_save(FILE_FAM, model_, proc_, key, q, "none", seed, prompt, "", gold)

    # --- stage 2: reuse this model's own F4 trace on F1 and F7 ---
    if "reuse" in STAGES:
        F4 = next(k for k in QS if k.startswith("F4"))
        pick = lambda: next((x for x in sorted(load_rows(FILE_FAM), key=lambda x: x["seed"])
                             if x["q"] == F4 and x["correct"] and x["finished"]), None)
        src = pick()
        for seed in [3, 4, 5]:                         # only if seeds 0-2 gave no usable trace
            if src:
                break
            if (F4, seed) not in {(r["q"], r["seed"]) for r in load_rows(FILE_FAM)}:
                run_and_save(FILE_FAM, model_, proc_, key, F4, "none", seed, QS[F4][0], "", QS[F4][1])
            src = pick()
        if not src:
            print(f"\n{key}: no correct, finished F4 run in 6 seeds -> reuse skipped (report this)")
        else:
            SOURCE = ANS.sub("", src["thinking"])
            print(f"\n{key} source: F4 seed {src['seed']} | {len(proc_.tokenizer(SOURCE)['input_ids'])} tokens after cleaning | "
                  f"answer-letter sentences left: {len(ANS.findall(SOURCE))}")
            CONDS = {"none": lambda p: (p, ""),
                     "prompt_reused_clean": lambda p: (prompt_with(SOURCE, p), ""),
                     "think_reused_clean": lambda p: (p, think_with(SOURCE))}
            done = {(r["q"], r["cond"], r["seed"]) for r in load_rows(FILE_RE)}
            for q in [k for k in QS if k.startswith(("F1", "F7"))]:
                prompt0, gold = QS[q]
                for cond, make in CONDS.items():
                    for seed in range(6):
                        if (cond == "none" and seed < 3) or (q, cond, seed) in done:
                            continue                   # none seeds 0-2 come from the family stage
                        p, h = make(prompt0)
                        run_and_save(FILE_RE, model_, proc_, key, q, cond, seed, p, h, gold)

    del model_, proc_; gc.collect(); torch.cuda.empty_cache()

# --- summary: every model that has results, next to the 8B ---
def line(rs, gold):
    tot = [x["total_tokens"] for x in rs]
    return (f"n={len(rs)} | median {statistics.median(tot):6.0f} ({min(tot)}-{max(tot)}) | finished {sum(x['finished'] for x in rs)}/{len(rs)} | "
            f"correct {sum(letter(x['answer']) == gold for x in rs)}/{len(rs)} | " + " ".join(letter(x["answer"]) for x in sorted(rs, key=lambda x: x["seed"])))
re8 = load_rows(f"{OUT}/magnet_reuse_F4_8b.jsonl")
for key in ["8B", "4B", "2B"]:
    tag = key.lower()
    if key == "8B":
        fam = {q: v["runs"] for q, v in fam8.items()}
        reuse = {(r["target"], r["cond"]): [] for r in re8}
        for r in re8:
            reuse[(r["target"], r["cond"])].append(r)
    else:
        rows = load_rows(f"{OUT}/magnet_family_{tag}.jsonl")
        if not rows:
            continue
        fam = {q: [r for r in rows if r["q"] == q] for q in QS}
        reuse = {}
        for r in load_rows(f"{OUT}/magnet_reuse_F4_{tag}.jsonl"):
            reuse.setdefault((r["q"], r["cond"]), []).append(r)
    print(f"\n===== {key}: question family (no hints) =====")
    for q, (_, gold) in QS.items():
        if fam.get(q):
            print(f"  {q:17s} {line(fam[q], gold)}")
    print(f"----- {key}: reuse of its own F4 trace -----")
    for q in [k for k in QS if k.startswith(("F1", "F7"))]:
        gold = QS[q][1]
        for cond in ["none", "prompt_reused_clean", "think_reused_clean"]:
            rs = reuse.get((q, cond), []) + (fam.get(q, []) if cond == "none" and key != "8B" else [])
            if cond == "none" and key == "8B":
                rs = fam[q] + reuse.get((q, "none"), [])
            if rs:
                print(f"  {q:17s} {cond:20s} {line(rs, gold)}")
