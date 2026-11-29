# CELL M: does the magnet result repeat on other images? Three rows only, on N new MMMU Physics images.
# For each image:
#   target  = the ORIGINAL MMMU question (so the correct answer comes from the dataset, not from us)
#   donors  = 3 simpler questions about the SAME figure. The 8B writes the questions (from figure + original question,
#             it is not shown the answer). It then solves each one once; those runs are the "earlier work".
#   rows    = none | notes_short (each donor question + the model's own final answer to it, verbatim)
#                  | notes_full  (the model's own full thinking on the donor questions, verbatim)
#             both note types go in the QUESTION, same wording as the magnet runs. Nothing goes inside <think>.
# Pre-registered: images = first N of MMMU Physics validation that are multiple-choice, single-image, no image options,
#   and not the magnet. No picking by hand. Donor runs are used whether or not they are right (we cannot check them);
#   a wrong donor misleading the target is part of what is being measured.
# Resumable: rerun the cell after a disconnect and it skips what is done.
# Needs gen_img, OUT, D and the 8B loaded (RESTORE cell).
import os, re, ast, json, shutil, statistics, torch
from datasets import load_dataset

N_IMAGES, SEEDS, CAP, CAP_DONOR, N_SUB = 6, [0, 1, 2, 3], 12288, 8192, 3
SKIP_IDS = {"validation_Physics_1",      # four wires: donors never finish, every run hits the cap
            "validation_Physics_2"}      # THIS IS THE MAGNET IMAGE - already studied, would not be a new image
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
TAIL = "Think step by step, then give the letter of the correct answer."
os.makedirs(f"{OUT}/images", exist_ok=True)
SETUP, FILE_M = f"{OUT}/multi_setup_8b.json", f"{OUT}/multi_8b.jsonl"
setup = json.load(open(SETUP)) if os.path.exists(SETUP) else {}
def save_setup():
    json.dump(setup, open(SETUP, "w"), indent=1); shutil.copytree(OUT, D, dirs_exist_ok=True)
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

# --- 1. pick the images (fixed rule, no hand-picking) ---
ds = load_dataset("MMMU/MMMU", "Physics", split="validation")
picked = []
for ex in ds:
    if ex["question_type"] != "multiple-choice" or ex.get("image_2") is not None: continue
    if "<image" in ex["options"] or ex["id"] in SKIP_IDS: continue
    picked.append(ex)
    if len(picked) == N_IMAGES: break
for ex in picked:
    iid = ex["id"]
    if iid in setup: continue
    path = f"{OUT}/images/{iid}.png"; ex["image_1"].convert("RGB").save(path)
    q = re.sub(r"\s*<image \d+>\s*", " ", ex["question"]).strip()
    opts = ast.literal_eval(ex["options"])
    prompt = q + "\n" + "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts)) + "\n" + TAIL
    setup[iid] = {"img": path, "question": q, "prompt": prompt, "gold": ex["answer"], "subqs": [], "donors": []}
save_setup()

# --- 2. donor questions (written by the model, answer not shown) and donor runs ---
for iid, s in setup.items():
    if not s["subqs"]:
        ask = ("Here is a question about this figure:\n" + s["question"] + "\n\n"
               f"Write {N_SUB} short, simpler questions about the same figure whose answers someone would need on the way "
               "to answering it. Do not answer them. Do not repeat the original question. One per line, numbered.")
        r = gen_img(ask, s["img"], 0, 4096, "")
        s["subqs"] = [m.strip() for m in re.findall(r"^\s*\d+[.)]\s*(.+)$", r["answer"], flags=re.M)][:N_SUB]
        save_setup()
    print(f"\n{iid} | gold {s['gold']} | {s['question'][:110]}")
    for i, sq in enumerate(s["subqs"]):
        if i >= len(s["donors"]):
            r = gen_img(sq + "\nThink step by step, then answer in one or two sentences.", s["img"], 0, CAP_DONOR, "")
            s["donors"].append({"q": sq, "thinking": r["thinking"], "answer": r["answer"],
                                "finished": r["finished"], "total_tokens": r["total_tokens"]})
            save_setup(); torch.cuda.empty_cache()
        d = s["donors"][i]
        print(f"   donor {i+1}: {sq[:90]} | {d['total_tokens']} tok | finished = {d['finished']}")

# --- 3. the two kinds of notes, both verbatim model output ---
def notes_short(s):
    return "\n".join(f"- {d['q']} {d['answer'].strip()[:500]}" for d in s["donors"] if d["finished"])
def notes_full(s):
    return "\n\n".join(f"[{d['q']}]\n{d['thinking'].strip()}" for d in s["donors"] if d["finished"])
def prompt_with(notes, p):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + p
CONDS = {"none": lambda s: s["prompt"],
         "notes_short": lambda s: prompt_with(notes_short(s), s["prompt"]),
         "notes_full":  lambda s: prompt_with(notes_full(s), s["prompt"])}

# --- 4. run ---
done = {(r["img"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_M))} if os.path.exists(FILE_M) else set()
for iid, s in setup.items():
    if not any(d["finished"] for d in s["donors"]):
        print(f"{iid}: no finished donor, skipped"); continue
    for cond, make in CONDS.items():
        mem = {"none": "", "notes_short": notes_short(s), "notes_full": notes_full(s)}[cond]
        for seed in SEEDS:
            if (iid, cond, seed) in done: continue
            r = gen_img(make(s), s["img"], seed, CAP, "")
            r.update(img=iid, cond=cond, seed=seed, gold=s["gold"], memory_tokens=tk(mem),
                     correct=letter(r["answer"]) == s["gold"])
            with open(FILE_M, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{iid} {cond:12s} seed {seed} | notes {r['memory_tokens']:5d} | total {r['total_tokens']:6d} | "
                  f"finished = {r['finished']} | answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
            torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

# --- 5. summary ---
rows = [json.loads(l) for l in open(FILE_M)]
print(f"\n{'image':24s} {'condition':12s} n  notes  median gen (range)        TOTAL  vs none  correct  letters")
for iid, s in setup.items():
    base = None
    for cond in CONDS:
        rs = sorted([x for x in rows if x["img"] == iid and x["cond"] == cond], key=lambda x: x["seed"])
        if not rs: continue
        tot = [x["total_tokens"] for x in rs]
        med = statistics.median(tot); nt = rs[0]["memory_tokens"]; whole = nt + med
        if cond == "none": base = whole
        delta = f"{(whole/base-1)*100:+5.0f}%" if base else "    -"
        print(f"{iid:24s} {cond:12s} {len(rs)}  {nt:5d}  {med:6.0f} ({min(tot)}-{max(tot)})".ljust(62)
              + f"{whole:7.0f}  {delta}   {sum(x['correct'] for x in rs)}/{len(rs)}      "
              + " ".join(letter(x["answer"]) for x in rs) + f"  (gold {s['gold']})")
    print()
print("TOTAL = notes read + tokens written. This is the column that decides it: on every case so far,")
print("short notes lower the total and full traces raise it, even though full traces lower what is written.")
print("Magnet, for comparison: none 5977, 2/6 | short notes 4145-4644, 6/6 | full trace 1861, 6/6.")
print("The pattern to look for: short notes fix accuracy; the full trace is what cuts the tokens.")
