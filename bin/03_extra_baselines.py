# CELL P: (1) three more no-hint baseline runs (seeds 3, 4, 5), (2) score force and field separately for every magnet run.
# Needs gen_img, score, MAGNET_PROMPT, MAGNET_IMG, MAGNET_GOLD, OUT, D and the 8B loaded (same session as the splice cell).
import os, re, json, shutil, statistics, torch

RUN_BASELINE = True          # set False to only re-score existing runs (no GPU)
CAP = 12288
BASE_FILE = f"{OUT}/magnet_reuse_8b.jsonl"      # the earlier "none" runs live here; new ones are appended with cond="none"

# ---------- 1. extra baseline runs ----------
if RUN_BASELINE:
    done = {(r["cond"], r["seed"]) for r in map(json.loads, open(BASE_FILE))} if os.path.exists(BASE_FILE) else set()
    for seed in [3, 4, 5]:
        if ("none", seed) in done:
            continue
        r = gen_img(MAGNET_PROMPT, MAGNET_IMG, seed, CAP, "")
        r.update(cond="none", seed=seed, correct=score(r["answer"], MAGNET_GOLD), skipped=(r["think_tokens"] == 0))
        with open(BASE_FILE, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"none seed {seed} | total {r['total_tokens']} | finished = {r['finished']} | correct = {r['correct']} | {r['seconds']}s")
        torch.cuda.empty_cache()
        shutil.copytree(OUT, D, dirs_exist_ok=True)

# ---------- 2. two-part scoring ----------
OPTS = {"A": ("right", "right"), "B": ("right", "left"), "C": ("left", "right"), "D": ("zero", "left")}

def clean(t):
    return re.sub(r"[*_#`$\\{}]", "", t)

def find_dir(text, anchor, window=160):
    """direction stated after the LAST mention of `anchor` (the final summary usually comes last)"""
    for h in reversed(list(re.finditer(anchor, text, re.I))):
        m = re.search(r"\b(right|left)\b|\b(zero|no force|no direction)\b", text[h.end():h.end() + window], re.I)
        if m:
            return "zero" if m.group(2) else m.group(1).lower()
    return None

def parts(answer):
    t = clean(answer)
    force = find_dir(t, r"force on the magnet")
    field = find_dir(t, r"(magnetic )?field at the cent(er|re)( of the loop)?|induced (magnetic )?field")
    pair = re.findall(r"to the (right|left)\s*/\s*to the (right|left)", t, re.I)     # fallback: "To the right/To the right"
    if pair and (force is None or field is None):
        force = force or pair[-1][0].lower(); field = field or pair[-1][1].lower()
    m = re.findall(r"\b([A-D])\b", t)
    letter = m[-1] if m else None
    consistent = (OPTS[letter] == (force, field)) if (letter in OPTS and force and field) else None
    return force, field, letter, consistent

rows = []
for path in [BASE_FILE, f"{OUT}/magnet_splice_8b.jsonl"]:
    if os.path.exists(path):
        for x in map(json.loads, open(path)):
            if path == BASE_FILE and x["cond"] != "none":
                continue          # only the baseline from this file
            rows.append(x)

print(f"\n{'cond':15s} seed  total   letter  force  field  letter matches text?")
for x in sorted(rows, key=lambda x: (x["cond"] != "none", x["cond"], x["seed"])):
    f, fd, L, ok = parts(x["answer"])
    x["_force"], x["_field"] = f, fd
    print(f"{x['cond']:15s} {x['seed']:4d} {x['total_tokens']:6d}   {L or '-':6s}  {f or '-':5s}  {fd or '-':5s}  {ok}")

print(f"\n{'cond':15s} n  finished  letter correct  force right  field right")
for c in ["none", "bridge_only", "splice_M1", "splice_M3", "unrelated_para"]:
    rs = [x for x in rows if x["cond"] == c]
    if rs:
        print(f"{c:15s} {len(rs)}  {sum(x['finished'] for x in rs)}/{len(rs)}       {sum(x['correct'] for x in rs)}/{len(rs)}"
              f"            {sum(x['_force'] == 'right' for x in rs)}/{len(rs)}          {sum(x['_field'] == 'right' for x in rs)}/{len(rs)}")
print("\nA '-' means the parser found no statement for that part (e.g. a capped run). Check those rows by eye.")
