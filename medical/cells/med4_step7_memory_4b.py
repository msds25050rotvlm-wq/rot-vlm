# MED STEP 4 (4B, T4): does memory of Steps 1-6 help the model on Step 7 (diagnosis)?
# Three conditions on the SAME 3 X-rays, Step 7 only, 2 seeds each:
#   none : no memory                                     (seed 0 already exists from med3; we add seed 1)
#   own  : the model's OWN THINKING on Steps 1-6, verbatim (last 2 paragraphs of each step's <think>, from med3)
#   gold : the dataset's CORRECT answers + reasoning for Steps 1-6  (upper bound, like walk_E clean memory)
# Memory goes inside <think> followed by the trust bridge, same placement as Thesis I.
# Run in the same session as med1/med3. Safe to re-run: finished runs are skipped. ~15 runs, ~20-25 min.
import os, json, re, statistics as st

OUT = f"{S}/step7_memory_4b.jsonl"
SEEDS, CAP = [0, 1], 8192
BRIDGE = ("Those are facts I already worked out about this same X-ray, so I will use them directly instead of "
          "re-examining everything. This question is different, so I only need to work out what is still missing. First,")

screen = [json.loads(l) for l in open(FILE)]                        # med3 results (no memory, seed 0)
own_run = {(r["case"], r["step"]): r for r in screen}

def opt_text(step, letter):
    """'B' -> 'B. Scattered' (the full option line), so the memory says what was chosen, not just a letter."""
    for o in step["options"]:
        if re.match(rf"^\s*{re.escape(str(letter))}[\.\)]", str(o)):
            return str(o)
    return str(letter)

def memory(c, kind):
    lines = []
    for s in c["vqa_chain"][:6]:
        if kind == "own":
            # the model's OWN THINKING for this step, verbatim. Selection only (no rewriting): we keep the
            # last 2 paragraphs, which is where it states what it concluded about the image.
            r = own_run[(c["patient_id"], s["step"])]
            paras = [p.strip() for p in r["thinking"].split("\n\n") if p.strip()]
            lines.append(f"Q: {s['question']}\n" + "\n\n".join(paras[-2:]))
        else:
            lines.append(f"Q: {s['question']}\nAnswer: {opt_text(s, s['answer'])}\nWhy: {s['reasoning']}")
    return "Earlier, I answered these questions about this same chest X-ray:\n\n" + "\n\n".join(lines) + "\n\n" + BRIDGE

def final_answer(text):
    m = re.findall(r"final answer\s*[:：]\s*(.+)", text, flags=re.I)
    return m[-1].strip().strip("*. ") if m else ""
letter = lambda p: (re.match(r"\s*([A-Z])\b", p) or re.match(r"(.)", p + " "))[1].upper()

done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done.add((r["case"], r["cond"], r["seed"]))

for c in picked:
    s7 = c["vqa_chain"][6]
    print(f"\n=== {c['patient_id'][:20]} | Step 7 options: {s7['options']} | gold: {opt_text(s7, s7['answer'])}")
    print("    no-memory seed 0 picked:", opt_text(s7, letter(own_run[(c['patient_id'], 'Step 7')]['pred'] or '?')))
    prompt = PROMPT.format(q=s7["question"], opts="\n".join(str(o) for o in s7["options"]))
    for cond in ["none", "own", "gold"]:
        hint = "" if cond == "none" else memory(c, cond)
        if cond != "none":
            print(f"    [{cond} memory: {tk(hint)} tokens]")
        for seed in SEEDS:
            if cond == "none" and seed == 0:
                continue                                              # already have it from med3
            if (c["patient_id"], cond, seed) in done:
                continue
            r = gen_img(prompt, c["local_image"], seed, CAP, hint=hint)
            pred = final_answer(r["answer"]) or final_answer(r["thinking"][-400:])
            right = bool(pred) and letter(pred) == str(s7["answer"]).strip().upper()
            rec = {"case": c["patient_id"], "cond": cond, "seed": seed, "mem_tokens": tk(hint) if hint else 0,
                   "gold": s7["answer"], "pred": pred, "right": right, **r}
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"    {cond:>4} seed {seed} | {r['total_tokens']:>5} tok | {r['seconds']:>5}s | "
                  f"{'' if r['finished'] else 'CAP HIT | '}pred={pred[:40]!r} -> {'right' if right else 'WRONG'}")

# ---------- summary (none seed 0 comes from med3) ----------
rows = [json.loads(l) for l in open(OUT)]
for c in picked:
    r0 = own_run[(c["patient_id"], "Step 7")]
    rows.append({"case": c["patient_id"], "cond": "none", "seed": 0, "mem_tokens": 0,
                 "right": r0["right"], "total_tokens": r0["total_tokens"]})
print("\nSTEP 7 (diagnosis), 3 X-rays x 2 seeds")
for cond in ["none", "own", "gold"]:
    rs = [r for r in rows if r["cond"] == cond]
    if not rs: continue
    print(f"{cond:>4}: right {sum(r['right'] for r in rs)}/{len(rs)} | median generated {st.median([r['total_tokens'] for r in rs]):,.0f} tok"
          f" | memory {st.median([r['mem_tokens'] for r in rs]):,.0f} tok")
print("\nNote: gold reasoning was written from the radiology report, so it may hint at the diagnosis -> treat 'gold' as an upper bound.")
