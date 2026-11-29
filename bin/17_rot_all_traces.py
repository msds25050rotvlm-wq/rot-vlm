# CELL ROT-ALL: did RoT fail on the orbit because it read only ONE trace?
# Test: give RoT a template made of the cleaned steps from ALL THREE warm-up traces (no human selection),
# in the paper's template format and wording, in both placements. Same image, same 4 seeds, same cap.
#   works now      -> the failure was retrieval (the facts were in memory, RoT took one trace)
#   still fails    -> RoT's format/instruction is the problem (short notes with the same facts got 4/4)
# Optional: HAND_PICK = list of step numbers (from the printed list) to test a hand-selected template instead.
# Needs: RESTORE + Cell ROT run in this session (uses its functions). No other changes to earlier results.
import json, statistics, shutil, torch

IMAGES = ["validation_Physics_7"]       # add "validation_Physics_4", "validation_Physics_2" later if useful
SEEDS, CAP = [0, 1, 2, 3], 12288
CONDS = ["rot_all_prompt", "rot_all_ti"]
HAND_PICK = None                          # e.g. [1, 3, 5] -> conditions become rot_hand_prompt / rot_hand_ti
RUN_GPU = False                           # first look at the template, then set True

setup = json.load(open(f"{OUT}/multi_setup_8b.json")); FILE_M = f"{OUT}/multi_8b.jsonl"
embed, EMB = load_embedder([d["thinking"] for s in setup.values() for d in s["donors"]] + [s["question"] for s in setup.values()])
print("embedding model:", EMB)
TMPL = {}
for iid in IMAGES:
    s = setup[iid]
    traces = [d["thinking"] for d in s["donors"] if d.get("finished") and d.get("thinking")]
    tpls = make_templates(traces, embed)                       # same cleaning as Cell ROT (incl. the direction check)
    steps, vecs, src = [], [], []
    for t, (st, V) in enumerate(tpls):
        for c, v in zip(st, V):
            if any(same_step(c, v, x, w) for x, w in zip(steps, vecs)): continue   # same step in two traces: keep once
            steps.append(c); vecs.append(v); src.append(t)
    print(f"\n{'=' * 100}\n{iid} | gold {s['gold']}\n{s['prompt']}\n\nall cleaned steps from the {len(tpls)} warm-up traces:")
    for k, (c, t) in enumerate(zip(steps, src), 1):
        print(f"   {k:2d}. [trace {t}] {c}")
    chosen = [steps[k - 1] for k in HAND_PICK] if HAND_PICK else steps
    TMPL[iid] = " ".join(f"Step {k+1}: {c}" for k, c in enumerate(chosen))
    print(f"\ntemplate given to the model ({'hand-picked' if HAND_PICK else 'all traces'}, {tk(TMPL[iid])} tokens):\n{TMPL[iid]}")
    print("\nfor comparison, Cell ROT's single-trace template:", PLAN.get(iid, "(run Cell ROT first)") if "PLAN" in globals() else "(run Cell ROT first)")

if HAND_PICK: CONDS = [c.replace("rot_all", "rot_hand") for c in CONDS]
if RUN_GPU:
    done = {(r["img"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_M))}
    for iid, tmpl in TMPL.items():
        s = setup[iid]
        for cond in CONDS:
            prompt, hint = (rot_prompt(tmpl, s["prompt"]), "") if cond.endswith("prompt") else rot_ti(tmpl, s["prompt"])
            added = tk(prompt) - tk(s["prompt"]) + (tk(hint) if hint else 0)
            for seed in SEEDS:
                if (iid, cond, seed) in done: continue
                r = gen_img(prompt, s["img"], seed, CAP, hint)
                r.update(img=iid, cond=cond, seed=seed, gold=s["gold"], memory=tmpl, memory_tokens=added,
                         correct=bool(r["finished"]) and strict_letter(r["answer"]) == s["gold"])
                with open(FILE_M, "a") as f: f.write(json.dumps(r) + "\n")
                print(f"{iid} {cond:16s} seed {seed} | added {added:4d} | generated {r['total_tokens']:6d} | "
                      f"answer {strict_letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
                torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

rows = [json.loads(l) for l in open(FILE_M)]
for iid in IMAGES:
    print(f"\n=== {iid} (gold {setup[iid]['gold']}) ===")
    print(f"{'condition':18s} n  added  median written   TOTAL  vs none  correct")
    base = None
    for cond in ["none", "notes_short", "rot_ti", "rot_prompt2"] + CONDS:
        rs = [x for x in rows if x["img"] == iid and x["cond"] == cond]
        if not rs: continue
        med = statistics.median(x["total_tokens"] for x in rs); add = rs[0].get("memory_tokens", 0); tot = add + med
        base = base or tot
        ok = sum(bool(x.get("finished", True)) and strict_letter(x.get("answer", "")) == setup[iid]["gold"] for x in rs)
        print(f"{cond:18s} {len(rs)}  {add:5d}  {med:8.0f}    {tot:7.0f}  {(tot/base-1)*100:+5.0f}%   {ok}/{len(rs)}")
