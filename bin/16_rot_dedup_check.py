# CELL ROT-CHECK: what does the within-trace de-duplication delete? (no GPU; run after Cell ROT, same session)
# For every donor trace it prints each deleted sentence next to the earlier step it was judged to repeat, with the
# normalised similarity. Read the pairs: if a deleted sentence says something DIFFERENT (a new step), the threshold is
# too loose. The last column shows whether that pair would still be deleted at a stricter threshold (0.90 = cos 0.80).
import json
STRICT = 0.90
setup = json.load(open(f"{OUT}/multi_setup_8b.json"))
embed, EMB = load_embedder([d["thinking"] for s in setup.values() for d in s["donors"]] + [s["question"] for s in setup.values()])
print("embedding model:", EMB)
tot_kept = tot_del = tot_del_strict = 0
for iid, s in setup.items():
    traces = [(d["q"], d["thinking"]) for d in s["donors"] if d.get("finished") and d.get("thinking")]
    if not traces: continue
    print(f"\n{'=' * 100}\n{iid}")
    for k, (q, th) in enumerate(traces):
        cand = []
        for x in sentences(th):
            c = clean(x)
            if BAD.search(x) or BAD.search(c) or META.search(c) or len(c) < 20 or len(c) > 300 or len(c.split()) < 4: continue
            cand.append(c)
        if not cand: continue
        E = embed(cand); kept, kv = [], []
        print(f"  trace {k} ({q[:70]}): {len(cand)} clean sentences")
        for c, e in zip(cand, E):
            sims = [nsim(e, v) for v in kv]
            if sims and max(sims) >= TAU:
                j = max(range(len(sims)), key=lambda i: sims[i]); still = max(sims) >= STRICT
                tot_del += 1; tot_del_strict += still
                print(f"    DELETED  sim {max(sims):.3f} {'(also at 0.90)' if still else '(KEPT at 0.90)'}")
                print(f"       new : {c[:120]}")
                print(f"       repeats: {kept[j][:120]}")
            else:
                kept.append(c); kv.append(e)
        tot_kept += len(kept)
print(f"\nkept {tot_kept} steps, deleted {tot_del} as repeats; at the stricter 0.90, {tot_del_strict} of those would still be deleted.")
print("If many 'new' sentences above are genuinely different steps, rebuild the templates with a stricter de-duplication threshold.")
