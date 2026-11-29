# CELL SHOW: display the images where RoT worked (and one where it failed, for contrast). No GPU, seconds.
# Run after Cell ROT in the same session (it uses PLAN, the templates Cell ROT built). If PLAN is missing,
# run Cell ROT once with RUN_GPU = False first.
import json, re, statistics
from IPython.display import display, Markdown, Image as ShowImage   # not "Image": that would break gen_img

SHOW = [("validation_Physics_8", "RoT worked: clean, complete template"),
        ("validation_Physics_3", "RoT worked: clean template"),
        ("validation_Physics_7", "RoT failed (for contrast): useful facts spread over three traces, RoT read one")]
setup = json.load(open(f"{OUT}/multi_setup_8b.json"))
rows = [json.loads(l) for l in open(f"{OUT}/multi_8b.jsonl")]
def best(cond_list, iid):
    for c in cond_list:
        rs = [x for x in rows if x["img"] == iid and x["cond"] == c]
        if rs: return c, rs
    return None, []
for iid, label in SHOW:
    s = setup[iid]
    display(Markdown(f"---\n## {iid}: {label}\n**Correct answer: {s['gold']}**"))
    display(ShowImage(filename=s["img"], width=420))
    display(Markdown("**Question as asked:**\n\n```\n" + s["prompt"] + "\n```"))
    display(Markdown("**Warm-up questions the model wrote and answered first:**\n\n" +
                     "\n".join(f"- {d['q']}" for d in s["donors"])))
    if "PLAN" in globals() and iid in PLAN:
        display(Markdown("**RoT template retrieved from the graph:**\n\n> " + PLAN[iid].replace(" Step ", "\n>\n> Step ")))
    table = ["| method | added input | tokens written (median) | total | vs none | correct |", "|---|---|---|---|---|---|"]
    base = None
    for name, conds in [("no notes", ["none"]), ("short notes (prompt)", ["notes_short"]),
                        ("RoT + TI (think)", ["rot_ti2", "rot_ti"]), ("RoT (prompt)", ["rot_prompt2", "rot_prompt"])]:
        c, rs = best(conds, iid)
        if not rs: continue
        med = statistics.median(x["total_tokens"] for x in rs); add = rs[0].get("memory_tokens", 0); tot = add + med
        base = base or tot
        table.append(f"| {name} | {add} | {med:.0f} | {tot:.0f} | {(tot/base-1)*100:+.0f}% | {sum(x['correct'] for x in rs)}/{len(rs)} |")
    display(Markdown("\n".join(table)))
