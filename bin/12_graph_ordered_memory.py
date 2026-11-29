# CELL G: a graph-derived, ORDERED step memory built from the model's own traces.
# What this is, precisely (do not call it graph traversal):
#   Nodes  = reasoning steps, each holding ONE verbatim sentence the model itself wrote (best of all candidates).
#   Edges  = "step A came immediately before step B" in a trace, weighted by count. They are built and PRINTED,
#            but NOT used to make the memory: the model backtracks so much that forward and backward moves are
#            almost equal, so edges cannot give the order.
#   Order  = average position where each step is FIRST mentioned in a trace (learned from the data, not by us).
#   Memory = the node that best matches the question + every node ranked before it, in that order.
#            This is a cut from one ordered list. It does NOT walk edge by edge, and it does not check that
#            consecutive nodes are connected. Call it a "graph-derived ordered memory", not a graph traversal.
# Why try it: flat findings fix accuracy but save few tokens; the raw trace saves tokens but costs 5,244 input
#   tokens. An ordered, short memory sits between the two, and its length adapts to the question.
# Built ONLY from baseline runs (no reuse conditions), so nothing circular leaks in.
# Part 1 (nodes, edges, order) needs no GPU. Part 2 runs 6 seeds per target in the prompt.
import os, re, json, shutil, statistics, itertools, torch

SEEDS, CAP = [0, 1, 2, 3, 4, 5], 12288
TARGETS = ["F7", "F1"]            # F7 = the hard one (composition). F1 = the easy one (its answer IS a node).
RUN_GPU = False                   # first run with False: check the order and the paths, THEN set True
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))

# ---------- the step vocabulary (same as Cell X2) ----------
STEPS = [
    ("N on right",     r"north pole[^.\n]{0,30}\bright\b|\bN\b[^.\n]{0,25}right (?:end|side)|right[^.\n]{0,20}north pole", False),
    ("lines leave N",  r"(?:field )?lines? (?:come out|emerge|exit|leave|point out|emanate)[^.\n]{0,40}north|out of the north", False),
    ("field at loop",  r"field[^.\n]{0,50}at the (?:loop|position of the loop)[^.\n]{0,40}\bright(?:ward)?\b(?!-hand)", True),
    ("flux decreases", r"flux[^.\n]{0,60}(?:decreas|reduc|drop|less|weaken)", False),
    ("Lenz",           r"\bLenz", False),
    ("induced right",  r"induced[^.\n]{0,60}\bright(?:ward)?\b(?!-hand)", True),
    ("force on loop",  r"force on the (?:loop|coil)[^.\n]{0,60}\bleft(?:ward)?\b"
                       r"|(?:loop|coil)[^.\n]{0,50}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}magnet", True),
    ("3rd law",        r"third law|equal and opposite", False),
    ("force on magnet",r"force on (?:the )?(?:bar )?magnet[^.\n]{0,60}\bright(?:ward)?\b"
                       r"|(?:bar )?magnet[^.\n]{0,40}(?:attracted|pulled)[^.\n]{0,40}(?:toward|towards)[^.\n]{0,20}(?:loop|coil)", True),
]
STEPNAMES = [s for s, _, _ in STEPS]
# what counts as giving the target its own answer away
ANSWER_OF = {"F7": r"force on (?:the )?(?:bar )?magnet[^.\n]{0,100}\b(?:right|left)(?:ward)?\b"
                   r"|(?:bar )?magnet[^.\n]{0,40}(?:is |gets )?(?:attracted|pulled|pushed|moves?)[^.\n]{0,40}"
                   r"(?:(?:toward|towards)[^.\n]{0,20}(?:loop|coil)|to the (?:right|left))",
             "F1": r"north pole is the right|north pole[^.\n]{0,30}right (?:end|side)"}
ANSWER_OF["F7"] += (r"|\bmagnet\b[^.\n]{0,80}\b(?:force|experienc|push|pull|attract|repel|mov)\w*[^.\n]{0,40}"
                    r"\b(?:right|left)(?:ward)?\b")
HIDE_ANSWER = {"F7": True, "F1": False}       # F1's answer is a node; we keep it and label F1 as the retrieval case
HEDGE = re.compile(r"\b(?:if|would|should|suppose|maybe|might|perhaps|seems|probably|let'?s|assume)\b", re.I)
BAD   = re.compile(r"^\s*(?:wait|hmm|but|actually|alternatively|let'?s|suppose|if\b|imagine|maybe|perhaps)\b|\?"
                   r"|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b", re.I)
LEAD  = re.compile(r"^(?:-\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+|okay,?\s+)+", re.I)
DIR   = re.compile(r"\b(?:left|right)(?:ward)?\b", re.I)
STOP  = set("the a an of to in is are and or for on at by with that this it its as be was were "
            "what which direction due what's there no not from into then so".split())

def sentences(t):
    t = re.sub(r"^\s*\d+\.\s*", "", t, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]
def clean(s):
    s = LEAD.sub("", s).strip()
    return s[0].upper() + s[1:] if s else s
def quality(s, needs_dir):
    q = len(s) / 120.0 + 3 * len(HEDGE.findall(s)) + s.count("(")
    if needs_dir and not DIR.search(s): q += 5
    return q
def words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}

# ---------- 1. build the graph from the BASELINE runs only ----------
# Each node keeps ALL candidate sentences (best first), so a target can use a clean one that does not give its answer away.
# Each node also records WHERE it first appears in each trace (0 = start, 1 = end). Backtracking creates revisits,
# not first mentions, so the average first position recovers the order of the derivation; raw edges do not.
DANGLING = re.compile(r"^(?:that|this|it|which|these|those)\b", re.I)
PLANNING = re.compile(r"^\s*(?:i|we)\s+(?:need|should|have to|must|will|want|can|recall|think)\b|\brecall\b", re.I)
LENZ_CONTENT = re.compile(r"oppos|resist|counteract", re.I)
nodes, edges = {}, {}
for q, v in fam.items():
    for run in v["runs"]:
        if not (run.get("correct") and run.get("finished")): continue
        seq = []
        for s_ in sentences(run.get("thinking", "")):
            if BAD.search(s_) or PLANNING.search(s_) or len(s_) > 240: continue
            s_ = clean(s_)
            for name, pat, nd in STEPS:
                if re.search(pat, s_, re.I):
                    n = nodes.setdefault(name, {"cands": {}, "from": set(), "count": 0, "pos": []})
                    n["cands"][s_] = (quality(s_, nd) + (4 if DANGLING.search(s_) else 0)
                                      + (8 if name == "Lenz" and not LENZ_CONTENT.search(s_) else 0))
                    n["from"].add(q); n["count"] += 1
                    if not seq or seq[-1] != name: seq.append(name)
                    break
        for a, b in zip(seq, seq[1:]):
            if a != b: edges[(a, b)] = edges.get((a, b), 0) + 1
        first = list(dict.fromkeys(seq))
        for i, name in enumerate(first):
            nodes[name]["pos"].append(i / max(len(first) - 1, 1))
for n in nodes.values():
    n["ranked"] = [t for t, _ in sorted(n["cands"].items(), key=lambda kv: kv[1])]
    n["text"] = n["ranked"][0]
print(f"=== GRAPH: {len(nodes)} nodes, {len(edges)} edges, built from the baseline runs only ===\n")
for name in STEPNAMES:
    if name in nodes:
        n = nodes[name]
        print(f"[{name:16s}] seen {n['count']:3d}x in {len(n['from'])} questions\n    {n['text']}")
print("\n--- strongest transitions (A came straight before B) ---")
for (a, b), w in sorted(edges.items(), key=lambda kv: -kv[1])[:12]:
    print(f"   {a:16s} -> {b:16s}  {w}")
json.dump({"nodes": {k: {"text": v["text"], "candidates": v["ranked"][:5], "from": sorted(v["from"]), "count": v["count"]} for k, v in nodes.items()},
           "edges": [{"from": a, "to": b, "w": w} for (a, b), w in edges.items()]},
          open(f"{OUT}/magnet_graph_8b.json", "w"), indent=1)

# ---------- 2. order the graph by where each step is FIRST introduced ----------
RANK = sorted(nodes, key=lambda a: sum(nodes[a]["pos"]) / len(nodes[a]["pos"]))
print("\n--- order learned from the traces (average position of first mention) ---\n   " + "  ->  ".join(RANK))
for a in RANK:
    print(f"   {a:16s} first mentioned at {sum(nodes[a]['pos'])/len(nodes[a]['pos']):.2f} of the way through, on average")

def text_for(name, hide, answer_pat):
    for t in nodes[name]["ranked"]:
        if not (hide and re.search(answer_pat, t, re.I)):
            return t
    return None

def path_for(target, question_text, hide, answer_pat, maxlen=9):
    """goal = node whose (non-leaking) sentence best matches the question; path = goal + every node RANKED before it.
    Note: this cuts the first-mention ranking. It does not follow edges and does not check that nodes are connected."""
    txt = {n: text_for(n, hide, answer_pat) for n in nodes}
    allowed = [n for n in RANK if txt[n]]
    qw = words(question_text)
    goal = max(allowed, key=lambda n: (len(qw & words(txt[n])) / (len(qw) or 1), RANK.index(n)))
    path = [n for n in allowed if RANK.index(n) <= RANK.index(goal)][-maxlen:]
    return path, goal, txt

def prompt_with(notes, p):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + p
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

PRE_TXT = ("A conducting loop of wire that is initially around a bar magnet is pulled away from the magnet to the right, "
           "as indicated in the figure, inducing a current in the loop.")
TAIL_TXT = "Think step by step, then give the letter of the correct answer."
def question_only(prompt):
    """match on the question line only: the shared opening sentence and the options would swamp the word overlap"""
    body = prompt.replace(PRE_TXT, "").replace(TAIL_TXT, "").strip()
    lines = [l.strip() for l in body.split("\n") if l.strip() and not re.match(r"^[A-H][.)]\s", l.strip())]
    return lines[0] if lines else body

MEM = {}
for pre in TARGETS:
    T = next(k for k in fam if k.startswith(pre))
    qtext = question_only(fam[T]["prompt"])
    print(f"\n{T}: matching on -> {qtext!r}")
    path, goal, TXT = path_for(pre, qtext, HIDE_ANSWER[pre], ANSWER_OF[pre])
    MEM[pre] = "\n".join(f"{i+1}. {TXT[n]}" for i, n in enumerate(path))
    leaks = bool(re.search(ANSWER_OF[pre], MEM[pre], re.I))
    print(f"\n=== path for {T} | goal node: '{goal}' | {len(path)} nodes, {tk(MEM[pre])} tokens"
          f"{'  <-- CONTAINS THE ANSWER (retrieval case, label it)' if leaks else ''} ===")
    print(MEM[pre])

# ---------- 3. run it ----------
if RUN_GPU:
    FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
    done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))} if os.path.exists(FILE_R) else set()
    for pre in TARGETS:
        T = next(k for k in fam if k.startswith(pre)); gold = fam[T]["gold"]
        for seed in SEEDS:
            if (T, "prompt_graphpath2", seed) in done: continue
            r = gen_img(prompt_with(MEM[pre], fam[T]["prompt"]), MAGNET_IMG, seed, CAP, "")
            r.update(target=T, cond="prompt_graphpath2", seed=seed, gold=gold, memory=MEM[pre],
                     correct=letter(r["answer"]) == gold)
            with open(FILE_R, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{T} prompt_graphpath2 seed {seed} | notes {tk(MEM[pre]):4d} | total {r['total_tokens']:6d} | "
                  f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
            torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

    rows = [json.loads(l) for l in open(FILE_R)]
    ORDER = ["none", "prompt_reusedF6_clean", "prompt_findings", "prompt_v2comp", "prompt_v2retr", "prompt_graphpath2"]
    for pre in TARGETS:
        T = next(k for k in fam if k.startswith(pre)); gold = fam[T]["gold"]
        print(f"\n=== {T} (gold {gold}) : notes in the prompt, every version ===")
        print(f"{'condition':24s} n  notes  median generated (range)   correct  letters")
        for cond in ORDER:
            rs = fam[T]["runs"] if cond == "none" else [x for x in rows if x["target"] == T and x["cond"] == cond]
            if not rs: continue
            rs = sorted(rs, key=lambda x: x["seed"]); tot = [x["total_tokens"] for x in rs]
            print(f"{cond:24s} {len(rs)}  {tk(rs[0].get('memory','')):5d}  "
                  f"{statistics.median(tot):6.0f} ({min(tot)}-{max(tot)})".ljust(62)
                  + f"{sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}      "
                  + " ".join(letter(x["answer"]) for x in rs))
    print("\nThe graph path wins if it keeps 6/6 AND drops the median toward the 1,861 the full F6 trace got.")
shutil.copytree(OUT, D, dirs_exist_ok=True)
