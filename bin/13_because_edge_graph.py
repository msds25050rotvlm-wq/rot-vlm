# CELL R: a REAL step graph with edge-by-edge traversal (RoT's algorithm, adapted to one image).
# What is different from Cell G (which only cut an ordered list):
#   1. Clean sequential edges, the way RoT gets them from templates: each baseline trace is turned into the order in
#      which it FIRST mentions each step (revisits from backtracking are dropped). Consecutive steps = an edge.
#   2. "Because" edges: whenever the model itself writes one sentence linking two steps with so / therefore / thus /
#      hence / which means / because / since, that sentence becomes an edge, and the sentence is stored ON the edge.
#      These edges carry the reason, which Cell G's nodes lost (F1: a bare claim made the model think LONGER).
#   3. Traversal, edge by edge, backwards from the goal (adapted from RoT Algorithm 1; see walk() for why it is
#      breadth-first and one-way instead of RoT's single greedy path):
#        goal  = node whose sentence best matches the question (and does not give its answer away)
#        step  = from each collected node, follow EVERY strong edge back to an EARLIER step (because-edge seen >= 2x,
#                or sequential edge seen >= 3x and mostly in that direction). A single path dropped needed reasons.
#        stop  = no strong edges left, or 8 nodes (RoT's l_max = 8)
#   4. The memory prints each step WITH the sentence on the edge that led to it, so every claim carries its reason.
# Two placements, as RoT does: prompt (RoT) and inside <think> with the bridge (RoT+TI).
# Built ONLY from baseline runs. Every sentence is verbatim model output. Run first with RUN_GPU = False.
import os, re, json, shutil, statistics

SEEDS, CAP, TAU, LMAX = [0, 1, 2, 3, 4, 5], 12288, 0.3, 8
TARGETS = ["F7", "F1"]
CONDS = ["prompt_realgraph", "think_realgraph_bridge"]     # = RoT and RoT+TI. Drop the second to halve GPU time.
RUN_GPU = False                    # first run with False: check the edges and the walks, THEN set True
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
fam = json.load(open(f"{OUT}/magnet_family_8b.json"))

# ---------- step vocabulary and sentence filters (same as Cell G) ----------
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
ANSWER_OF = {"F7": r"force on (?:the )?(?:bar )?magnet[^.\n]{0,100}\b(?:right|left)(?:ward)?\b"
                   r"|(?:bar )?magnet[^.\n]{0,40}(?:is |gets )?(?:attracted|pulled|pushed|moves?)[^.\n]{0,40}"
                   r"(?:(?:toward|towards)[^.\n]{0,20}(?:loop|coil)|to the (?:right|left))"
                   r"|\bmagnet\s+(?:\w+\s+){0,3}(?:experienc|feel|is pushed|is pulled|is attracted|mov|accelerat)\w*[^.\n]{0,50}"
                   r"\b(?:right|left)(?:ward)?\b",
             "F1": r"north pole is the right|north pole[^.\n]{0,30}right (?:end|side)"}
HIDE_ANSWER = {"F7": True, "F1": False}
HEDGE    = re.compile(r"\b(?:if|would|should|suppose|maybe|might|perhaps|seems|probably|let'?s|assume)\b", re.I)
BAD      = re.compile(r"^\s*(?:wait|hmm|but|actually|alternatively|let'?s|suppose|if\b|imagine|maybe|perhaps)\b|\?"
                      r"|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b", re.I)
PLANNING = re.compile(r"^\s*(?:i|we)\s+(?:need|should|have to|must|will|want|can|recall|think)\b|\brecall\b", re.I)
LEAD     = re.compile(r"^(?:-\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+|okay,?\s+)+", re.I)
DANGLING = re.compile(r"^(?:that|this|it|which|these|those)\b", re.I)
LENZ_OK  = re.compile(r"oppos|resist|counteract", re.I)
DIR      = re.compile(r"\b(?:left|right)(?:ward)?\b", re.I)
FWD = re.compile(r"\b(?:so|therefore|thus|hence|which means|this means|meaning that|as a result|consequently)\b", re.I)
BWD = re.compile(r"\b(?:because|since)\b", re.I)
STOP = set("the a an of to in is are and or for on at by with that this it its as be was were "
           "what which direction due there no not from into then so".split())

def sentences(t):
    t = re.sub(r"^\s*\d+\.\s*", "", t, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]
def clean(s):
    s = LEAD.sub("", s).strip()
    return s[0].upper() + s[1:] if s else s
def quality(s, needs_dir=False):
    return len(s) / 120.0 + 3 * len(HEDGE.findall(s)) + s.count("(") + (5 if needs_dir and not DIR.search(s) else 0) \
           + (4 if DANGLING.search(s) else 0)
def words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}
def steps_in(s):
    """every step the sentence mentions, with where it is mentioned"""
    out = []
    for name, pat, _ in STEPS:
        m = re.search(pat, s, re.I)
        if m: out.append((m.start(), name))
    return sorted(out)

# ---------- 1. build nodes, clean sequential edges, and "because" edges ----------
node_c = {n: {} for n in STEPNAMES}          # node -> {sentence: quality}
seq = {}                                      # (a, b) -> count, from first-mention order
cause = {}                                    # (a, b) -> {sentence: quality}, a = reason, b = consequence
cause_n = {}                                  # (a, b) -> how many times the model wrote such a sentence
pos = {n: [] for n in STEPNAMES}
before = {}                                   # (a, b) -> runs where a is first mentioned before b
n_runs = 0
for q, v in fam.items():
    for run in v["runs"]:
        if not (run.get("correct") and run.get("finished")): continue
        n_runs += 1
        order = []
        for s in sentences(run.get("thinking", "")):
            if BAD.search(s) or PLANNING.search(s) or len(s) > 260: continue
            s = clean(s)
            hits = steps_in(s)
            if not hits: continue
            # node candidates: a sentence that mentions exactly one step describes that step
            if len(hits) == 1:
                name = hits[0][1]; nd = dict((a, c) for a, _, c in STEPS)[name]
                if name != "Lenz" or LENZ_OK.search(s):
                    node_c[name][s] = quality(s, nd)
            # "because" edge: two steps joined by a causal word in the model's own sentence
            if len(hits) >= 2:
                for rx, forward in [(FWD, True), (BWD, False)]:
                    m = rx.search(s)
                    if not m: continue
                    left  = [n for p, n in hits if p < m.start()]
                    right = [n for p, n in hits if p > m.end()]
                    if left and right and left[-1] != right[0]:
                        a, b = (left[-1], right[0]) if forward else (right[0], left[-1])
                        cause.setdefault((a, b), {})[s] = quality(s)
                        cause_n[(a, b)] = cause_n.get((a, b), 0) + 1
                    break
            for _, name in hits:
                if name not in order: order.append(name)
        for a, b in zip(order, order[1:]):
            seq[(a, b)] = seq.get((a, b), 0) + 1
        for i, name in enumerate(order):
            pos[name].append(i / max(len(order) - 1, 1))
        for i, a_ in enumerate(order):
            for b_ in order[i + 1:]:
                before[(a_, b_)] = before.get((a_, b_), 0) + 1

nodes = [n for n in STEPNAMES if node_c[n] or any(n in e for e in cause)]
best = lambda d: [t for t, _ in sorted(d.items(), key=lambda kv: kv[1])]
NODE_TXT = {n: best(node_c[n]) for n in nodes}
EDGE_TXT = {e: best(d) for e, d in cause.items()}
# Order: compare steps two at a time, only in runs that mention both ("does A come before B more often than after?").
# Averaging positions was biased: the last step of a SHORT trace lands at 1.0 and gets ranked too late.
wins = {n: sum(1 for m in nodes if m != n and before.get((n, m), 0) > before.get((m, n), 0)) for n in nodes}
RANK = sorted(nodes, key=lambda n: (-wins[n], sum(pos[n]) / len(pos[n]) if pos[n] else 1.0))
print("order learned from the traces (pairwise, first mentions): " + "  ->  ".join(RANK))

print(f"=== REAL GRAPH from {n_runs} correct baseline runs: {len(nodes)} nodes, "
      f"{len(seq)} sequential edges (first-mention order), {len(cause)} 'because' edges ===")
fw = sum(w for (a, b), w in seq.items() if a in RANK and b in RANK and RANK.index(a) < RANK.index(b))
bw = sum(w for (a, b), w in seq.items() if a in RANK and b in RANK and RANK.index(a) > RANK.index(b))
print(f"sequential edges after dropping revisits: {fw} forward vs {bw} backward (Cell G's raw edges were 216 vs 221)\n")
print("--- 'because' edges (the model's own sentences linking two steps), strongest first ---")
for (a, b), d in sorted(cause.items(), key=lambda kv: -cause_n[kv[0]])[:14]:
    print(f"   {a:15s} --because--> {b:15s} x{cause_n[(a, b)]:3d} | {EDGE_TXT[(a, b)][0][:110]}")

# ---------- 2. the walk ----------
def ok(t, hide, pat): return t and not (hide and re.search(pat, t, re.I))
def node_text(n, hide, pat): return next((t for t in NODE_TXT.get(n, []) if ok(t, hide, pat)), None)
def edge_text(a, b, hide, pat): return next((t for t in EDGE_TXT.get((a, b), []) if ok(t, hide, pat)), None)

MIN_CAUSE, MIN_SEQ = 2, 3      # a "because" edge must appear >= 2 times; a sequential edge >= 3 times
def walk(question, hide, pat):
    """Backward breadth-first traversal over a one-way graph.
    One-way: an edge a->b is only followed if a comes BEFORE b in the learned (first-mention) order, so the
    backtracking edges (induced -> N, field -> N, ...) are never walked.
    Breadth-first: a step can have several reasons (the induced field follows from the flux drop AND Lenz AND the
    field at the loop), so we collect ALL strong parents, not just one path. Stops at LMAX nodes."""
    qw = words(question)
    rq = lambda n: len(qw & words(node_text(n, hide, pat) or "")) / (len(qw) or 1)
    allowed = [n for n in nodes if node_text(n, hide, pat) or any(edge_text(a, b, hide, pat) for (a, b) in cause if n in (a, b))]
    goal = max(allowed, key=lambda n: (rq(n), RANK.index(n)))
    def parents(b):
        out = []
        for a in allowed:
            if RANK.index(a) >= RANK.index(b): continue                          # one-way: only earlier steps
            c = cause_n.get((a, b), 0) if edge_text(a, b, hide, pat) else 0
            sq, back = seq.get((a, b), 0), seq.get((b, a), 0)
            if c >= MIN_CAUSE or (sq >= MIN_SEQ and sq > back):
                out.append((c * 2 + sq, a, c, sq))                               # strongest reasons first
        return sorted(out, reverse=True)
    keep, queue, log = [goal], [goal], []
    while queue and len(keep) < LMAX:
        b = queue.pop(0)
        for score, a, c, sq in parents(b):
            if a in keep: continue
            if len(keep) >= LMAX: log.append(f"stop: reached {LMAX} nodes"); break
            keep.append(a); queue.append(a)
            log.append(f"{a} -> {b}   (because-sentence {c}x, sequential {sq}x)")
    if not log: log.append(f"no earlier step links into {goal}: it is a starting step")
    path = sorted(keep, key=RANK.index)                                          # emit in reasoning order
    return path, goal, log

def render(path, hide, pat):
    lines, used_reason = [], set()
    for n in path:
        earlier = [m for m in path if RANK.index(m) < RANK.index(n) and edge_text(m, n, hide, pat)
                   and cause_n.get((m, n), 0) >= MIN_CAUSE]
        if earlier:
            m = max(earlier, key=lambda m: cause_n[(m, n)])
            t = edge_text(m, n, hide, pat); used_reason.add(n)
        else:
            t = node_text(n, hide, pat)
        if t and t not in lines: lines.append(t)
    g = path[-1] if path else None
    if g and g not in used_reason:            # the goal must not be a bare claim (F1: a bare claim made the model
        sup = [(cause_n[(x, y)], edge_text(x, y, hide, pat)) for (x, y) in cause      # think LONGER than no notes)
               if g in (x, y) and cause_n[(x, y)] >= MIN_CAUSE and RANK.index(x) < RANK.index(y)]
        sup = [t for c, t in sorted(sup, reverse=True) if t and t not in lines]
        if sup: lines.append(sup[0])
    norm = lambda t: re.sub(r"[^a-z ]", "", t.lower()).strip()
    lines = [t for t in lines if not any(t is not u and norm(t) in norm(u) for u in lines)]   # drop repeats
    return "\n".join(f"{i+1}. {t}" for i, t in enumerate(lines))

PRE_TXT = ("A conducting loop of wire that is initially around a bar magnet is pulled away from the magnet to the right, "
           "as indicated in the figure, inducing a current in the loop.")
TAIL_TXT = "Think step by step, then give the letter of the correct answer."
def question_only(prompt):
    body = prompt.replace(PRE_TXT, "").replace(TAIL_TXT, "").strip()
    lines = [l.strip() for l in body.split("\n") if l.strip() and not re.match(r"^[A-H][.)]\s", l.strip())]
    return lines[0] if lines else body

MEM = {}
for pre in TARGETS:
    T = next(k for k in fam if k.startswith(pre))
    qtext = question_only(fam[T]["prompt"])
    path, goal, log = walk(qtext, HIDE_ANSWER[pre], ANSWER_OF[pre])
    MEM[pre] = render(path, HIDE_ANSWER[pre], ANSWER_OF[pre])
    leaks = bool(re.search(ANSWER_OF[pre], MEM[pre], re.I))
    print(f"\n=== {T} | question: {qtext!r}")
    print(f"    goal node: {goal} | {len(path)} steps collected, in reasoning order: " + "  ->  ".join(path))
    for l in log: print("      " + l)
    print(f"    memory: {tk(MEM[pre])} tokens{'   <-- CONTAINS THE ANSWER (retrieval case)' if leaks else ''}")
    print("    " + MEM[pre].replace("\n", "\n    "))

# ---------- 3. run both placements ----------
def prompt_with(notes, p): return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + p
def think_bridge(notes):
    return (notes + "\n\nThat was my reasoning on other questions about this same figure. "
            "This question is different, so I can reuse those facts but must answer this question on its own. First,")
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

FILE_R = f"{OUT}/magnet_reuse_F4_8b.jsonl"
if RUN_GPU:
    import torch
    done = {(r["target"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_R))} if os.path.exists(FILE_R) else set()
    for pre in TARGETS:
        T = next(k for k in fam if k.startswith(pre)); gold = fam[T]["gold"]
        for cond in CONDS:
            for seed in SEEDS:
                if (T, cond, seed) in done: continue
                prompt, hint = (prompt_with(MEM[pre], fam[T]["prompt"]), "") if cond.startswith("prompt") \
                               else (fam[T]["prompt"], think_bridge(MEM[pre]))
                r = gen_img(prompt, MAGNET_IMG, seed, CAP, hint)
                r.update(target=T, cond=cond, seed=seed, gold=gold, memory=MEM[pre], correct=letter(r["answer"]) == gold)
                with open(FILE_R, "a") as f: f.write(json.dumps(r) + "\n")
                print(f"{T} {cond:24s} seed {seed} | notes {tk(MEM[pre]):4d} | generated {r['total_tokens']:6d} | "
                      f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
                torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

# ---------- 4. summary with TOTAL tokens (notes read + tokens written) ----------
if os.path.exists(FILE_R):
    rows = [json.loads(l) for l in open(FILE_R)]
    ORDER = ["none", "prompt_findings", "prompt_v2comp", "prompt_graphpath2", "prompt_realgraph",
             "think_findings_bridge", "think_v2comp_bridge", "think_realgraph_bridge", "prompt_reusedF6_clean"]
    for pre in TARGETS:
        T = next(k for k in fam if k.startswith(pre)); gold = fam[T]["gold"]
        print(f"\n=== {T} (gold {gold}) ===")
        print(f"{'condition':24s} n  notes  median written (range)    TOTAL  vs none  correct")
        base = None
        for cond in ORDER:
            rs = (fam[T]["runs"] + [x for x in rows if x["target"] == T and x["cond"] == "none"]) if cond == "none" \
                 else [x for x in rows if x["target"] == T and x["cond"] == cond]
            if not rs: continue
            g = [x["total_tokens"] for x in rs]; med = statistics.median(g)
            nt = 5244 if cond == "prompt_reusedF6_clean" else tk(rs[0].get("memory", ""))
            tot = nt + med; base = base or tot
            print(f"{cond:24s} {len(rs)}  {nt:5d}  {med:6.0f} ({min(g)}-{max(g)})".ljust(56)
                  + f"{tot:6.0f}  {(tot/base-1)*100:+5.0f}%   {sum(letter(x['answer']) == gold for x in rs)}/{len(rs)}")
shutil.copytree(OUT, D, dirs_exist_ok=True)
