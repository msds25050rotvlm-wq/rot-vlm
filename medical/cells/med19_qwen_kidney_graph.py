# MED STEP 19 (Qwen3-VL-4B-Thinking): the paper's method on the kidney patient. Build a THOUGHT GRAPH from the model's own
# warm-up thinking, RETRIEVE steps with a graph walk (no hand-picking), insert them inside <think> with the trust bridge.
# Run in the SAME session as med15 (uses warm, case, paths, FINAL, wrap, gen_labeled, tk, letter, load, BOUT, MOUT, D).
#
# Same recipe as Thesis I (rot_lib.py / step5b), adapted to medical text:
#   nodes  = steps = sentences of each warm-up run's THINKING, cleaned exactly as in Thesis I (talking-to-itself, hedges,
#            "if ..." sentences, questions, set-up lines deleted; nothing rewritten) + NEW: no sentence naming a diagnosis
#   edges  = sequential (next step in the same run) + semantic ((cos+1)/2 >= 0.85 AND same "polarity words"; the medical
#            version of the Thesis I direction check: darker vs brighter, both vs one, solid vs cystic, not vs plain)
#   embed  = all-MiniLM-L6-v2 (as Thesis I; jina is tried first)
#   query  = the diagnosis question (history + question + options)
#   walks  = paper walk (A) and Walk F (beta 0.1, gamma 0.25, at most 2 steps in a row from one run, alpha 0.8, 8 steps)
#
# "Make sure the memory is correct": the graph is built only from warm-up runs whose answer was graded CORRECT against the
#   expert summary (12 of 15; drops K4 seed 2 "cystic", K5 seeds 1-2 "wedge-shaped") - the CLEAN GRAPH, like the Thesis I
#   clean-memory test. Then every retrieved step is also checked against a list of known-wrong statements and flagged.
#   Set CLEAN = False for the realistic version (all 15 runs, no answer key).
# TWO PHASES: RUN = False builds the graph and prints the walks (CPU, ~1 min). RUN = True runs Walk F, 6 seeds.
import re, json, statistics as st, numpy as np

RUN, CLEAN = False, True
COND = "graph_walkF_clean" if CLEAN else "graph_walkF_all"
TAU = 0.85
WRONG_RUNS = {("K4", 2), ("K5", 1), ("K5", 2)}        # graded wrong (see the warm-up grading)

# ---------------- embeddings (as Thesis I) ----------------
def load_embedder():
    for name in ["jinaai/jina-embeddings-v2-small-en", "sentence-transformers/all-MiniLM-L6-v2"]:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(name, trust_remote_code=True)
            return (lambda xs: np.asarray(m.encode(list(xs), normalize_embeddings=True), dtype=float)), name
        except Exception as e:
            print(f"could not load {name}: {type(e).__name__}: {str(e)[:120]}")
    raise SystemExit("no sentence embedder: run  !pip install -q sentence-transformers  and re-run")
if "embed" not in globals():
    embed, EMB_NAME = load_embedder()
print("embedder:", EMB_NAME)
nsim = lambda a, b: (float(np.dot(a, b)) + 1.0) / 2.0

# ---------------- step cleaning (Thesis I filters, unchanged) + no diagnosis names ----------------
BAD = re.compile(r"^\s*(?:wait|hmm|but wait|actually|alternatively|let'?s|let me|suppose|if\b|imagine|maybe|perhaps|okay|ok\b|so,? the answer)"
                 r"|\?|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b|\b(?:the question|we need to|i need to|i think)\b", re.I)
META = re.compile(
 r"^\s*(?:but|yeah|yep|yes|no\b|got it|okay|ok\b|alright|wait|hmm|well|oh|actually|so maybe|now,? let|let|looking at|"
 r"the problem|the question|this problem)\b"
 r"|\b(?:i|i'm|i've|i'll|my|me|we|we're|let's|let me|us)\b"
 r"|\b(?:makes sense|messed up|seems?|seemed|unlikely|probably|maybe|perhaps|might|not sure|not given|can't|cannot|"
 r"assume|would|should|need to|if)\b", re.I)
SETUP = re.compile(r"^\s*(?:determine|to find|to determine|find|identify|recall|consider|use)\b|(?:\.\.\.|…|:)\s*$", re.I)
LEAD = re.compile(r"^(?:-\s*|\*+\s*|#+\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+|but,?\s+)+", re.I)
DIAG = re.compile(r"lymphoma|pyelonephritis|infarct|metasta|neoplas|tumou?r|carcinoma|abscess|cancer|\brcc\b", re.I)
GENERIC = re.compile(r"\b(?:usually|typically|typical|in general|generally|are hypodense|are hyperdense|on ct, cysts)\b", re.I)  # textbook, not findings

def sentences(t):
    t = re.sub(r"^\s*\d+[.)]\s*", "", t or "", flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]
def clean(s):
    s = LEAD.sub("", s).strip(" *")
    return s[0].upper() + s[1:] if s else s

POL = {"darker": r"darker|hypodens|hypoechoic|lower (?:density|attenuation)", "brighter": r"brighter|hyperdens|hyperechoic|higher density",
       "both": r"\bboth\b|bilateral", "one": r"\bone kidney\b|\bonly the (?:left|right)\b|unilateral|\bsingle\b",
       "several": r"several|multiple|more than one", "solid": r"\bsolid\b", "cystic": r"cystic|fluid-filled|\bcysts?\b",
       "not": r"\bnot\b|\bno\b|\bnone\b|n't\b"}
def gkey(text):
    return frozenset(k for k, p in POL.items() if re.search(p, text, re.I))

def make_steps(run):
    cand = []
    for s in sentences(run["thinking"]):
        c = clean(s)
        if BAD.search(s) or BAD.search(c) or META.search(c) or SETUP.search(c) or DIAG.search(c) or GENERIC.search(c): continue
        if len(c) < 20 or len(c) > 300 or len(c.split()) < 5: continue
        cand.append(c)
    if not cand: return [], None
    E = embed(cand); steps, vecs = [], []
    for c, e in zip(cand, E):
        if any(nsim(e, v) >= TAU and gkey(c) == gkey(sc) for sc, v in zip(steps, vecs)): continue   # revisits dropped
        steps.append(c); vecs.append(e)
    return steps, np.stack(vecs)

# ---------------- the thought graph ----------------
runs = sorted(k for k in warm if not (CLEAN and k in WRONG_RUNS))
nodes, text, vec, src = [], {}, {}, {}
for t, key in enumerate(runs):
    steps, V = make_steps(warm[key])
    for i, s in enumerate(steps):
        n = (t, i); nodes.append(n); text[n] = s; vec[n] = V[i]; src[n] = f"{key[0]} seed {key[1]}"
seq = {(t, i): (t, i + 1) for (t, i) in nodes if (t, i + 1) in text}
sem = {n: {} for n in nodes}
for a_i, a in enumerate(nodes):
    for b in nodes[a_i + 1:]:
        w = nsim(vec[a], vec[b])
        if w >= TAU and gkey(text[a]) == gkey(text[b]):
            sem[a][b] = w; sem[b][a] = w
cross = sum(1 for a in nodes for b in sem[a] if a[0] != b[0]) // 2
print(f"graph ({'CLEAN: correct warm-up runs only' if CLEAN else 'ALL warm-up runs'}): {len(runs)} runs, {len(nodes)} steps, "
      f"{sum(len(v) for v in sem.values()) // 2} semantic edges ({cross} between different runs)")

qvec = embed([FINAL])[0]
RQ = {n: float(np.dot(qvec, vec[n])) for n in nodes}

def walk(beta=1.0, gamma=0.0, alpha=0.8, stop=TAU, lmax=8, maxrun=None):
    Ri = {n: alpha * RQ[n] + (1 - alpha) * (n[1] == 0) for n in nodes}
    T = [max(nodes, key=Ri.get)]
    while len(T) < lmax:
        cur = T[-1]
        c = [n for n in (set(sem[cur]) | ({seq[cur]} if cur in seq else set())) if n not in T]
        if maxrun:
            run = 1
            for a, b in zip(T[::-1], T[-2::-1]):
                if a[0] == b[0]: run += 1
                else: break
            if run >= maxrun: c = [n for n in c if n[0] != cur[0]] or c
        if not c: break
        s = lambda n: RQ[n] + (beta if seq.get(cur) == n else 0) - gamma * max(nsim(vec[n], vec[m]) for m in T)
        b = max(c, key=s)
        if s(b) < stop: break
        T.append(b)
    return T

# ---------------- checks on what was retrieved ----------------
KEY = {"several": POL["several"], "both kidneys": POL["both"], "darker": POL["darker"], "solid": POL["solid"],
       "not wedge": r"not wedge|no wedge|isn't wedge|aren't wedge|rounded"}
WRONG = r"brighter|hyperdens|\bonly the (?:left|right)\b|one kidney|unilateral|cystic|fluid-filled|(?<!not )wedge-shaped(?! )"
def report(name, T):
    sw = sum(a[0] != b[0] for a, b in zip(T, T[1:]))
    cov = [k for k, p in KEY.items() if any(re.search(p, text[n], re.I) for n in T)]
    bad = [n for n in T if re.search(WRONG, text[n], re.I) and not re.search(r"\bnot\b|\bno\b", text[n], re.I)]
    print(f"\n{name}: {len(T)} steps, {sw} switches between runs, covers {cov}, flagged as possibly wrong: {len(bad)}")
    for i, n in enumerate(T):
        print(f"   {i + 1}. [{src[n]}] {'(CHECK) ' if n in bad else ''}{text[n]}")
    return bad

T_A = walk()
T_F = walk(beta=0.1, gamma=0.25, stop=-9, maxrun=2)
report("Paper walk (A)", T_A)
bad_F = report("Walk F (used for the GPU runs)", T_F)

lines = []
for n in T_F:                                     # a near-copy reached by a semantic hop is not printed twice (Thesis I rule)
    if not any(nsim(vec[n], vec[m]) >= TAU and gkey(text[n]) == gkey(text[m]) for m in lines):
        lines.append(n)
MEM_G = wrap("\n".join(text[n] for n in lines))
print(f"\n================ {COND}: exactly what goes inside <think> ({tk(MEM_G)} tokens) ================\n{MEM_G}")
if bad_F:
    print("\n!! Some retrieved steps were flagged (CHECK). Read them before running; tell Claude if any is wrong.")

if not RUN:
    print("\nRUN = False: graph and walks printed only. Check the retrieved steps, then set RUN = True.")
else:
    done = {r["seed"] for r in load(MOUT) if r["cond"] == COND}
    for seed in [0, 1, 2, 3, 4, 5]:
        if seed in done:
            continue
        r = gen_labeled(FINAL, paths, seed, 8192, hint=MEM_G)
        pred = letter(r["answer"]) or letter(r["thinking"][-400:])
        rec = {"cond": COND, "seed": seed, "mem_tokens": tk(MEM_G), "pred": pred, "right": pred == case["answer"],
               "retrieved": [text[n] for n in lines], **r}
        with open(MOUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{COND} seed {seed} | {r['total_tokens']:>5} tok | pred={pred or '?'} {'right' if rec['right'] else 'WRONG'}"
              f"{'' if r['finished'] else ' | CAP HIT'}")
    rows = load(BOUT) + load(MOUT)
    print("\nSUMMARY (total = memory + generated)")
    for cond in ["none", "own_seed0", COND, "gold_findings"]:
        rs = [r for r in rows if r["cond"] == cond]
        if rs:
            g = st.median([r["total_tokens"] for r in rs]); m = rs[0]["mem_tokens"]
            print(f"{cond:>18}: right {sum(r['right'] for r in rs)}/{len(rs)} | answers {[r['pred'] or '?' for r in rs]} | "
                  f"median generated {g:,.0f} | memory {m} | total {g + m:,.0f}")
