# CELL ROT: Retrieval-of-Thought (Ahmed et al., ICLR 2026), implemented as written in the paper, on the Cell M2 images.
#
# Paper (Sec. 4.1-4.4, App. C, App. E examples)                  | here
# ---------------------------------------------------------------|----------------------------------------------------
# templates = ordered reasoning steps (ReasonFlux-V2)             | the model's own thinking on the 3 warm-up questions
#                                                                 | per image, split into sentences [ADAPTATION A]
# nodes V = (t, i), one per step of each template                 | same
# sequential edges (t,i)->(t,i+1), weight 1                       | same
# semantic edges: normalised similarity (cos+1)/2 >= tau = 0.85,  | same (tau = 0.85, both directions, weight = sim)
#   between distinct nodes, inserted in BOTH directions           |
# embeddings: jina-embeddings-v2-small-en, L2-normalised          | same; falls back to all-MiniLM-L6-v2, then TF-IDF
# metadata / knowledge-tag filtering of candidate nodes           | skipped: one image, one topic [ADAPTATION B]
# start: R_init = 0.8 * R_Q + 0.2 * R_S, R_Q = cos(query, node),  | same
#   R_S = 1 if the node is step 0 of its template                 |
# walk: from the current node, score every unvisited neighbour    | same
#   R = R_Q + R_F, R_F = 1 if it is the sequential next step      |
# stop: max R < tau, or template length >= 8, or no candidates    | same
# RoT prompt / RoT+TI think-prefill: exact wording of App. E       | same wording, verbatim
#
# ADAPTATION A: RoT's templates are clean, written step lists; raw thinking is not. So before a sentence becomes a step:
#   - sentences that talk to itself, doubt, hedge or restate the problem are deleted ("I messed up that part",
#     "But that seems unlikely", "Yeah, that makes sense", "The problem is about ...", "let me ...")
#   - inside each trace, a sentence that repeats an earlier step (normalised similarity >= tau) is deleted (backtracking)
#   Nothing is rewritten. Wrong but confident statements from a confused warm-up run CAN still get through; the same
#   was true for the notes in Cell M2, so the comparison stays fair, but say so in the write-up.
# ADAPTATION C (rendering only): a hop along a semantic edge lands on a near-copy of the step just added; that copy
#   stays in the walk (it is how RoT moves into another template) but its sentence is not printed twice.
# Run with RUN_GPU = False first: prints each image's graph and the walk, step by step, in about a minute.
import os, re, json, shutil, statistics
import numpy as np

TAU, ALPHA, LMAX = 0.85, 0.8, 8
SEEDS, CAP = [0, 1, 2, 3], 12288
CONDS = ["rot_ti2", "rot_prompt2"]        # RoT+TI and RoT with the grounding check. Remove one to halve the GPU time.
RUN_GPU = False
ONLY_IMAGES = None   # e.g. ["validation_Physics_2", "validation_Physics_3"] to run only images whose template changed

# ---------------------------------------------------------------- embeddings
def load_embedder(fallback_corpus):
    for name in ["jinaai/jina-embeddings-v2-small-en", "sentence-transformers/all-MiniLM-L6-v2"]:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(name, trust_remote_code=True)
            return (lambda xs: np.asarray(m.encode(list(xs), normalize_embeddings=True), dtype=float)), name
        except Exception as e:
            print(f"could not load {name}: {type(e).__name__}: {str(e)[:150]}")
            continue
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(fallback_corpus)
    def emb(xs):
        X = tf.transform(list(xs)).toarray(); n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
        return X / n
    return emb, "TF-IDF fallback (tau is not calibrated for it: do not use these results)"

def nsim(a, b):
    """the paper's normalised similarity: (cos + 1) / 2, in [0, 1]"""
    return (float(np.dot(a, b)) + 1.0) / 2.0

# ADAPTATION D (grounding check): sentence embeddings barely see direction words or numbers. In the de-duplication check
#   "the field points to the RIGHT" scored 0.93 against "the field points to the LEFT", and the correct sentence was
#   deleted as a "repeat". So two steps only count as the same step if the embeddings agree AND they state the same
#   directions, numbers and changes. Applied to the within-trace de-duplication and to RoT's semantic edges.
_NORM = [(r"right[- ]hand", " "), (r"counter[- ]?clockwise|anti[- ]?clockwise", " ccw "), (r"\bclockwise\b", " cw "),
         (r"into (?:the )?(?:page|plane|screen)", " into "), (r"out of (?:the )?(?:page|plane|screen)", " outof "),
         (r"\bright(?:ward)?s?\b", " right "), (r"\bleft(?:ward)?s?\b", " left "),
         (r"\b(?:up(?:ward)?s?|toward(?:s)? the top)\b", " up "), (r"\b(?:down(?:ward)?s?|toward(?:s)? the bottom)\b", " down "),
         (r"\b(?:decreas|reduc|weaken|drop)\w*", " dec "), (r"\bincreas\w*", " inc "),
         (r"\battract\w*", " attract "), (r"\b(?:repel|repuls)\w*", " repel "),
         (r"([+-])\s?([xyz])\b", r" \1\2 ")]
_KEYTOK = {"right", "left", "up", "down", "cw", "ccw", "into", "outof", "dec", "inc", "attract", "repel",
           "+x", "-x", "+y", "-y", "+z", "-z"}
def gkey(text):
    t = text.lower()
    for pat, rep in _NORM: t = re.sub(pat, rep, t)
    toks = {w for w in re.findall(r"[+-][xyz]|[a-z]+", t) if w in _KEYTOK}
    nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    return frozenset(toks | nums)
def same_step(ta, va, tb, vb, tau=TAU):
    return nsim(va, vb) >= tau and gkey(ta) == gkey(tb)

# ---------------------------------------------------------------- templates from traces
BAD = re.compile(r"^\s*(?:wait|hmm|but wait|actually|alternatively|let'?s|let me|suppose|if\b|imagine|maybe|perhaps|okay|ok\b|so,? the answer)"
                 r"|\?|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b|\b(?:the question|we need to|i need to|i think)\b", re.I)
# sentences that are not reasoning statements: talking to itself, doubting, or restating the problem (deleted, never rewritten)
META = re.compile(
 r"^\s*(?:but|yeah|yep|yes|no\b|got it|okay|ok\b|alright|wait|hmm|well|oh|actually|so maybe|now,? let|let|looking at|"
 r"from the (?:image|diagram|figure)|in the (?:image|diagram|figure)|the problem|the question|this problem|there'?s|there is|there are)\b"
 r"|\b(?:i|i'm|i've|i'll|my|me|we|we're|let's|let me|us)\b"
 r"|\b(?:makes sense|messed up|seems?|seemed|unlikely|probably|maybe|perhaps|might|not sure|not given|can't|cannot|"
 r"doesn't directly|that's not right|that's right|right\?|correct\?)\b", re.I)
LEAD = re.compile(r"^(?:-\s*|\*+\s*|#+\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+)+", re.I)

def sentences(t):
    t = re.sub(r"^\s*\d+[.)]\s*", "", t or "", flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]

def clean(s):
    s = LEAD.sub("", s).strip(" *")
    return s[0].upper() + s[1:] if s else s

SETUP = re.compile(r"^\s*(?:determine|to find|to determine|find|identify|recall|consider|use)\b|(?:\.\.\.|…|:)\s*$|\bwould be\s*\.?$", re.I)

def make_templates(traces, embed, tau=TAU):
    """each trace -> ordered list of steps; a step that repeats an earlier step of the same trace is dropped (ADAPTATION A)"""
    out = []
    for th in traces:
        cand = []
        for s in sentences(th):
            c = clean(s)
            if BAD.search(s) or BAD.search(c) or META.search(c) or SETUP.search(c) or len(c) < 20 or len(c) > 300 or len(c.split()) < 4: continue
            cand.append(c)
        if not cand: continue
        E = embed(cand); steps, vecs = [], []
        for c, e in zip(cand, E):
            if any(same_step(c, e, sc, v, tau) for sc, v in zip(steps, vecs)): continue   # revisit of an earlier step
            steps.append(c); vecs.append(e)
        if steps: out.append((steps, np.stack(vecs)))
    return out

# ---------------------------------------------------------------- thought graph (Sec. 4.1-4.2)
def build_graph(templates, tau=TAU):
    nodes, text, vec, step0 = [], {}, {}, {}
    for t, (steps, V) in enumerate(templates):
        for i, (s, v) in enumerate(zip(steps, V)):
            nodes.append((t, i)); text[(t, i)] = s; vec[(t, i)] = v; step0[(t, i)] = (i == 0)
    seq = {(t, i): (t, i + 1) for (t, i) in nodes if (t, i + 1) in text}           # sequential, weight 1
    sem = {n: {} for n in nodes}                                                     # semantic, weight = sim
    for a_i, a in enumerate(nodes):
        for b in nodes[a_i + 1:]:
            w = nsim(vec[a], vec[b])
            if w >= tau and gkey(text[a]) == gkey(text[b]):                              # ADAPTATION D
                sem[a][b] = w; sem[b][a] = w                                         # both directions
    return dict(nodes=nodes, text=text, vec=vec, step0=step0, seq=seq, sem=sem)

# ---------------------------------------------------------------- retrieval and traversal (Sec. 4.3-4.4)
def retrieve(G, qvec, alpha=ALPHA, tau=TAU, lmax=LMAX):
    RQ = {n: float(np.dot(qvec, G["vec"][n])) for n in G["nodes"]}                 # cosine(query, node)
    R_init = {n: alpha * RQ[n] + (1 - alpha) * (1.0 if G["step0"][n] else 0.0) for n in G["nodes"]}
    v0 = max(G["nodes"], key=lambda n: R_init[n])
    T, log = [v0], [f"start {v0}: R_init = {R_init[v0]:.3f} (R_Q {RQ[v0]:.3f}, step-0 {G['step0'][v0]})"]
    while True:
        if len(T) >= lmax: log.append(f"stop: template length {len(T)} >= {lmax}"); break
        cur = T[-1]
        nbrs = set(G["sem"][cur]) | ({G["seq"][cur]} if cur in G["seq"] else set())
        cands = [n for n in nbrs if n not in T]
        if not cands: log.append("stop: no candidate neighbours"); break
        R = {n: RQ[n] + (1.0 if G["seq"].get(cur) == n else 0.0) for n in cands}
        best = max(cands, key=lambda n: R[n])
        if R[best] < tau: log.append(f"stop: max R = {R[best]:.3f} < {tau}"); break
        kind = "sequential" if G["seq"].get(cur) == best else f"semantic (sim {G['sem'][cur][best]:.3f})"
        log.append(f"{cur} -> {best}: R = {R[best]:.3f} via {kind}")
        T.append(best)
    return T, log

def render(G, T, tau=TAU):
    """Step k: <sentence>. A node reached by a semantic hop that repeats a printed step is not printed twice (ADAPTATION C)"""
    lines, vecs = [], []
    for n in T:
        if any(same_step(G["text"][n], G["vec"][n], t, v, tau) for t, v in zip(lines, vecs)): continue
        lines.append(G["text"][n]); vecs.append(G["vec"][n])
    return " ".join(f"Step {k+1}: {s}" for k, s in enumerate(lines)), len(lines)

# ---------------------------------------------------------------- the paper's prompts (App. E), verbatim
ROT_HEAD = ("You are given a template to solve the problem. Use the given steps if applicable otherwise use them to guide "
            "your reasoning and present the solution steps logically to solve this problem:")
def rot_prompt(template, problem): return f"{ROT_HEAD} {template} Problem: {problem}"
def rot_ti(template, problem):
    user = f"{ROT_HEAD}\nProblem: {problem}"
    hint = ("I need to follow the given steps to guide me in reasoning to solve the problem. I will follow each step and "
            "modify the steps to make them match the problem and then solve the problem accordingly. The template is. "
            f"{template} Strictly following the given steps for guidance, I will now solve the problem starting from the "
            "step 1. Using step 1")
    return user, hint

def strict_letter(a):
    a = a or ""
    for pat in [r"\\boxed\{\s*\(?([A-H])\)?\s*\}", r"(?:final answer|answer)\s*\**\s*(?:is|:)?\s*\**\s*\(?([A-H])\)?(?![a-z])",
                r"\*\*\s*\(?([A-H])\)?[.)]?\s*\*\*", r"(?:option|choice)\s+\(?([A-H])\)?(?![a-z])"]:
        m = re.findall(pat, a, re.I)
        if m: return m[-1].upper()
    c = [m for m in re.finditer(r"\b([A-H])\b", a) if not (m.group(1) == "A" and re.match(r"\s+[a-z]", a[m.end():m.end() + 2]))]
    return c[-1].group(1) if c else "?"

# ================================================================ run (only when executed as the Colab cell)
if "OUT" in globals():
    if "tk" not in globals():
        tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
    setup = json.load(open(f"{OUT}/multi_setup_8b.json")); FILE_M = f"{OUT}/multi_8b.jsonl"
    embed, EMB = load_embedder([d["thinking"] for s in setup.values() for d in s["donors"]] + [s["question"] for s in setup.values()])
    print("embedding model:", EMB)
    PLAN = {}
    for iid, s in setup.items():
        traces = [d["thinking"] for d in s["donors"] if d.get("finished") and d.get("thinking")]
        print(f"\n{'=' * 100}\n{iid} | gold {s['gold']} | {s['question'][:100]}")
        tpls = make_templates(traces, embed)
        if not tpls: print("   skipped: no usable donor trace"); continue
        G = build_graph(tpls)
        n_sem = sum(len(v) for v in G["sem"].values())
        print(f"   {len(tpls)} templates, {len(G['nodes'])} nodes, {len(G['seq'])} sequential edges, "
              f"{n_sem} semantic edges (counting both directions), mean semantic degree {n_sem / len(G['nodes']):.2f} "
              f"(the paper's graph had about 3-4 at tau 0.85)")
        T, log = retrieve(G, embed([s["question"]])[0])
        for l in log: print("     " + l)
        tmpl, k = render(G, T)
        PLAN[iid] = tmpl
        print(f"   template: {len(T)} nodes, {k} printed steps, {tk(tmpl)} tokens\n   {tmpl}")

    if RUN_GPU:
        import torch
        done = {(r["img"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_M))} if os.path.exists(FILE_M) else set()
        for iid, tmpl in PLAN.items():
            if ONLY_IMAGES and iid not in ONLY_IMAGES: continue
            s = setup[iid]
            for cond in CONDS:
                if cond.startswith("rot_prompt"): prompt, hint = rot_prompt(tmpl, s["prompt"]), ""
                else: prompt, hint = rot_ti(tmpl, s["prompt"])
                added = tk(prompt) - tk(s["prompt"]) + (tk(hint) if hint else 0)      # everything RoT adds to the input
                for seed in SEEDS:
                    if (iid, cond, seed) in done: continue
                    r = gen_img(prompt, s["img"], seed, CAP, hint)
                    r.update(img=iid, cond=cond, seed=seed, gold=s["gold"], memory=tmpl, memory_tokens=added,
                             correct=bool(r["finished"]) and strict_letter(r["answer"]) == s["gold"])
                    with open(FILE_M, "a") as f: f.write(json.dumps(r) + "\n")
                    print(f"{iid} {cond:10s} seed {seed} | added input {added:4d} | generated {r['total_tokens']:6d} | "
                          f"answer {strict_letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
                    torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

    if os.path.exists(FILE_M):
        rows = [json.loads(l) for l in open(FILE_M)]
        print(f"\n{'image':24s} {'condition':12s} n  added  median written   TOTAL  vs none  correct")
        for iid, s in setup.items():
            base = None
            for cond in ["none", "notes_short", "notes_full", "rot_ti", "rot_prompt"] + [c for c in CONDS if c not in ("rot_ti", "rot_prompt")]:
                rs = [x for x in rows if x["img"] == iid and x["cond"] == cond]
                if not rs: continue
                med = statistics.median(x["total_tokens"] for x in rs); nt = rs[0].get("memory_tokens", 0); tot = nt + med
                base = base or tot
                ok = sum(bool(x.get("finished", True)) and strict_letter(x.get("answer", "")) == s["gold"] for x in rs)
                print(f"{iid:24s} {cond:12s} {len(rs)}  {nt:5d}  {med:8.0f}    {tot:7.0f}  {(tot/base-1)*100:+5.0f}%   {ok}/{len(rs)}")
            print()
        print("TOTAL = added input + tokens written. 'added' for RoT includes the paper's instruction text, not only the template.")
    shutil.copytree(OUT, D, dirs_exist_ok=True)
