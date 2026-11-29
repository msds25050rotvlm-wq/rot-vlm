# CELL MG: the real step graph (Cell R) on the Cell M2 images. Steps are FOUND automatically, not hand-written.
# Why: Cell R's nine step patterns were written by hand for the magnet and cannot move to a light ray or an orbit.
#      Here, as in RoT, sentences are grouped by meaning with an embedding model, and each group becomes a step.
# Per image (from multi_setup_8b.json, built by Cell M / M2):
#   source  = the model's thinking on the 3 warm-up (donor) questions it wrote itself. Never the test question's runs.
#   nodes   = groups of sentences that say the same thing (cosine similarity, average linkage); a group must appear
#             at least twice. Node sentence = the cleanest member, verbatim.
#   order   = pairwise first-mention order across the donor traces ("does A come before B more often than after?")
#   edges   = sequential (consecutive first mentions) + "because" (the model's own "X, so Y" / "Y because X" sentence,
#             each half matched to its nearest step; the full sentence is stored on the edge)
#   walk    = goal = step most similar to the test question; then backward breadth-first, one-way (earlier steps only),
#             following every strong edge; at most 8 steps. Each step is written with the "because" sentence that led
#             to it; the goal always brings a reason.
#   test    = notes in the prompt, 4 seeds, same wording as Cell M2. Compared with none / notes_short / notes_full there.
# Run with RUN_GPU = False first: it prints each image's steps, edges and notes in seconds.
import os, re, json, shutil, statistics
import numpy as np

SEEDS, CAP, LMAX = [0, 1, 2, 3], 12288, 8
SIM_GROUP, SIM_HALF = 0.70, 0.55     # same step if cosine >= 0.70; a clause belongs to a step if cosine >= 0.55
MIN_GROUP = 2                        # a step must be written >= 2 times
# a sequential edge must appear >= MIN_SEQ times; with only 3 donor traces per image, once is all we can ask for.
# The one-way rule (only walk to EARLIER steps) already removes the backtracking edges.
CONDS = ["prompt_graph"]             # add "think_graph_bridge" to also test inside <think>
RUN_GPU = False
if "tk" not in globals():
    tk = lambda s: len(processor8.tokenizer(s, add_special_tokens=False)["input_ids"])
setup = json.load(open(f"{OUT}/multi_setup_8b.json"))
FILE_M = f"{OUT}/multi_8b.jsonl"

# ---------- embedding model (falls back to TF-IDF word vectors if it cannot load) ----------
try:
    from sentence_transformers import SentenceTransformer
    _emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    def embed(texts): return np.asarray(_emb.encode(list(texts), normalize_embeddings=True))
    EMB_NAME = "all-MiniLM-L6-v2"
except Exception as e:
    from sklearn.feature_extraction.text import TfidfVectorizer
    _all_text = [d["thinking"] for s in setup.values() for d in s["donors"]] + [s["question"] for s in setup.values()]
    _tf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1).fit(_all_text)
    def embed(texts):
        X = _tf.transform(list(texts)).toarray(); n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
        return X / n
    EMB_NAME = f"TF-IDF fallback ({type(e).__name__})"
    SIM_GROUP, SIM_HALF = 0.45, 0.30
print("sentence grouping with:", EMB_NAME)

HEDGE    = re.compile(r"\b(?:if|would|should|suppose|maybe|might|perhaps|seems|probably|let'?s|assume)\b", re.I)
BAD      = re.compile(r"^\s*(?:wait|hmm|but|actually|alternatively|let'?s|suppose|if\b|imagine|maybe|perhaps|okay|ok|so,? the answer)\b"
                      r"|\?|\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b|\b(?:the question|we need to|let me|i need|i think)\b", re.I)
LEAD     = re.compile(r"^(?:-\s*|\*+\s*|so,?\s+|therefore,?\s+|thus,?\s+|hence,?\s+|then,?\s+|now,?\s+|first,?\s+)+", re.I)
DANGLING = re.compile(r"^(?:that|this|it|which|these|those)\b", re.I)
FWD = re.compile(r"\b(?:so|therefore|thus|hence|which means|this means|meaning that|as a result|consequently)\b", re.I)
BWD = re.compile(r"\b(?:because|since)\b", re.I)

def sentences(t):
    t = re.sub(r"^\s*\d+[.)]\s*", "", t, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!])\s+|\n+", t) if s.strip()]
def clean(s):
    s = LEAD.sub("", s).strip(" *")
    return s[0].upper() + s[1:] if s else s
def quality(s):
    return len(s) / 120.0 + 3 * len(HEDGE.findall(s)) + s.count("(") + (4 if DANGLING.search(s) else 0)

def build_graph(traces):
    # 1. collect clean sentences, remembering which trace and position they came from
    sents, where = [], []
    for ti, th in enumerate(traces):
        for s in sentences(th):
            c = clean(s)
            if BAD.search(s) or BAD.search(c) or len(c) < 20 or len(c) > 260 or len(c.split()) < 4: continue
            sents.append(c); where.append(ti)
    if len(sents) < 4: return None
    E = embed(sents)
    # 2. group sentences by meaning (average linkage on cosine distance)
    from sklearn.cluster import AgglomerativeClustering
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=1 - SIM_GROUP,
                                  metric="cosine", linkage="average").fit_predict(E)
    groups = {}
    for i, g in enumerate(lab): groups.setdefault(g, []).append(i)
    groups = {g: m for g, m in groups.items() if len(m) >= MIN_GROUP}
    if not groups: return None
    gid = {g: k for k, g in enumerate(sorted(groups))}
    cent = {gid[g]: E[m].mean(0) / (np.linalg.norm(E[m].mean(0)) or 1) for g, m in groups.items()}
    node_txt = {gid[g]: sorted({sents[i] for i in m}, key=quality) for g, m in groups.items()}
    member = {i: gid[lab[i]] for i in range(len(sents)) if lab[i] in groups}
    # 3. first-mention order per trace, sequential edges, pairwise order
    seq, before, pos = {}, {}, {k: [] for k in cent}
    for ti in range(len(traces)):
        order = []
        for i in range(len(sents)):
            if where[i] == ti and i in member and member[i] not in order: order.append(member[i])
        for a, b in zip(order, order[1:]): seq[(a, b)] = seq.get((a, b), 0) + 1
        for j, a in enumerate(order):
            pos[a].append(j / max(len(order) - 1, 1))
            for b in order[j + 1:]: before[(a, b)] = before.get((a, b), 0) + 1
    ks = list(cent)
    wins = {a: sum(1 for b in ks if b != a and before.get((a, b), 0) > before.get((b, a), 0)) for a in ks}
    rank = sorted(ks, key=lambda a: (-wins[a], np.mean(pos[a]) if pos[a] else 1.0))
    # 4. "because" edges: split the sentence at the connective, match each half to its nearest step
    cause, cause_n = {}, {}
    C = np.stack([cent[k] for k in ks])
    for s in sents:
        for rx, forward in [(FWD, True), (BWD, False)]:
            m = rx.search(s)
            if not m or m.start() < 10 or len(s) - m.end() < 10: continue
            L, R = embed([s[:m.start()], s[m.end():]])
            sl, sr = C @ L, C @ R
            a, b = ks[int(sl.argmax())], ks[int(sr.argmax())]
            if sl.max() >= SIM_HALF and sr.max() >= SIM_HALF and a != b:
                a, b = (a, b) if forward else (b, a)
                cause.setdefault((a, b), set()).add(s); cause_n[(a, b)] = cause_n.get((a, b), 0) + 1
            break
    return dict(min_seq=1 if len(traces) <= 3 else 2, cent=cent, node_txt=node_txt, rank=rank, seq=seq, cause={e: sorted(v, key=quality) for e, v in cause.items()},
                cause_n=cause_n, n_sent=len(sents))

def walk_and_render(G, question):
    rank, seq, cause, cause_n = G["rank"], G["seq"], G["cause"], G["cause_n"]
    q = embed([question])[0]
    goal = max(rank, key=lambda k: float(G["cent"][k] @ q))
    def parents(b):
        out = []
        for a in rank:
            if rank.index(a) >= rank.index(b): continue                      # one-way: earlier steps only
            c, sq, back = cause_n.get((a, b), 0), seq.get((a, b), 0), seq.get((b, a), 0)
            if c >= 1 or (sq >= G["min_seq"] and sq > back): out.append((2 * c + sq, a))
        return sorted(out, reverse=True)
    keep, queue = [goal], [goal]
    while queue and len(keep) < LMAX:
        b = queue.pop(0)
        for _, a in parents(b):
            if a not in keep and len(keep) < LMAX: keep.append(a); queue.append(a)
    path = sorted(keep, key=rank.index)
    lines, reasoned = [], set()
    for n in path:
        earlier = [m for m in path if rank.index(m) < rank.index(n) and (m, n) in cause]
        if earlier:
            m = max(earlier, key=lambda m: cause_n[(m, n)]); t = cause[(m, n)][0]; reasoned.add(n)
        else:
            t = G["node_txt"][n][0]
        if t not in lines: lines.append(t)
    if goal not in reasoned:                                                  # never leave the goal as a bare claim
        sup = sorted([(cause_n[e], cause[e][0]) for e in cause if goal in e and rank.index(e[0]) < rank.index(e[1])],
                     reverse=True)
        sup = [t for _, t in sup if t not in lines]
        if sup: lines.append(sup[0])
    norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower())
    lines = [t for t in lines if not any(t is not u and norm(t) in norm(u) for u in lines)]
    return path, goal, "\n".join(f"{i+1}. {t}" for i, t in enumerate(lines))

def prompt_with(notes, p): return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + p
def think_bridge(notes):
    return (notes + "\n\nThat was my reasoning on other questions about this same figure. "
            "This question is different, so I can reuse those facts but must answer this question on its own. First,")
def letter(a):
    m = re.findall(r"\b([A-H])\b", a); return m[-1] if m else "?"

# ---------- build and print every image's graph ----------
MEM = {}
for iid, s in setup.items():
    traces = [d["thinking"] for d in s["donors"] if d.get("finished") and d.get("thinking")]
    print(f"\n{'=' * 100}\n{iid} | gold {s['gold']} | {s['question'][:100]}")
    G = build_graph(traces) if traces else None
    if not G:
        print("   skipped: not enough clean sentences in the donor traces"); continue
    path, goal, notes = walk_and_render(G, s["question"])
    MEM[iid] = notes
    print(f"   {len(traces)} donor traces -> {G['n_sent']} clean sentences -> {len(G['rank'])} steps, "
          f"{len(G['seq'])} sequential edges, {len(G['cause'])} 'because' edges")
    for k in G["rank"]:
        print(f"     step {k:2d}: {G['node_txt'][k][0][:110]}")
    for (a, b), v in sorted(G["cause"].items(), key=lambda kv: -G["cause_n"][kv[0]])[:5]:
        print(f"     because {a}->{b} x{G['cause_n'][(a, b)]}: {v[0][:100]}")
    print(f"   goal step: {goal} | walk keeps {len(path)} steps: {path} | notes {tk(notes)} tokens")
    print("   " + notes.replace("\n", "\n   "))

# ---------- run ----------
if RUN_GPU:
    import torch
    done = {(r["img"], r["cond"], r["seed"]) for r in map(json.loads, open(FILE_M))} if os.path.exists(FILE_M) else set()
    for iid, notes in MEM.items():
        s = setup[iid]
        for cond in CONDS:
            for seed in SEEDS:
                if (iid, cond, seed) in done: continue
                prompt, hint = (prompt_with(notes, s["prompt"]), "") if cond.startswith("prompt") else (s["prompt"], think_bridge(notes))
                r = gen_img(prompt, s["img"], seed, CAP, hint)
                r.update(img=iid, cond=cond, seed=seed, gold=s["gold"], memory=notes, memory_tokens=tk(notes),
                         correct=letter(r["answer"]) == s["gold"])
                with open(FILE_M, "a") as f: f.write(json.dumps(r) + "\n")
                print(f"{iid} {cond:18s} seed {seed} | notes {r['memory_tokens']:4d} | generated {r['total_tokens']:6d} | "
                      f"answer {letter(r['answer'])} | correct = {r['correct']} | {r['seconds']}s")
                torch.cuda.empty_cache(); shutil.copytree(OUT, D, dirs_exist_ok=True)

# ---------- summary across images ----------
if os.path.exists(FILE_M):
    rows = [json.loads(l) for l in open(FILE_M)]
    print(f"\n{'image':24s} {'condition':18s} n  notes  median written   TOTAL  vs none  correct")
    for iid, s in setup.items():
        base = None
        for cond in ["none", "notes_short", "notes_full"] + CONDS:
            rs = [x for x in rows if x["img"] == iid and x["cond"] == cond]
            if not rs: continue
            med = statistics.median(x["total_tokens"] for x in rs); nt = rs[0].get("memory_tokens", 0); tot = nt + med
            base = base or tot
            print(f"{iid:24s} {cond:18s} {len(rs)}  {nt:5d}  {med:8.0f}    {tot:7.0f}  {(tot/base-1)*100:+5.0f}%   "
                  f"{sum(x['correct'] for x in rs)}/{len(rs)}")
        print()
    print("TOTAL = notes read + tokens written. Compare prompt_graph against notes_short on every image.")
