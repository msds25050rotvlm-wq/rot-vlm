# MED STEP 19b (CPU only, ~30 s): WHY did the walk pick "the kidneys are visible" and miss darker / solid / several?
# Run in the same session right after med19 (uses nodes, text, vec, src, seq, sem, RQ, KEY, POL, embed, FINAL, nsim, wrap, tk).
# Three checks, then one fixed walk. Nothing goes to the GPU.
import re, numpy as np

# ---- CHECK 1: are the deciding findings even IN the graph? (if not, the cleaning filters deleted them)
print("CHECK 1: how many of the 95 graph steps state each key finding")
for k, p in KEY.items():
    hits = [n for n in nodes if re.search(p, text[n], re.I)]
    print(f"  {k:13s}: {len(hits):2d} steps", "| e.g.", "; ".join(f"[{src[n]}] {text[n][:80]}" for n in hits[:2]))

# ---- CHECK 2: which steps does the question itself point at? (top 12 by similarity to the question)
print("\nCHECK 2: top 12 steps by similarity to the question (R_Q)")
for n in sorted(nodes, key=lambda n: -RQ[n])[:12]:
    print(f"  {RQ[n]:.3f} [{src[n]}] {text[n][:100]}")

# ---- CHECK 3: same, with the answer options cut off the query (the options list diagnoses, which may pull toward
#      'kidney' sentences instead of finding sentences)
q_noopt = re.split(r"\n\s*(?:Options?|Choices?)\s*:|\n\s*\(?A[.)]\s", FINAL)[0]
print(f"\nCHECK 3: query without options = ...{q_noopt[-160:]!r}")
qv2 = embed([q_noopt])[0]
RQ2 = {n: float(np.dot(qv2, vec[n])) for n in nodes}
for n in sorted(nodes, key=lambda n: -RQ2[n])[:8]:
    print(f"  {RQ2[n]:.3f} [{src[n]}] {text[n][:100]}")

# ---- FIX (general, not case-specific): a step must STATE A FINDING about the abnormality. Sentences that only say what
#      the image is ("Image 2 is a CT scan", "the kidneys are visible", "check both kidneys") are restating the input,
#      the same kind of line Thesis I already deleted as SETUP. The word list is generic radiology vocabulary.
FINDING = re.compile(r"lesion|mass|nodule|dens|attenuat|enhanc|darker|brighter|hypo|hyper|solid|cystic|fluid|\d\s?(?:cm|mm)\b|"
                     r"multiple|several|margin|shape|wedge|round|oval|homogen|heterogen|calcif|enlarg|well-defined|ill-defined", re.I)
ok = [n for n in nodes if FINDING.search(text[n]) and not re.search(r"^\s*image \d+\s*:?\s*(?:again,?\s*)?check\b", text[n], re.I)]
print(f"\nFIX: {len(ok)} of {len(nodes)} steps state a finding")

def walk_on(keep, R, beta=0.1, gamma=0.25, alpha=0.8, lmax=8, maxrun=2):
    keep = set(keep)
    first = {}                                     # step-0 bonus goes to the first KEPT step of each run
    for n in sorted(keep):
        first.setdefault(n[0], n)
    nxt = {}                                       # 'next step' = next KEPT step of the same run
    for t in {n[0] for n in keep}:
        run = sorted(n for n in keep if n[0] == t)
        nxt.update(zip(run, run[1:]))
    Ri = {n: alpha * R[n] + (1 - alpha) * (first[n[0]] == n) for n in keep}
    T = [max(keep, key=Ri.get)]
    while len(T) < lmax:
        cur = T[-1]
        c = [n for n in (set(sem[cur]) | ({nxt[cur]} if cur in nxt else set())) if n in keep and n not in T]
        r = 1
        for a, b in zip(T[::-1], T[-2::-1]):
            if a[0] == b[0]: r += 1
            else: break
        if r >= maxrun: c = [n for n in c if n[0] != cur[0]] or c
        if not c:                                  # dead end: jump to the best unvisited step (stated in the printout)
            c = [n for n in keep if n not in T]
            if not c: break
        s = lambda n: R[n] + (beta if nxt.get(cur) == n else 0) - gamma * max(nsim(vec[n], vec[m]) for m in T)
        T.append(max(c, key=s))
    return T

def show(name, T):
    cov = [k for k, p in KEY.items() if any(re.search(p, text[n], re.I) for n in T)]
    print(f"\n{name}: covers {cov}")
    for i, n in enumerate(T):
        print(f"   {i + 1}. [{src[n]}] {text[n]}")

T1 = walk_on(ok, RQ);  show("Walk F, finding steps only, full question as query", T1)
T2 = walk_on(ok, RQ2); show("Walk F, finding steps only, question WITHOUT options as query", T2)
# memory text: only exact/near-exact repeats removed (0.95, not 0.85: at 0.85 MiniLM merged 'all images show lesions in
# both kidneys' with 'image 3 shows both kidneys with lesions' and cut the walk from 8 steps to 2)
def mem(T):
    keep = []
    for n in T:
        if not any(nsim(vec[n], vec[m]) >= 0.95 for m in keep): keep.append(n)
    return wrap("\n".join(text[n] for n in keep))
for name, T in [("full question", T1), ("no options", T2)]:
    M = mem(T); print(f"\n===== memory ({name}), {tk(M)} tokens =====\n{M}")
