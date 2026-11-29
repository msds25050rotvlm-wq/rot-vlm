"""Unit tests for src/rot.py (RoT graph, traversal, cleaning, prompts, grounding check). CPU only.
Run from the repo root:  python tests/test_rot.py"""
import os, sys
import numpy as np, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rot import build_graph, retrieve, render, make_templates, nsim, rot_prompt, rot_ti, gkey
u = lambda *x: np.array(x, float) / np.linalg.norm(x)
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []

# ---- 1. edges: sequential within templates; semantic only above tau, in both directions, weight = (cos+1)/2
e = np.eye(5)
A = (["north right", "field right", "flux down"], np.stack([e[0], e[1], e[2]]))
B = (["flux down again", "induced right", "force left"], np.stack([e[2], e[3], e[4]]))
G = build_graph([A, B])
res.append(ok(G["seq"] == {(0,0):(0,1), (0,1):(0,2), (1,0):(1,1), (1,1):(1,2)}, "sequential edges = consecutive steps in each template, nothing across templates"))
pairs = {(a, b) for a in G["sem"] for b in G["sem"][a]}
res.append(ok(pairs == {((0,2),(1,0)), ((1,0),(0,2))}, "semantic edge only between the two identical 'flux' steps, inserted in both directions"))
res.append(ok(abs(G["sem"][(0,2)][(1,0)] - 1.0) < 1e-9, "semantic edge weight = normalised similarity (cos+1)/2 = 1.0 for identical steps"))
res.append(ok(abs(nsim(e[0], e[1]) - 0.5) < 1e-9, "unrelated steps (cos 0) -> similarity 0.5 < 0.85 -> no edge"))

# ---- 2. start node and stop rule exactly as in the paper
q = u(0.6, 0, 0, 0, 0.5)              # close to 'north' (a step 0) and to 'force left' (not a step 0)
T, log = retrieve(G, q)
res.append(ok(T[0] == (0,0), "start = argmax 0.8*R_Q + 0.2*R_S: 'north' (0.68) beats 'force left' (0.53)"))
res.append(ok(T == [(0,0),(0,1),(0,2)], "walk follows the sequential steps (R = R_Q + 1)"))
res.append(ok("max R" in log[-1], "stops at the end of template A: the semantic hop scores only R_Q = 0 < 0.85 (paper rule)"))

# ---- 3. a hop into another template happens when the twin is relevant enough (R_Q >= tau)
a0, a1 = u(0.9, 0.436, 0), u(0.6, 0.8, 0)
c0, b0, b1 = u(0, 0, 1), u(0.95, 0.31, 0), u(0.1, 0, 0.995)
G2 = build_graph([(["alpha start", "alpha next"], np.stack([a0, a1])), (["other start", "beta relevant", "beta after"], np.stack([c0, b0, b1]))])
T2, log2 = retrieve(G2, u(1, 0, 0))
res.append(ok(T2 == [(0,0),(0,1),(1,1),(1,2)], f"walk A0 -> A1 -> (semantic hop) B1 -> B2: got {T2}"))
res.append(ok(any("semantic" in l for l in log2) and any("sequential" in l for l in log2), "log shows one semantic hop and sequential moves"))
txt, k = render(G2, T2)
res.append(ok(txt.startswith("Step 1: alpha start") and "beta relevant" not in txt, "rendering skips the near-copy reached by the hop (Adaptation C)"))

# ---- 4. length limit l_max = 8
V = np.stack([u(*([0]*i + [1] + [0]*(11-i))) for i in range(12)])
G3 = build_graph([([f"step number {i} here" for i in range(12)], V)])
T3, log3 = retrieve(G3, u(*([1] + [0]*11)))
res.append(ok(len(T3) == 8 and ">= 8" in log3[-1], "stops at 8 nodes (l_max)"))

# ---- 5. template cleaning: filler dropped, repeats of an earlier step in the same trace dropped
vocab = ["north", "flux", "induced"]
def fake_embed(xs):
    out = []
    for x in xs:
        v = np.array([1.0 if w in x.lower() else 0.0 for w in vocab] + [0.01]); out.append(v / np.linalg.norm(v))
    return np.stack(out)
trace = ("The north pole of the magnet is on the right end. Wait, let me check the figure again. "
         "The flux through the loop is decreasing as it moves. Hmm, is that right? "
         "The north pole of the magnet is on the right end again. So the induced field points to the right. "
         "So the answer is B.")
tp = make_templates([trace], fake_embed)
res.append(ok(tp[0][0] == ["The north pole of the magnet is on the right end.", "The flux through the loop is decreasing as it moves.",
                          "The induced field points to the right."],
              f"cleaned template keeps 3 steps in order, drops Wait/Hmm/answer lines and the repeated north step: {tp[0][0]}"))

# ---- 6. prompts are the paper's wording, verbatim (App. E)
p = rot_prompt("Step 1: X.", "PROB")
res.append(ok(p == "You are given a template to solve the problem. Use the given steps if applicable otherwise use them to guide your reasoning and present the solution steps logically to solve this problem: Step 1: X. Problem: PROB", "RoT prompt matches the paper"))
user, hint = rot_ti("Step 1: X.", "PROB")
res.append(ok(hint.startswith("I need to follow the given steps to guide me in reasoning to solve the problem.") and
              hint.endswith("I will now solve the problem starting from the step 1. Using step 1") and "The template is. Step 1: X." in hint
              and user.endswith("\nProblem: PROB"), "RoT+TI prompt and <think> prefill match the paper"))

# ---- 7. grounding check: opposite directions are never the same step, and never get a semantic edge
v = u(1, 0, 0)
G4 = build_graph([(["the field at the loop points to the right"], np.stack([v])), (["the field at the loop points to the left"], np.stack([v]))])
res.append(ok(not any(G4["sem"].values()), "identical embeddings but right vs left -> NO semantic edge"))
G5 = build_graph([(["the field at the loop points to the right"], np.stack([v])), (["the field at the loop is to the right"], np.stack([v]))])
res.append(ok(any(G5["sem"].values()), "same direction and similar wording -> semantic edge kept"))
print(f"\n{sum(res)}/{len(res)} checks passed (including the grounding checks)")

if not all(res):
    sys.exit(1)
