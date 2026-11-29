import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#8a8986",
                     "axes.labelcolor": "#2b2b2a", "xtick.color": "#52514e", "ytick.color": "#2b2b2a"})
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994"
INK, MUTED = "#0b0b0b", "#52514e"

# ---------- Figure: F7 memory formats ----------
rows = [  # label, placement, generated tokens (median), correct
 ("No memory", "none", 5977, "2/6"),
 ("Raw trace of F4 (2,267 tok)", "prompt", 4320, "3/6"),
 ("Raw trace of F6 (5,244 tok)", "prompt", 1861, "6/6"),
 ("Extracted findings (220 tok)", "prompt", 4145, "6/6"),
 ("Findings v2, composition (99 tok)", "prompt", 4644, "6/6"),
 ("Graph-ordered memory (106 tok)", "prompt", 5453, "6/6"),
 ("Graph traversal memory (101 tok)", "prompt", 4783, "5/6"),
 ("Model-written template (RoT-style)", "prompt", 6994, "4/6"),
 ("Raw trace of F6", "think", 588, "1/6"),
 ("Raw trace of F4", "think", 5421, "5/6"),
 ("Extracted findings", "think", 3226, "2/6"),
 ("Extracted findings + bridge", "think", 1852, "3/6"),
 ("Findings v2 + bridge", "think", 3593, "4/6"),
 ("Graph traversal memory + bridge", "think", 5266, "4/6"),
 ("Model-written template (RoT+TI)", "think", 7714, "4/6"),
]
fig, ax = plt.subplots(figsize=(6.6, 5.2))
y = list(range(len(rows)))[::-1]
for yi, (lab, pl, tok, acc) in zip(y, rows):
    col = {"none": GRAY, "prompt": BLUE, "think": ORANGE}[pl]
    ax.barh(yi, tok, color=col, height=0.62, edgecolor="#fcfcfb", linewidth=1)
    ax.text(tok + 120, yi, f"{tok:,}  ·  {acc} correct", va="center", fontsize=8, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.axhline(y[0] - 0.5, color="#d9d8d4", lw=0.8); ax.axhline(y[7] - 0.5, color="#d9d8d4", lw=0.8)
ax.text(9900, (y[1] + y[7]) / 2, "memory in\nthe prompt", color=BLUE, fontsize=8, ha="right", va="center")
ax.text(9900, (y[8] + y[14]) / 2, "memory inside\n<think>", color=ORANGE, fontsize=8, ha="right", va="center")
ax.set_xlim(0, 10000); ax.set_xlabel("Generated tokens (median of 6 seeds)")
ax.grid(axis="x", color="#ecebe8", lw=0.6); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.set_title("F7 (force on the magnet): memory format and placement", fontsize=10, color=INK, loc="left")
fig.tight_layout(); fig.savefig("figures/f7_formats.pdf"); fig.savefig("figures/f7_formats.png", dpi=150)

# ---------- Figure: seven images, total-token change vs no memory ----------
imgs = ["P2 magnet", "P3 parallel wires", "P4 light ray", "P5 accelerating ball", "P6 truck", "P7 orbit", "P8 torque"]
short = [-36, -16, 98, 120, 10, -45, -19]
rotti = [19, -23, 63, 258, 58, 42, -46]
rotpr = [10, -24, 7, 106, 69, 36, -26]
acc_s = ["4/4"] * 7
acc_ti = ["3/4", "4/4", "4/4", "4/4", "4/4", "0/4", "4/4"]
acc_pr = ["2/4", "4/4", "4/4", "4/4", "4/4", "0/4", "4/4"]
base_acc = ["3/4", "4/4", "4/4", "4/4", "4/4", "1/4", "4/4"]
fig, ax = plt.subplots(figsize=(6.6, 5.0))
h = 0.26
for i, im in enumerate(imgs):
    yc = len(imgs) - 1 - i
    for k, (vals, accs, col, name) in enumerate([(short, acc_s, BLUE, "Short notes (prompt)"),
                                                  (rotpr, acc_pr, AQUA, "RoT (prompt)"),
                                                  (rotti, acc_ti, ORANGE, "RoT+TI (<think>)")]):
        yy = yc + (1 - k) * h
        v = vals[i]
        ax.barh(yy, v, height=h - 0.03, color=col, label=name if i == 0 else None, edgecolor="#fcfcfb", linewidth=0.8)
        ax.text(v + (6 if v >= 0 else -6), yy, f"{v:+d}%  ({accs[i]})", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color=INK)
ax.axvline(0, color="#2b2b2a", lw=0.8)
ax.set_yticks(range(len(imgs))); ax.set_yticklabels([f"{im}\n(no memory: {b})" for im, b in zip(imgs, base_acc)][::-1], fontsize=7.5)
ax.set_xlim(-110, 330); ax.set_xlabel("Change in total tokens vs no memory (added input + generated), %")
ax.grid(axis="x", color="#ecebe8", lw=0.6); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=7.5, frameon=False)
ax.set_title("Seven MMMU Physics images: cost and accuracy (correct out of 4)", fontsize=10, color=INK, loc="left")
fig.tight_layout(); fig.savefig("figures/seven_images.pdf"); fig.savefig("figures/seven_images.png", dpi=150)
print("ok")
