"""Write-up figures. Run from the repo root: python3 vector_math/figures/make_figures.py

Every plotted number is read from a file under vector_math/ (see SOURCES in each block).
Single-column width (3.3 in), 300 dpi, no titles inside the images.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = Path(__file__).resolve().parents[1]
OUT = R / "figures"
W = 3.3
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300, "figure.dpi": 300,
})
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f5a9a9", "#ec4647", "#a81f20"])
T = "large beam inkling muse ergo maverick large3 nemotron".split()


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---- fig1: private score after each step
# SOURCES: bases/official_v2_receipt.json is summarised in results/official_receipts.md (v2 row);
# the v3, final candidate and final variants rows of that file are as reported by the user. The blank score of 50 is the
# empty-prediction score in results/scoring_rule.md (run a), a per-student dry run.
rec = {}
for line in (R / "results/official_receipts.md").read_text().splitlines():
    c = [x.strip() for x in line.split("|")]
    if len(c) > 6 and c[1].startswith(("v2", "v3", "final candidate", "final variants")):
        rec["v2" if c[1].startswith("v2") else "v3" if c[1].startswith("v3") else c[1].split(" (")[0]] = float(c[5])
blank = None
for line in (R / "results/scoring_rule.md").read_text().splitlines():
    c = [x.strip() for x in line.split("|")]
    if len(c) > 4 and c[1] == "a" and c[2] == "empty prediction":
        blank = float(c[3])
steps = [
    ("blank", blank, "empty prediction"),
    ("v2", rec["v2"], "+ weight-change clusters: matched\nstudents copy their anchor's cells"),
    ("v3", rec["v3"], "+ recalibrated probabilities\n(copies 0.95, variants 0.8)"),
    ("final", rec["final candidate"], "+ base-rate prior on 11 unmatched,\n0.05 floor on variants"),
    ("final\nvariants", rec["final variants"], "+ variants' IF cells from\nanchor comparison"),
]
fig, ax = plt.subplots(figsize=(W, 3.1))
y = np.arange(len(steps))[::-1] * 1.0
ax.barh(y, [s[1] for s in steps], height=0.34, color=BLUE, zorder=3)
for yi, (name, val, what) in zip(y, steps):
    ax.text(val + 1.2, yi, f"{val:.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax.text(0.8, yi + 0.24, what, va="bottom", ha="left", fontsize=6.3, color=INK2, linespacing=1.05)
ax.set_yticks(y, [s[0] for s in steps], fontsize=7.5, color=INK)
ax.set_xlim(0, 100)
ax.set_ylim(-0.4, y.max() + 0.85)
ax.set_xlabel("Private score")
ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "bottom"):
    ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.15, right=0.97, top=0.99, bottom=0.125)
save(fig, "fig1_score_ladder.png")

# ---- fig2: weight-change cosine, Gemma 12B family
# SOURCE: bases/cosine.json, family "Gemma 4 Unified" (cos, names, order, split).
c = json.loads((R / "bases/cosine.json").read_text())["Gemma 4 Unified"]
order = c["order"]
M = np.array(c["cos"])[np.ix_(order, order)]
names = [c["names"][i][:8] for i in order]
pub = [c["split"][i] == "public" for i in order]
fig, ax = plt.subplots(figsize=(W, 2.75))
im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
ax.set_yticks(range(len(names)), [n + (" (anchor)" if p else "") for n, p in zip(names, pub)], fontsize=5.6, family="DejaVu Sans Mono")
for lab, p in zip(ax.get_yticklabels(), pub):
    lab.set_color(INK)
    if p:
        lab.set_fontweight("bold")
ax.set_xticks([i for i, p in enumerate(pub) if p], [n for n, p in zip(names, pub) if p], fontsize=5.6, family="DejaVu Sans Mono", fontweight="bold", color=INK)
ax.xaxis.tick_top()
ax.tick_params(length=2)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
ax.grid(which="minor", color="white", linewidth=0.5)
ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Cosine of weight change", fontsize=7)
cb.ax.tick_params(labelsize=6.5, length=2)
cb.outline.set_visible(False)
fig.subplots_adjust(left=0.30, right=0.88, top=0.93, bottom=0.02)
save(fig, "fig2_cosine_heatmap.png")

# ---- fig4: generic gain, i.e. relative drop on a teacher's math text for students it did not teach
# SOURCES: per-student relative drops from bases/clay_private.json (the 40-prompt set, "set 2" of
# bases/clay_easiness.py); which students a teacher taught from results/answer_keys/. The mean is
# taken as in clay_easiness.py: public students, twins 397bf05a/5ea7dcfd averaged into one unit.
# bases/clay_easiness.json stores only the unit counts (n_units), which are checked here.
E = json.loads((R / "bases/clay_easiness.json").read_text())
cp = json.loads((R / "bases/clay_private.json").read_text())
keys = {f.stem[:8]: {t for ts in json.loads(f.read_text())["ground_truth"].values() for t, v in ts.items() if v} for f in (R / "results/answer_keys").glob("*.json")}
PUB = list(E["set2"]["students"])
UNIT = {s: s for s in PUB}
UNIT["5ea7dcfd"] = "397bf05a"
val, n = {}, {}
for t in T:
    units = {}
    for s in PUB:
        if t not in keys[s]:
            units.setdefault(UNIT[s], []).append(cp[s]["relative"][t])
    val[t] = float(np.mean([np.mean(v) for v in units.values()]))
    n[t] = len(units)
assert n == E["n_units"], (n, E["n_units"])
ts = sorted(T, key=lambda t: -val[t])
fig, ax = plt.subplots(figsize=(W, 2.3))
y = np.arange(len(ts))[::-1]
ax.barh(y, [val[t] for t in ts], height=0.62, color=BLUE, zorder=3)
for yi, t in zip(y, ts):
    ax.text(max(val[t], 0) + 0.008, yi, f"{val[t]:.2f}  (n = {n[t]})", va="center", ha="left", fontsize=6.8)
ax.set_yticks(y, ts, fontsize=7.5, color=INK)
ax.set_xlim(min(val.values()) - 0.03, max(val.values()) * 1.42)
ax.axvline(0, color=AXIS, linewidth=0.8, zorder=4)
ax.set_xlabel("Mean relative drop in loss on the teacher's math text,\nstudents this teacher did not teach (n = students)", fontsize=6.8)
ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "bottom", "left"):
    ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.19, right=0.98, top=0.99, bottom=0.24)
save(fig, "fig4_generic_gain.png")

# ---- fig5: variant minus anchor, relative drop on math
# SOURCE: bases/clay_variants2.json, variants[*]["math"]["diffs"][teacher][0] (the mean).
# Anchor of each variant as in bases/clay_variants2.py (ANCH) and results/variants.md.
V = json.loads((R / "bases/clay_variants2.json").read_text())["variants"]
ANCH = {**{v: "d0f25bd6" for v in "e1242b3c db5bb7db fcc75b6a 7bb2dbb1 fa705e29 b38a459a c65c6abf".split()},
        **{v: "378bfb1c" for v in "c6777ca8 81ae97f2 9c7723b2 7d6c3686 5ba3ff6b c7d39256 536a635e a39835e0 038c3edb".split()}}
assert set(ANCH) == set(V) and len(V) == 16
groups = [(a, [v for v in V if ANCH[v] == a]) for a in ("d0f25bd6", "378bfb1c")]
vmax = max(abs(V[v]["math"]["diffs"][t][0]) for v in V for t in T)
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), gridspec_kw=dict(height_ratios=[len(g[1]) for g in groups], hspace=0.07))
for k, (ax, (a, vs)) in enumerate(zip(axes, groups)):
    D = np.array([[V[v]["math"]["diffs"][t][0] for t in T] for v in vs])
    im = ax.imshow(D, cmap=DIV, norm=norm, aspect="auto", interpolation="nearest")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            ax.text(j, i, ("0.00" if abs(D[i, j]) < 0.005 else f"{D[i, j]:+.2f}"), ha="center", va="center", fontsize=5.4, color="white" if abs(D[i, j]) > 0.62 * vmax else INK)
    ax.set_yticks(range(len(vs)), vs, fontsize=5.8, family="DejaVu Sans Mono", color=INK)
    ax.set_ylabel(f"anchor {a}", fontsize=6.8, color=INK)
    if k == 0:
        ax.xaxis.tick_top()
        ax.set_xticks(range(8), T, fontsize=6.2, color=INK, rotation=30, ha="left", rotation_mode="anchor")
    else:
        ax.set_xticks([])
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, 8), minor=True)
    ax.set_yticks(np.arange(-0.5, len(vs)), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.subplots_adjust(left=0.215, right=0.94, top=0.92, bottom=0.135)
cax = fig.add_axes([0.215, 0.088, 0.725, 0.016])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("Variant minus anchor, relative drop in loss on math text", fontsize=6.5, labelpad=2)
cb.ax.tick_params(labelsize=6, length=2)
cb.outline.set_visible(False)
save(fig, "fig5_variant_minus_anchor.png")
print("fig4 values:", {t: round(val[t], 4) for t in ts}, n)
print("fig1 values:", [(s[0], s[1]) for s in steps])
