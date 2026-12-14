import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

DATA_DIR = Path(r"./results\prompt3")
OUT_PDF = Path(r".\figures\motivation_prestudy.pdf")
OUT_PNG = Path(r".\figures\motivation_prestudy.png")

obs1 = {}
with (DATA_DIR / "MOTIVATION_OBS1_STRUCTURE.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        obs1[row["source"]] = {k: float(v) if k != "source" else v for k, v in row.items()}

obs2_all = {}
with (DATA_DIR / "MOTIVATION_OBS2_PRIOR_AND_POOLING.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["source"] == "ALL":
            obs2_all[f"{row['method']}|{row['threshold_mode']}"] = row

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(10.6, 3.85), dpi=240)
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.10, 1.08], height_ratios=[0.48, 0.62], wspace=0.28, hspace=0.44)

# ==========================================
# Panel (a) Top: Clean Bipartite Coupling & Conflict Schematic
# ==========================================
ax1_top = fig.add_subplot(gs[0, 0])
ax1_top.set_xlim(0, 10.2)
ax1_top.set_ylim(0, 4.4)
ax1_top.axis("off")
ax1_top.set_title("(a) Obs. 1: Cross-Clause Coupling & Shared-Stmt Conflict", fontweight="bold", pad=6, color="#1a202c")

# Subtle container background
bg = FancyBboxPatch((0.05, 0.08), 10.05, 4.18, boxstyle="round,pad=0.06,rounding_size=0.22",
                    facecolor="#f8fafc", edgecolor="#e2e8f0", linewidth=0.9, zorder=0)
ax1_top.add_patch(bg)

def draw_node(ax, x, y, w, h, text, fc, ec, tc="#1e293b", lw=1.0, ls="-", bold=False):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
                         facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.8,
            color=tc, fontweight="bold" if bold else "normal", zorder=4, linespacing=1.15)

# Left: Requirement atoms
draw_node(ax1_top, 0.30, 2.62, 2.55, 1.20, "Clause a1\n(Eligibility rule)", "#eaf3fb", "#2b6cb0", "#14385c", lw=1.1, bold=True)
draw_node(ax1_top, 0.30, 0.56, 2.55, 1.20, "Clause a2\n(No-stacking rule)", "#eaf3fb", "#2b6cb0", "#14385c", lw=1.1, bold=True)

# Right: Code statements
draw_node(ax1_top, 6.75, 3.12, 3.05, 0.86, "Stmt s1 (check_min)", "#fef9ec", "#d69e2e", "#5c3d00", lw=0.95)
draw_node(ax1_top, 6.75, 1.66, 3.05, 1.02, "Shared Stmt s2\n(apply_discount)", "#fff1f0", "#c53030", "#742a2a", lw=1.4, ls="--", bold=True)
draw_node(ax1_top, 6.75, 0.30, 3.05, 0.86, "Stmt s3 (return total)", "#fef9ec", "#d69e2e", "#5c3d00", lw=0.95)

# Arrows with clean separated routes
kw_sup = dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#2f855a", lw=1.35)
kw_con = dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#c53030", lw=1.55)
kw_unc = dict(arrowstyle="-|>,head_length=0.40,head_width=0.20", color="#94a3b8", lw=1.05, ls="--")

ax1_top.annotate("", xy=(6.62, 3.55), xytext=(2.98, 3.38), arrowprops=kw_sup, zorder=2)
ax1_top.annotate("", xy=(6.62, 2.38), xytext=(2.98, 2.95), arrowprops=kw_sup, zorder=2)
ax1_top.annotate("", xy=(6.62, 1.94), xytext=(2.98, 1.32), arrowprops=kw_con, zorder=2)
ax1_top.annotate("", xy=(6.62, 0.73), xytext=(2.98, 0.90), arrowprops=kw_unc, zorder=2)

# Clean pill labels centered on each edge (zero collision!)
pill_sup = dict(boxstyle="round,pad=0.14", facecolor="#f0fdf4", edgecolor="#86efac", lw=0.55)
pill_con = dict(boxstyle="round,pad=0.14", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.55)
pill_unc = dict(boxstyle="round,pad=0.12", facecolor="#f8fafc", edgecolor="none")

ax1_top.text(4.80, 3.66, "Support", fontsize=8.4, color="#166534", fontweight="bold", ha="center", va="center", bbox=pill_sup, zorder=5)
ax1_top.text(4.80, 2.74, "Support", fontsize=8.4, color="#166534", fontweight="bold", ha="center", va="center", bbox=pill_sup, zorder=5)
ax1_top.text(4.80, 1.62, "Contradict", fontsize=8.4, color="#991b1b", fontweight="bold", ha="center", va="center", bbox=pill_con, zorder=5)
ax1_top.text(4.80, 0.56, "Uncertain", fontsize=8.2, color="#64748b", ha="center", va="center", bbox=pill_unc, zorder=5)

# ==========================================
# Panel (a) Bottom: Clean Prevalence Bars on TRAIN (n=1,162)
# ==========================================
ax1_bot = fig.add_subplot(gs[1, 0])
all_row = obs1["ALL"]
labels_a = [
    "Opposite priors on\nsame shared stmt",
    "Clauses linked to\n>=2 statements",
    "Programs w/ multi-\nclause shared stmts",
]
vals_a = [
    all_row["pct_programs_with_shared_stmt_conflict"],
    all_row["pct_atoms_multi_stmt"],
    all_row["pct_programs_with_shared_stmt"],
]
colors_a = ["#d9534f", "#4a90c2", "#205375"]
y_pos = np.arange(len(labels_a))

bars_a = ax1_bot.barh(y_pos, vals_a, height=0.54, color=colors_a, edgecolor="white", linewidth=0.7, zorder=3)
for bar, val in zip(bars_a, vals_a):
    ax1_bot.text(val + 2.0, bar.get_y() + bar.get_height()/2, f"{val:.1f}%",
                 va="center", ha="left", fontsize=9.4, fontweight="bold", color="#1e293b")

ax1_bot.set_yticks(y_pos)
ax1_bot.set_yticklabels(labels_a, fontsize=9.2)
ax1_bot.set_xlim(0, 116)
ax1_bot.set_ylim(-0.55, 2.55)
ax1_bot.set_xlabel("Prevalence in Training Corpus (%, n=1,162)")
ax1_bot.xaxis.grid(True, linestyle="--", alpha=0.38, zorder=0)
ax1_bot.spines["left"].set_color("#cbd5e1")
ax1_bot.spines["bottom"].set_color("#cbd5e1")

# ==========================================
# Panel (b) Top: Sleek Edge Prior Sparsity Strip + Clean Legend Row
# ==========================================
ax2_top = fig.add_subplot(gs[0, 1])
r0 = obs2_all["Teacher-Mean|fixed_0.50"]
p_unc = float(r0["pct_edges_uncertain"])
p_sup = float(r0["pct_edges_support"])
p_con = float(r0["pct_edges_contradict"])

ax2_top.barh([0.45], [p_unc], color="#cbd5e1", height=0.42, edgecolor="white", linewidth=0.8)
ax2_top.barh([0.45], [p_sup], left=[p_unc], color="#4a90c2", height=0.42, edgecolor="white", linewidth=0.8)
ax2_top.barh([0.45], [max(p_con, 0.9)], left=[p_unc + p_sup], color="#d9534f", height=0.42, edgecolor="white", linewidth=0.8)

ax2_top.text(p_unc / 2.0, 0.45, f"Uncertain: {p_unc:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#334155")

# Clean color-coded summary row directly below bar (zero cramped text!)
ax2_top.scatter([5, 42, 74], [-0.08, -0.08, -0.08], s=44, c=["#cbd5e1", "#4a90c2", "#d9534f"], marker="s", zorder=4)
ax2_top.text(8.5, -0.08, f"Uncertain ({p_unc:.1f}%)", va="center", ha="left", fontsize=8.6, color="#334155")
ax2_top.text(45.5, -0.08, f"Support ({p_sup:.1f}%)", va="center", ha="left", fontsize=8.6, color="#1e4e79", fontweight="bold")
ax2_top.text(77.5, -0.08, f"Contradict ({p_con:.2f}%)", va="center", ha="left", fontsize=8.6, color="#991b1b", fontweight="bold")

ax2_top.text(52.0, -0.48, "23.1% of CONFORM get >=1 false Contradict; 76.2% of VIOLATE get 0",
             ha="center", va="center", fontsize=8.4, color="#475569", style="italic")

ax2_top.set_xlim(0, 108)
ax2_top.set_ylim(-0.72, 0.85)
ax2_top.set_yticks([])
ax2_top.set_xticks([])
for sp in ("left", "bottom", "top", "right"):
    ax2_top.spines[sp].set_visible(False)
ax2_top.set_title("(b) Obs. 2: Prior Sparsity (84.5k Edges) & Pooling Collapse", fontweight="bold", pad=6, color="#1a202c")

# ==========================================
# Panel (b) Bottom: Naive Teacher Pooling Collapse (Clean Separated FP Strip)
# ==========================================
ax2 = fig.add_subplot(gs[1, 1])
pool_specs = [
    ("Teacher-Mean|fixed_0.50", "Mean\n(0.50)"),
    ("Teacher-Top3-Mean|fixed_0.50", "Top-3\n(0.50)"),
    ("Teacher-Max|fixed_0.50", "Max\n(0.50)"),
    ("Teacher-Mean|train_max_macro_f1", "Mean\n(Oracle 0.19)"),
]
px = np.arange(len(pool_specs))
pw = 0.34
f1_vals = [float(obs2_all[k]["macro_f1"]) for k, _ in pool_specs]
rec_vals = [float(obs2_all[k]["recall"]) for k, _ in pool_specs]
fp_vals = [int(float(obs2_all[k]["fp"])) for k, _ in pool_specs]

ax2.bar(px - pw / 2, f1_vals, width=pw, label="Macro-F1", color="#2b6cb0", edgecolor="white", linewidth=0.7, zorder=3)
ax2.bar(px + pw / 2, rec_vals, width=pw, label="VIOLATE Recall", color="#e07b39", edgecolor="white", linewidth=0.7, zorder=3)

# Value labels close to bars; FP badges aligned cleanly in dedicated upper band y=0.80 (ZERO overlap!)
for i, (f1, rec, fp) in enumerate(zip(f1_vals, rec_vals, fp_vals)):
    ax2.text(px[i] - pw / 2, f1 + 0.022, f"{f1:.3f}", ha="center", va="bottom", fontsize=8.4, color="#1a4775", fontweight="bold")
    ax2.text(px[i] + pw / 2, rec + 0.022, f"{rec:.2f}", ha="center", va="bottom", fontsize=8.4, color="#9c4221")
    badge_color = "#b91c1c" if fp >= 100 else "#475569"
    badge_bg = "#fef2f2" if fp >= 100 else "#f1f5f9"
    ax2.text(px[i], 0.80, f"{fp} FP", ha="center", va="center", fontsize=8.6, fontweight="bold",
             color=badge_color, bbox=dict(boxstyle="round,pad=0.24", facecolor=badge_bg, edgecolor=badge_color, linewidth=0.65), zorder=5)

ax2.set_xticks(px)
ax2.set_xticklabels([lbl for _, lbl in pool_specs])
ax2.set_ylabel("Training Score")
ax2.set_ylim(0, 1.04)
ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax2.yaxis.grid(True, linestyle="--", alpha=0.38, zorder=0)
ax2.spines["left"].set_color("#cbd5e1")
ax2.spines["bottom"].set_color("#cbd5e1")
ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=True, framealpha=0.95, edgecolor="#e2e8f0", ncol=2, columnspacing=0.9, handletextpad=0.4)

fig.subplots_adjust(left=0.14, right=0.985, top=0.90, bottom=0.14)
fig.savefig(OUT_PDF, bbox_inches="tight")
fig.savefig(OUT_PNG, dpi=240, bbox_inches="tight")
print("Saved polished Fig. 2:", OUT_PDF)
