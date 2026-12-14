import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Exact Dev-323 values from Table 4 and ABLATION_MECHANISM_ISOLATION.csv
rows = [
    # (label, macro_f1, precision, recall, group)
    (r"$\mathbf{ALIGN\ (k_T=1)}$",           0.523, 0.524, 0.611, "full_k1"),
    (r"Unconditioned HGT ($k_T=1$)",         0.514, 0.516, 0.506, "ctrl_k1"),
    (r"$\mathbf{ALIGN\ (k_T=3)}$",           0.511, 0.519, 0.432, "full_k3"),
    (r"Unconditioned HGT ($k_T=3$)",         0.520, 0.522, 0.599, "ctrl_k3"),
    (r"Mean-only EdgeMIL ($k_T=3$)",         0.496, 0.515, 0.735, "ctrl_k3"),
    ("w/o Cached Teacher Prior",             0.508, 0.509, 0.506, "ctrl_k3"),
    ("w/o HGT (non-graph)",                  0.491, 0.507, 0.685, "ctrl_k3"),
    ("w/o Local Readout",                    0.495, 0.503, 0.617, "ctrl_k3"),
    ("w/o Local Readout & HGT",              0.460, 0.511, 0.840, "ctrl_k3"),
    ("w/o Global Readout",                   0.511, 0.515, 0.630, "ctrl_k3"),
    ("Real Candidate Edges",                 0.504, 0.516, 0.698, "topo"),
    ("Degree-Matched Rewiring",              0.499, 0.515, 0.722, "topo"),
    ("w/o Candidate Edges",                  0.489, 0.511, 0.735, "topo"),
]

# Reverse so top row is at the top of the y-axis
y_positions = []
cur = 0.0
for idx, r in enumerate(rows):
    if idx == 2:
        cur += 0.72  # gap between k_T=1 and k_T=3
    elif idx == 10:
        cur += 0.75  # gap before topology controls
    y_positions.append(cur)
    cur += 1.0

max_y = y_positions[-1]
y_plot = [max_y - y for y in y_positions]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(8.2, 4.15), sharey=True,
    gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.12}
)

# Color palette matching existing paper style
c_full = "#2a8c7a"
c_ctrl = "#7393ac"
c_topo = "#94a3b8"
c_prec = "#c25e28"
c_rec  = "#2b6cb0"
c_band = "#e8f5f2"

# Highlight full ALIGN rows
for idx in (0, 2):
    for ax in (ax1, ax2):
        ax.axhspan(y_plot[idx] - 0.44, y_plot[idx] + 0.44, color=c_band, zorder=0)

# Section dividers
sep1 = y_plot[2] + 0.88
sep2 = y_plot[10] + 0.88
for ax in (ax1, ax2):
    ax.axhline(sep1, color="#94a3b8", linestyle="--", linewidth=0.85, zorder=1)
    ax.axhline(sep2, color="#94a3b8", linestyle="--", linewidth=0.85, zorder=1)
    for spine in ax.spines.values():
        spine.set_color("#8a99ad")
        spine.set_linewidth(0.8)

# Panel (a): Macro-F1 horizontal bars
for (label, f1, prec, rec, grp), yp in zip(rows, y_plot):
    color = c_full if grp.startswith("full") else (c_topo if grp == "topo" else c_ctrl)
    ax1.barh(yp, f1, height=0.62, color=color, zorder=3)
    weight = "bold" if grp.startswith("full") else "normal"
    tcolor = "#165c50" if grp.startswith("full") else "#2d3748"
    ax1.text(f1 + 0.0018, yp, f"{f1:.3f}", va="center", ha="left",
             fontsize=9.2, fontweight=weight, color=tcolor)

ax1.axvline(0.523, color=c_full, linestyle=":", linewidth=1.0, alpha=0.85, zorder=2)
ax1.axvline(0.511, color=c_full, linestyle="--", linewidth=0.95, alpha=0.7, zorder=2)
ax1.set_xlim(0.44, 0.538)
ax1.set_xticks([0.44, 0.46, 0.48, 0.50, 0.52])
ax1.set_xlabel("Macro-F1")
ax1.set_title("(a) Class-Balanced Macro-F1 (Dev-323)", fontweight="bold", pad=6)
ax1.set_yticks(y_plot)
ax1.set_yticklabels([r[0] for r in rows])
ax1.tick_params(axis="y", length=0)
ax1.set_ylim(min(y_plot) - 0.65, max(y_plot) + 0.65)
ax1.text(0.442, sep1 - 0.08, r"Component & mechanism controls ($k_T=3$)", fontsize=8.4,
         style="italic", color="#4a5568", va="top", ha="left")
ax1.text(0.442, sep2 - 0.08, "Topology controls (fallback prior)", fontsize=8.4,
         style="italic", color="#4a5568", va="top", ha="left")

# Panel (b): Precision vs. VIOLATE Recall dumbbell
ax2.axvline(0.524, color=c_prec, linestyle=":", linewidth=0.95, alpha=0.85, zorder=2)
for idx, ((label, f1, prec, rec, grp), yp) in enumerate(zip(rows, y_plot)):
    ax2.plot([prec, rec], [yp, yp], color="#cbd5e1", linewidth=2.2, zorder=2)
    ax2.scatter([prec], [yp], marker="s", s=26, color=c_prec, zorder=4)
    ax2.scatter([rec], [yp], marker="o", s=28, color=c_rec, zorder=5)
    # Place recall text cleanly on the outer side of the dumbbell
    if rec >= prec:
        ax2.text(rec + 0.018, yp, f"{rec:.3f}", va="center", ha="left",
                 fontsize=9.0, color="#1e4e8c", fontweight="bold" if grp.startswith("full") else "normal")
        if idx == 0:
            ax2.text(prec - 0.018, yp, f"{prec:.3f}", va="center", ha="right",
                     fontsize=9.0, color="#9c4215", fontweight="bold")
    else:
        ax2.text(rec - 0.018, yp, f"{rec:.3f}", va="center", ha="right",
                 fontsize=9.0, color="#1e4e8c", fontweight="bold" if grp.startswith("full") else "normal")
        if idx == 2:
            ax2.text(prec + 0.018, yp, f"{prec:.3f}", va="center", ha="left",
                     fontsize=9.0, color="#9c4215", fontweight="bold")

ax2.set_xlim(0.32, 0.96)
ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ax2.set_xlabel("Score")
ax2.set_title("(b) Precision vs. VIOLATE Recall", fontweight="bold", pad=6)
ax2.tick_params(axis="y", length=0)

# Top shared legend
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
handles = [
    Patch(facecolor=c_full, label="Full ALIGN (Macro-F1)"),
    Patch(facecolor=c_ctrl, label="Ablated / Control (Macro-F1)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=c_prec, markersize=6, label="Precision"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=c_rec, markersize=6, label="VIOLATE Recall"),
]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True,
           bbox_to_anchor=(0.54, 0.995), handletextpad=0.4, columnspacing=1.0,
           edgecolor="#cbd5e1")

fig.subplots_adjust(left=0.27, right=0.985, top=0.84, bottom=0.11)

out_dir = r".\figures"
pdf_path = os.path.join(out_dir, "ablation_effects.pdf")
fig.savefig(pdf_path, dpi=300)
print("Saved:", pdf_path)
