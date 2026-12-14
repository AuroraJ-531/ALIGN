import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(9.6, 3.6), dpi=300)
ax.set_xlim(0, 12.0)
ax.set_ylim(0, 4.6)
ax.axis("off")

# ---------------------------------------------------------
# Left panel: Candidate Python Implementation (Light Clean Code Box)
# ---------------------------------------------------------
code_bg = FancyBboxPatch((0.15, 0.25), 5.35, 4.10,
                         boxstyle="round,pad=0.06,rounding_size=0.16",
                         facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.2, zorder=1)
ax.add_patch(code_bg)

# Code header bar
hdr_bg = FancyBboxPatch((0.15, 3.82), 5.35, 0.53,
                        boxstyle="round,pad=0.06,rounding_size=0.14",
                        facecolor="#e2e8f0", edgecolor="#64748b", linewidth=1.0, zorder=2)
ax.add_patch(hdr_bg)
ax.text(2.825, 4.08, "Candidate Implementation C (Single File)",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a", zorder=3)

# Highlight bands inside code
# Green band for eligibility check (lines 2-3)
hl_sup = FancyBboxPatch((0.30, 2.38), 5.05, 0.84,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor="#dcfce7", edgecolor="#22c55e", linewidth=1.0, zorder=2)
ax.add_patch(hl_sup)
# Red band for member discount stacking (lines 5-6)
hl_con = FancyBboxPatch((0.30, 0.96), 5.05, 0.84,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        facecolor="#fee2e2", edgecolor="#ef4444", linewidth=1.1, zorder=2)
ax.add_patch(hl_con)

code_lines = [
    ("1  def checkout(total, eligible, member):", 3.45, "#1e293b", False),
    ("2      if eligible and total >= 100:",      2.96, "#14532d", True),
    ("3          total -= 20  # coupon",          2.58, "#14532d", True),
    ("4      # later branch in control flow:",    2.06, "#64748b", False),
    ("5      if member:",                         1.54, "#7f1d1d", True),
    ("6          total -= 10  # stacks discount", 1.16, "#7f1d1d", True),
    ("7      return total  # returns 90 (exp 100)", 0.56, "#0f172a", True),
]
for txt, y, col, bold in code_lines:
    ax.text(0.42, y, txt, ha="left", va="center", family="DejaVu Sans Mono",
            fontsize=8.6, color=col, fontweight="bold" if bold else "normal", zorder=4)

# ---------------------------------------------------------
# Right panel: Two Contrasting Requirements
# ---------------------------------------------------------
# Spec A (Violated)
spec_a = FancyBboxPatch((7.10, 2.45), 4.75, 1.90,
                        boxstyle="round,pad=0.06,rounding_size=0.16",
                        facecolor="#fff5f5", edgecolor="#c53030", linewidth=1.3, zorder=1)
ax.add_patch(spec_a)
ax.text(7.30, 4.08, "Requirement R- (No-Stacking)",
        ha="left", va="center", fontsize=9.6, fontweight="bold", color="#7f1d1d", zorder=3)
ax.text(11.68, 4.08, "VIOLATE (y=1)",
        ha="right", va="center", fontsize=8.6, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#dc2626", edgecolor="none"), zorder=4)

ax.text(7.30, 3.48, r"a1: Apply \$20 coupon if eligible & total >= \$100.",
        ha="left", va="center", fontsize=8.7, color="#14532d", fontweight="bold", zorder=3)
ax.text(7.30, 2.86, "a2: Coupon MUST NOT stack with member discount.",
        ha="left", va="center", fontsize=8.7, color="#991b1b", fontweight="bold", zorder=3)

# Spec B (Conforming)
spec_b = FancyBboxPatch((7.10, 0.25), 4.75, 1.80,
                        boxstyle="round,pad=0.06,rounding_size=0.16",
                        facecolor="#f0fdf4", edgecolor="#16a34a", linewidth=1.3, zorder=1)
ax.add_patch(spec_b)
ax.text(7.30, 1.78, "Requirement R+ (Stackable)",
        ha="left", va="center", fontsize=9.6, fontweight="bold", color="#14532d", zorder=3)
ax.text(11.68, 1.78, "CONFORM (y=0)",
        ha="right", va="center", fontsize=8.6, fontweight="bold", color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#16a34a", edgecolor="none"), zorder=4)

ax.text(7.30, 1.18, r"a1': Apply \$20 coupon if eligible & total >= \$100.",
        ha="left", va="center", fontsize=8.7, color="#14532d", fontweight="bold", zorder=3)
ax.text(7.30, 0.62, r"a2': Also apply \$10 member discount if member.",
        ha="left", va="center", fontsize=8.7, color="#14532d", fontweight="bold", zorder=3)

# ---------------------------------------------------------
# Cross-modal Semantic Arrows (Support vs. Contradict)
# ---------------------------------------------------------
kw_sup = dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color="#16a34a", lw=1.7)
kw_con = dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color="#dc2626", lw=1.9)

# a1 -> green block (Support)
ax.annotate("", xy=(5.45, 2.95), xytext=(7.05, 3.48), arrowprops=kw_sup, zorder=5)
ax.text(6.28, 3.50, "Support", ha="center", va="center", fontsize=8.6, fontweight="bold",
        color="#166534", bbox=dict(boxstyle="round,pad=0.18", facecolor="#dcfce7", edgecolor="#4ade80", lw=0.8), zorder=6)

# a2 -> red block (Contradict)
ax.annotate("", xy=(5.45, 1.56), xytext=(7.05, 2.84), arrowprops=kw_con, zorder=5)
ax.text(6.28, 2.38, "Contradict", ha="center", va="center", fontsize=8.6, fontweight="bold",
        color="#991b1b", bbox=dict(boxstyle="round,pad=0.18", facecolor="#fee2e2", edgecolor="#f87171", lw=0.8), zorder=6)

# a2' -> red block (Support under R+)
ax.annotate("", xy=(5.45, 1.18), xytext=(7.05, 0.72), arrowprops=kw_sup, zorder=5)
ax.text(6.28, 0.72, "Support", ha="center", va="center", fontsize=8.6, fontweight="bold",
        color="#166534", bbox=dict(boxstyle="round,pad=0.18", facecolor="#dcfce7", edgecolor="#4ade80", lw=0.8), zorder=6)

fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
out_pdf = r".\figures\intuition.pdf"
fig.savefig(out_pdf, bbox_inches="tight")
print("Saved vector intuition figure:", out_pdf)
