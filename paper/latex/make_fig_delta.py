"""Single-column version of the Delta-vs-tokens figure for the 2-page report.

Usage: python make_fig_delta.py step4_validation_curves.csv figures/fig_delta_1col.pdf
Data: step4_validation_curves.csv (74 scheduled validations per run; Delta = run - supplied control).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DELTA = 0.005
RUNS = [
    ("cand_s1337", "candidate (b=32), seed 1337", "#1f77d0", "-", "o"),
    ("cand_s1338", "candidate (b=32), seed 1338", "#f26b21", "--", "s"),
    ("ablation_s1337", "ablation (b=64), seed 1337", "#0aa884", "-.", "^"),
]

curves = pd.read_csv(sys.argv[1])
x = curves["tokens"] / 1e9

plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.35, 1.95))
ax.axhspan(-DELTA, DELTA, color="#d9d9d9", alpha=0.7, linewidth=0, label=r"$\pm\delta$ = $\pm$0.005")
ax.axhline(0, color="#4d4d4d", linewidth=0.8)
for run, label, color, ls, marker in RUNS:
    ax.plot(x, curves[f"delta_{run}"], color=color, linestyle=ls, linewidth=1.0,
            marker=marker, markersize=1.8, label=label)
for xb, name in ((1.5, "data mix"), (2.1, "decay")):
    ax.axvline(xb, color="#808080", linestyle=":", linewidth=0.8)
    ax.text(xb + 0.03, -0.019, name, color="#606060", fontsize=6, va="bottom")
ax.set_xlabel("training tokens (billions)")
ax.set_ylabel(r"$\Delta$ CE vs control (nats)")
ax.set_xlim(0, 3.05)
ax.grid(alpha=0.3, linewidth=0.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
leg = ax.legend(frameon=True, fontsize=5.8, loc="upper right", ncol=1, handlelength=2.2)
leg.get_frame().set_facecolor("white"); leg.get_frame().set_edgecolor("none"); leg.get_frame().set_alpha(0.9)
fig.tight_layout(pad=0.2)
fig.savefig(sys.argv[2], bbox_inches="tight")
print("saved", sys.argv[2])
