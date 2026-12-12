"""Figures for the report (reads outputs/results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
C = {"fixed": "#257de0", "new_alone": "#f47230", "adaptive": "#00b894",
     "RF": "#257de0", "SVM": "#f47230", "LogReg": "#00b894", "MLP": "#f2a600"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8})


def fig_replay(d, stream_name, fname):
    rows = d["results"][stream_name]["rows_seed0"]
    fixed, new = d["fixed_model"], d["new_model"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, r in enumerate(rows):
        if r["level"] > 0:
            ax.axvspan(i - 0.5, i + 0.5, color="#f3f3f3", zorder=0)
            ax.text(i, 0.685, f"{int(r['level']*100)}% missing", ha="center", fontsize=7.5, color=INK2)
    labels = {"fixed": f"Fixed model ({fixed})", "new_alone": f"New model alone ({new})",
              "adaptive": "Adaptive controller"}
    styles = {"fixed": dict(marker="s", ls="-"), "new_alone": dict(marker="^", ls="-"),
              "adaptive": dict(marker="o", ls="--")}
    for pol in ("fixed", "new_alone", "adaptive"):
        y = [r[pol]["f1_macro"] for r in rows]
        ax.plot(x, y, color=C[pol], lw=2, ms=8, mec="white", mew=1.5, label=labels[pol], **styles[pol])
    for i, r in enumerate(rows):
        ax.text(i, 0.507, r["adaptive"]["model"], ha="center", fontsize=7.5, color=INK,
                fontweight="bold")
    ax.set_xticks(x, [f"B{i+1}" for i in x])
    ax.set_ylim(0.495, 0.70)
    ax.set_ylabel("Macro F1 (held-out batch)")
    ax.set_xlabel("Replayed test batch (bottom labels = model chosen by the controller)")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5, ncol=3, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


def fig_robustness(d, fname):
    t = d["score_table_missing"]
    levels = [0.0] + [float(k) for k in next(iter(t.values()))["f1_by_level"]]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    marks = {"RF": "s", "SVM": "o", "LogReg": "D", "MLP": "^"}
    for m, r in t.items():
        y = [r["f1_clean"]] + list(r["f1_by_level"].values())
        ax.plot([l * 100 for l in levels], y, color=C[m], lw=2, marker=marks[m], ms=8, mec="white", mew=1.5,
                label=f"{m} ({r['latency_ms_per_1k']:.1f} ms / 1k rows)")
    ax.set_xticks([0, 5, 10, 20])
    ax.set_xlabel("Missing feature values in the batch (%)")
    ax.set_ylabel("Macro F1 (validation-A)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    d = json.loads((OUT / "results.json").read_text())
    fig_replay(d, "acceptance_stream", "fig1_acceptance_replay.png")
    fig_replay(d, "extended_stream", "fig3_extended_replay.png")
    fig_robustness(d, "fig2_robustness_validation.png")
    print("figures saved")
