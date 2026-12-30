"""Regenerate the README's evaluation figure from measured artifacts."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import ROOT


def main():
    m = json.loads((ROOT / "artifacts/metrics.json").read_text())
    h = m["holdout"]
    teal, ink, gray = "#0f766e", "#193543", "#788f99"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": ink, "xtick.color": ink,
        "ytick.color": ink, "axes.titlecolor": ink,
    })
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7), facecolor="#f8fafc")
    fig.subplots_adjust(left=.13, right=.97, top=.72, bottom=.17, wspace=.4)
    fig.text(.055, .91, "RETAINIQ  /  EVALUATION BRIEF", fontsize=12, color=teal, weight="bold")
    fig.text(.055, .825, "Historical churn model: evidence, not promises",
             fontsize=19, color=ink, weight="bold")

    cv = pd.DataFrame(m["cv"]).T["average_precision"].sort_values()
    names = {"dummy_prior": "Prior baseline", "logistic_regression": "Logistic regression",
             "decision_tree": "Decision tree", "random_forest": "Random forest",
             "hist_gradient_boosting": "Hist. gradient boost"}
    ax[0].barh([names[x] for x in cv.index], cv.values,
               color=[teal if x == m["selected_model"] else "#a3b8b9" for x in cv.index])
    ax[0].set(xlim=(0, 1.08), xlabel="Average precision", title="Training CV model comparison")
    for i, v in enumerate(cv):
        ax[0].text(v + .015, i, f"{v:.3f}", va="center", fontsize=9, color=ink)

    ax[1].plot(m["curves"]["recall"], m["curves"]["precision"], color=teal, lw=2.4)
    ax[1].axhline(m["holdout_churners"] / m["holdout_rows"], color=gray, ls="--", label="Churn prevalence")
    ax[1].scatter([h["recall"]], [h["precision"]], color="#d97706", s=65, label="Frozen threshold")
    ax[1].set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision",
              title=f"Held-out PR · AP {h['average_precision']:.3f}")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")

    cm = np.array(h["confusion_matrix"])
    ax[2].imshow(cm, cmap="GnBu", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", weight="bold",
                       fontsize=18, color="white" if cm[i, j] > 200 else ink)
    ax[2].set(xticks=[0, 1], xticklabels=["Retain", "Review"], yticks=[0, 1],
              yticklabels=["Retained", "Churned"], xlabel="Model decision",
              ylabel="Actual outcome", title="Frozen-threshold holdout")
    for panel in ax:
        panel.set_facecolor("#f8fafc")
    fig.text(.055, .035,
             f"Source: UCI Iranian Churn · {m['holdout_rows']} holdout rows · "
             "no identical input profile overlap · threshold selected on training OOF only",
             fontsize=9, color=gray)
    dest = ROOT / "docs/figures/evaluation.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)
    print(f"Saved {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
