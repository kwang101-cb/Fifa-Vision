"""Figures. Each function draws one figure, saves it to figures/<name>, and returns the matplotlib Figure."""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from . import names as N
from .config import FIGURES
from .metrics import pct, topk_pred


def setup_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name)
    print("saved", FIGURES / name)
    return fig


# ----------------------------------------------------------------------------- video-only models (notebook 01)
def roc_pr(y, preds, models, pooled, name="video_01_roc_pr.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for m in models:
        ls = "--" if m == N.MAJORITY else "-"
        lw = 2.6 if m in (N.LSTM, N.MEANPOOL) else 1.6
        fpr, tpr, _ = roc_curve(y, preds[m])
        axes[0].plot(fpr, tpr, color=N.COLOR[m], lw=lw, ls=ls, label=f"{m} ({pooled[m]['AUC']:.2f})")
        pr, rc, _ = precision_recall_curve(y, preds[m])
        axes[1].plot(rc, pr, color=N.COLOR[m], lw=lw, ls=ls, label=f"{m} ({pooled[m]['AP']:.2f})")
    axes[0].plot([0, 1], [0, 1], color="#bbb", lw=1, ls=":")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (pooled out-of-fold predictions)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].axhline(y.mean(), color="#bbb", lw=1, ls=":")
    axes[1].text(0.62, y.mean() + 0.015, f"no-skill = {y.mean():.2f}", color="#777", fontsize=8)
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (pooled out-of-fold)", ylim=(0, 1.02))
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return _save(fig, name)


SHORT = {N.LSTM: "LSTM\n(champion)", N.MEANPOOL: "Mean-pool\n(challenger)", N.SHUFFLED: "LSTM\nshuffled",
         N.GEO_BASE: "Geometry", N.XG: "xG", N.MAJORITY: "Majority"}
ORDER1 = [N.LSTM, N.MEANPOOL, N.SHUFFLED, N.GEO_BASE, N.XG, N.MAJORITY]


def per_fold_spread(y, pf, name="video_02_per_fold_metrics.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, mt in zip(axes, ["ROC_AUC", "AP", "F1"]):
        for i, m in enumerate(ORDER1):
            v = pf[pf.model == m][mt].values
            ax.bar(i, np.nanmean(v), color=N.COLOR[m], alpha=0.35, width=0.6)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, color=N.COLOR[m], s=28, zorder=3, ec="white", lw=0.5)
        ax.set_xticks(range(len(ORDER1)))
        ax.set_xticklabels([SHORT[m] for m in ORDER1], fontsize=8)
        ax.set_title(mt.replace("_", "-") + " by fold (dots = folds, bar = mean)")
        ax.grid(axis="x", visible=False)
    axes[1].axhline(y.mean(), color="#999", ls=":", lw=1)
    fig.tight_layout()
    return _save(fig, name)


def pooled_confusion(sd, preds, m):
    pred = np.zeros(len(sd.d), int)
    for tr, te in sd.folds:
        pred[te] = topk_pred(preds[m][te], sd.y[tr].mean())
    return confusion_matrix(sd.y, pred, labels=[0, 1]), pred


def confusion_grid(sd, preds, show, name="video_03_confusion_matrices.png"):
    fig, axes = plt.subplots(1, len(show), figsize=(4.25 * len(show), 4.2))
    for ax, m in zip(axes, show):
        cm, pred = pooled_confusion(sd, preds, m)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 13},
                    xticklabels=["pred no goal", "pred goal"], yticklabels=["true no goal", "true goal"])
        tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
        ax.set_title(f"{m}\nprecision {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f}, "
                     f"F1 {f1_score(sd.y, pred):.2f}", fontsize=8.5)
    fig.suptitle("Confusion matrices, pooled over folds, prevalence-matched threshold (top ~14% of each test fold flagged)",
                 y=1.04, fontsize=11)
    fig.tight_layout()
    return _save(fig, name)


def calibration_brier(y, preds, pooled, show, name="video_04_calibration_brier.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.plot([0, 0.8], [0, 0.8], color="#bbb", ls="--", lw=1, label="perfect")
    for m in show:
        fr, mp = calibration_curve(y, preds[m], n_bins=6, strategy="quantile")
        ax.plot(mp, fr, "o-", color=N.COLOR[m], lw=2, ms=5, label=f"{m} (Brier {pooled[m]['Brier']:.3f})")
    ax.set(xlabel="mean predicted probability (quantile bins)", ylabel="observed goal rate",
           title="Reliability curve (pooled out-of-fold)")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    bs = pd.Series({m: pooled[m]["Brier"] for m in ORDER1})
    ax.barh(range(len(bs)), bs.values, color=[N.COLOR[m] for m in bs.index])
    ax.set_yticks(range(len(bs)))
    ax.set_yticklabels([SHORT[m].replace("\n", " ") for m in bs.index])
    for i, v in enumerate(bs.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Brier score (lower is better)", title="Brier score (pooled)", xlim=(0, bs.max() * 1.18))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, name)


# ----------------------------------------------------------------------------- hybrid models (notebook 02)
def auc_ap_with_ci(y, preds, boot, models, name="hybrid_01_auc_ap_with_ci.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
    for ax, (title, kind, fn, base) in zip(axes, [("ROC-AUC (pooled out-of-fold)", "AUC", roc_auc_score, 0.5),
                                                  ("Average precision (pooled out-of-fold)", "AP", average_precision_score, y.mean())]):
        for i, m in enumerate(models):
            v = fn(y, preds[m])
            lo, hi = pct(boot[kind][m])
            ax.barh(i, v, color=N.ROLE_COLOR[N.ROLE[m]], height=0.62, alpha=0.95 if N.ROLE[m] != N.REF else 0.75)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], color="#222", capsize=3, lw=1.2, fmt="none")
            ax.text(max(hi, v) + 0.012, i, f"{v:.2f}", va="center", fontsize=9)
        ax.axvline(base, color="#555", ls=":", lw=1)
        ax.text(base, 1.005, f"no skill {base:.2f}", fontsize=8, color="#555", ha="center", va="bottom", transform=ax.get_xaxis_transform())
        ax.set_title(title, pad=20)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.0 if kind == "AUC" else 0.9)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models, fontsize=9)
    axes[0].invert_yaxis()
    fig.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in N.ROLE_COLOR.items()], loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.55, -0.06), frameon=False)
    fig.suptitle("Vision models (blue) and hybrid models (red) vs reference baselines (grey); whiskers = 95% match-bootstrap CI",
                 y=1.06, fontsize=12)
    fig.tight_layout()
    return _save(fig, name)


def paired_differences(pair_tbl, name="hybrid_02_paired_differences.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    ylab = []
    for ax, kind in zip(axes, ["AUC", "AP"]):
        sub = pair_tbl[pair_tbl.metric == kind].reset_index(drop=True)
        for i, r in sub.iterrows():
            lo, hi = [float(t) for t in r["95% CI"].strip("[]").split(",")]
            col = {"Q1": "#C8553D", "Q2": "#5B6770", "Q3": "#7A4E9C"}[r.question]
            ax.errorbar(r["difference"], i, xerr=[[r["difference"] - lo], [hi - r["difference"]]], fmt="o", color=col, capsize=4, ms=7, lw=1.8)
        ax.axvline(0, color="#444", lw=1)
        ax.set_xlabel(f"difference in {kind}  (95% match-bootstrap CI)")
        ax.set_title(f"Paired differences: {kind}")
        ax.grid(axis="y", visible=False)
        ylab = [f"{r.question}: {r.comparison}" for _, r in sub.iterrows()]
    axes[0].set_yticks(range(len(ylab)))
    axes[0].set_yticklabels(ylab, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Q1 hybrid vs video-only | Q2 geometry-only vs xG | Q3 hybrid vs geometry-only", y=1.03, fontsize=11)
    fig.tight_layout()
    return _save(fig, name)


def hybrid_calibration(y, preds, name="hybrid_03_calibration.png"):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 0.8], [0, 0.8], color="#bbb", ls="--", lw=1)
    for m, c in [(N.MEANPOOL, "#3F6C9B"), (N.HYBRID, "#C8553D"), (N.GEO_FULL, "#5B9A8B"), (N.XG, "#333333")]:
        fr, mp = calibration_curve(y, preds[m], n_bins=6, strategy="quantile")
        ax.plot(mp, fr, "o-", color=c, lw=2, ms=5, label=f"{m.split(' (')[0]} (Brier {brier_score_loss(y, preds[m]):.3f})")
    ax.set(xlabel="mean predicted probability (quantile bins)", ylabel="observed goal rate",
           title="Hybrid-model reliability (pooled out-of-fold)")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    return _save(fig, name)
