"""Metrics, prior correction, prevalence-matched thresholds and match-level bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def prior_correct(p, pi):
    """Undo the prior shift caused by class-weighted training: logit(p) + log(pi / (1 - pi))."""
    return sigmoid(logit(p) + np.log(pi / (1 - pi)))


def topk_pred(s, prev):
    """Prevalence-matched threshold: flag the top `prev` fraction of clips (label-free, works for any score)."""
    if np.ptp(s) == 0:
        return np.zeros(len(s), int)
    k = max(1, int(round(prev * len(s))))
    pred = np.zeros(len(s), int)
    pred[np.argsort(-s, kind="stable")[:k]] = 1
    return pred


def fold_metrics(yt, p, prev) -> dict:
    pred = topk_pred(p, prev)
    ok = len(set(yt)) > 1
    return dict(F1=f1_score(yt, pred, zero_division=0),
                ROC_AUC=roc_auc_score(yt, p) if ok else np.nan,
                AP=average_precision_score(yt, p) if ok else np.nan,
                Brier=brier_score_loss(yt, np.clip(p, 0, 1)))


def per_fold_table(sd, preds: dict, models: list) -> pd.DataFrame:
    rows = []
    for m in models:
        for k, (tr, te) in enumerate(sd.folds, 1):
            rows.append(dict(model=m, fold=k, **fold_metrics(sd.y[te], preds[m][te], sd.y[tr].mean())))
    return pd.DataFrame(rows)


def pooled_metrics(y, preds: dict, models: list) -> dict:
    return {m: dict(AUC=roc_auc_score(y, preds[m]), AP=average_precision_score(y, preds[m]),
                    Brier=brier_score_loss(y, preds[m])) for m in models}


def match_bootstrap(y, groups, preds: dict, models: list, n_boot: int, seed: int) -> dict:
    """Resample whole MATCHES with replacement. The same resamples are used for every model, so differences
    between models are paired. Returns {"AUC": {model: array}, "AP": {model: array}, "base": array}."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    gi = {g: np.where(groups == g)[0] for g in ug}
    out = {"AUC": {m: [] for m in models}, "AP": {m: [] for m in models}, "base": []}
    for _ in range(n_boot):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if y[idx].sum() < 2:
            continue
        out["base"].append(y[idx].mean())
        for m in models:
            out["AUC"][m].append(roc_auc_score(y[idx], preds[m][idx]))
            out["AP"][m].append(average_precision_score(y[idx], preds[m][idx]))
    out["AUC"] = {m: np.array(v) for m, v in out["AUC"].items()}
    out["AP"] = {m: np.array(v) for m, v in out["AP"].items()}
    out["base"] = np.array(out["base"])
    return out


def pct(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


def paired_difference(y, preds, boot, a, b, kind):
    """(point estimate, (lo, hi), P(diff > 0)) for model a minus model b on AUC or AP."""
    f = roc_auc_score if kind == "AUC" else average_precision_score
    dd = boot[kind][a] - boot[kind][b]
    return f(y, preds[a]) - f(y, preds[b]), pct(dd), float(np.mean(dd > 0))
