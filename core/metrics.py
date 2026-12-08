from typing import Dict, Tuple

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def compute_eer_auroc(y_true_spoof: np.ndarray, spoof_scores: np.ndarray) -> Tuple[float, float]:
    """Compute EER (%) and AUROC where y_true_spoof=1 is spoof and higher score = more spoof."""
    y = np.asarray(y_true_spoof, dtype=int)
    s = np.asarray(spoof_scores, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    auroc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)
    return eer, auroc


def bootstrap_eer_ci(
    y_true_spoof: np.ndarray,
    spoof_scores: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric 95% confidence interval for EER (%) and AUROC."""
    eer, auroc = compute_eer_auroc(y_true_spoof, spoof_scores)
    rng = np.random.default_rng(seed)
    n = len(y_true_spoof)
    eers, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true_spoof[idx])) < 2:
            continue
        e, a = compute_eer_auroc(y_true_spoof[idx], spoof_scores[idx])
        eers.append(e)
        aucs.append(a)
    return {
        "eer": eer,
        "eer_ci_lo": float(np.percentile(eers, 2.5)) if eers else float("nan"),
        "eer_ci_hi": float(np.percentile(eers, 97.5)) if eers else float("nan"),
        "auroc": auroc,
        "auroc_ci_lo": float(np.percentile(aucs, 2.5)) if aucs else float("nan"),
        "auroc_ci_hi": float(np.percentile(aucs, 97.5)) if aucs else float("nan"),
    }


def cue_separation_stats(real_vals: np.ndarray, fake_vals: np.ndarray) -> Dict[str, float]:
    """Compute Real/Fake means, stds, Cohen's d, and two-sided Mann-Whitney U p-value."""
    rv = np.asarray(real_vals, dtype=float)
    fv = np.asarray(fake_vals, dtype=float)
    rv = rv[np.isfinite(rv)]
    fv = fv[np.isfinite(fv)]
    if len(rv) < 2 or len(fv) < 2:
        return {"real_mean": float("nan"), "fake_mean": float("nan"), "cohens_d": float("nan"), "p_value": float("nan")}
    pooled_var = ((len(rv) - 1) * rv.var(ddof=1) + (len(fv) - 1) * fv.var(ddof=1)) / max(1, len(rv) + len(fv) - 2)
    d = float((fv.mean() - rv.mean()) / (np.sqrt(pooled_var) + 1e-8))
    _, p = mannwhitneyu(rv, fv, alternative="two-sided")
    return {
        "real_mean": float(rv.mean()),
        "real_std": float(rv.std(ddof=1)),
        "fake_mean": float(fv.mean()),
        "fake_std": float(fv.std(ddof=1)),
        "cohens_d": d,
        "p_value": float(p),
        "n_real": int(len(rv)),
        "n_fake": int(len(fv)),
    }


def evaluate_5fold_calibration(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 0.5,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Strict out-of-fold logistic calibration (zero leakage, 6 total parameters for ProSDD + 5 cues)."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=int)
    oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=500, random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.decision_function(sc.transform(X[te]))
    eer, auroc = compute_eer_auroc(y, oof)
    return oof, eer, auroc
