"""
Shared, leakage-aware helpers for the analysis scripts (CPU only).

  * load_pair()        : read one merged parquet (model x dataset), drop reference clips / NaNs
  * derive_groups()    : speaker groups (>=10 speakers) -> sentence groups (EmoFake) -> None (random folds)
  * make_folds()       : StratifiedGroupKFold when groups exist, else StratifiedKFold (and says which)
  * oof_scores()       : out-of-fold logistic fusion scores
  * lodo_scores()      : train on OTHER datasets of the same model, score the held-out dataset
  * cluster_boot_delta : paired cluster-bootstrap CI for a metric difference between two score vectors
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
CUES4 = ["norm_tv", "norm_qv", "dfa_alpha", "teo_rough"]  # no Fisher-Rao: its reference is dataset-specific
UNKNOWN = {"", "unknown", "none", "nan", "bonafide"}

_SENT_RE = re.compile(r"(\d{6})(?!.*\d{6})")


# ----------------------------------------------------------------------------- metrics
def eer_pct(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[i] + fnr[i]) * 100.0)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def eer_threshold(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(np.asarray(y, dtype=int), np.asarray(s, dtype=float))
    i = int(np.nanargmin(np.abs((1.0 - tpr) - fpr)))
    return float(thr[i])


# ----------------------------------------------------------------------------- data
def load_pair(fp: str, extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()
    need = ["spoof_base", "spoof_nonpad", "spoof_active"] + PHYS_COLS + list(extra_cols)
    need = [c for c in need if c in df.columns]
    df = df.dropna(subset=need).reset_index(drop=True)
    df["group"], df.attrs["group_kind"] = derive_groups(df)
    return df


def derive_groups(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    """Return (group id per clip, kind). kind in {'speaker','sentence','none'}."""
    if "speaker" in df.columns:
        spk = df["speaker"].astype(str)
        ok = ~spk.str.lower().isin(UNKNOWN)
        if ok.mean() > 0.95 and spk[ok].nunique() >= 10:
            return spk, "speaker"
    if "utt_id" in df.columns:
        m = df["utt_id"].astype(str).map(lambda u: (_SENT_RE.search(u).group(1) if _SENT_RE.search(u) else None))
        if m.notna().mean() > 0.9 and m.nunique() >= 10:
            return m.fillna("na").astype(str), "sentence"
    return pd.Series(np.arange(len(df)).astype(str), index=df.index), "none"


# ----------------------------------------------------------------------------- CV / fusion
def make_folds(y: np.ndarray, groups: Optional[np.ndarray], kind: str, n_splits: int = 5, seed: int = 42):
    y = np.asarray(y, dtype=int)
    if kind != "none" and groups is not None:
        ng = len(np.unique(groups))
        k = max(2, min(n_splits, ng))
        try:
            return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
        except ValueError:
            pass
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _fit(X, y, C):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X), y)
    return sc, clf


def oof_scores(X: np.ndarray, y: np.ndarray, folds, C: float = 0.5) -> np.ndarray:
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=int)
    out = np.zeros(len(y))
    for tr, te in folds:
        sc, clf = _fit(X[tr], y[tr], C)
        out[te] = clf.decision_function(sc.transform(X[te]))
    return out


def lodo_scores(train_dfs: List[pd.DataFrame], test_df: pd.DataFrame, cols: Sequence[str], C: float = 0.5) -> np.ndarray:
    """Zero-target transfer: fit on other datasets (each dataset weighted equally), score the held-out one."""
    Xs, ys, ws = [], [], []
    for d in train_dfs:
        Xs.append(d[list(cols)].values.astype(np.float64))
        ys.append(d["label"].values.astype(int))
        ws.append(np.full(len(d), 1.0 / len(d)))
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(np.nan_to_num(X)), y, sample_weight=w * len(w))
    Xt = np.nan_to_num(test_df[list(cols)].values.astype(np.float64))
    return clf.decision_function(sc.transform(Xt))


# ----------------------------------------------------------------------------- bootstrap
def _cluster_index(groups: Optional[np.ndarray], n: int):
    if groups is None:
        return None
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    return [order[bounds[k]:bounds[k + 1]] for k in range(len(uniq))]


def cluster_boot(y: np.ndarray, scores: Dict[str, np.ndarray], groups: Optional[np.ndarray], metric=eer_pct,
                 n_boot: int = 300, seed: int = 0) -> Dict[str, np.ndarray]:
    """Cluster (by group) bootstrap draws of `metric` for several score vectors on the SAME resamples."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    n = len(y)
    members = _cluster_index(groups, n)
    draws = {k: [] for k in scores}
    for _ in range(n_boot):
        if members is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[p] for p in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        for k, s in scores.items():
            draws[k].append(metric(y[idx], np.asarray(s)[idx]))
    return {k: np.asarray(v) for k, v in draws.items()}


def ci(draws: np.ndarray) -> Tuple[float, float]:
    d = draws[np.isfinite(draws)]
    if len(d) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def paired_delta(y, s_ref, s_new, groups, metric=eer_pct, n_boot: int = 300, seed: int = 0) -> Dict[str, float]:
    """delta = metric(new) - metric(ref); negative EER delta = improvement. Cluster-bootstrap CI + two-sided p."""
    pt = metric(y, s_new) - metric(y, s_ref)
    dr = cluster_boot(y, {"r": s_ref, "n": s_new}, groups, metric, n_boot, seed)
    d = dr["n"] - dr["r"]
    lo, hi = ci(d)
    p = float(2 * min((d >= 0).mean(), (d <= 0).mean())) if len(d) else float("nan")
    return {"delta": float(pt), "ci_lo": lo, "ci_hi": hi, "p": min(1.0, p), "n_boot": int(len(d))}


def cohens_d(real: np.ndarray, fake: np.ndarray) -> float:
    r, f = real[np.isfinite(real)], fake[np.isfinite(fake)]
    if len(r) < 3 or len(f) < 3:
        return float("nan")
    pv = ((len(r) - 1) * r.var(ddof=1) + (len(f) - 1) * f.var(ddof=1)) / max(1, len(r) + len(f) - 2)
    return float((f.mean() - r.mean()) / (np.sqrt(pv) + 1e-12))
