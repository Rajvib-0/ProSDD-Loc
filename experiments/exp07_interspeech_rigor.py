"""
Interspeech/ICASSP Rigor Suite (exp07) — Zero-Leakage CPU Evaluation:
  Exp 01 (A1/A2/A3 + F): M1..M5 comparison (EER, AUROC, AUPRC, F1, Brier, ECE, LogLoss, paired bootstrap)
  Exp 02 (B1..B4):       4-Quadrant (TP/FN/FP/TN) analysis + leakage-free Rescue AUROC/AUPRC with 95% CIs
  Exp 03 (C1 + C3):      Utterance-disjoint Leave-One-Dataset-Out (LODO) + domain-specific cue weights
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
BENCHMARKS = [
    ("prosdd_asv19__asv19_la.parquet", "ASV19 LA", "asv19_la"),
    ("prosdd_asv19__emofake.parquet", "EmoFake (ASV19)", "emofake"),
    ("prosdd_asv5__emofake.parquet", "EmoFake (ASV5)", "emofake"),
    ("prosdd_asv19__inthewild.parquet", "In-the-Wild", "inthewild"),
    ("prosdd_asv19__asv5.parquet", "ASVspoof 5", "asv5"),
]


def compute_eer_and_thr(y_true: np.ndarray, scores: np.ndarray):
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = 0.5 * (fpr[idx] + fnr[idx]) * 100.0
    return float(eer), float(thr[idx])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - probs[mask].mean())
    return float(ece)


def oof_logistic(X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    """Strictly leakage-free 5-fold OOF probabilities, logits, and EER-thresholded predictions."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(y), dtype=np.float64)
    oof_logit = np.zeros(len(y), dtype=np.float64)
    oof_pred = np.zeros(len(y), dtype=int)
    coefs = []

    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(Xtr, y[tr])

        p_tr = clf.predict_proba(Xtr)[:, 1]
        _, thr_tr = compute_eer_and_thr(y[tr], p_tr)

        oof_prob[va] = clf.predict_proba(Xva)[:, 1]
        oof_logit[va] = clf.decision_function(Xva)
        oof_pred[va] = (oof_prob[va] >= thr_tr).astype(int)
        coefs.append(clf.coef_[0])

    return oof_prob, oof_logit, oof_pred, np.mean(coefs, axis=0)


def eval_metrics(y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    eer, _ = compute_eer_and_thr(y, prob)
    return {
        "eer": eer,
        "auroc": float(roc_auc_score(y, prob)),
        "auprc": float(average_precision_score(y, prob)),
        "f1": float(f1_score(y, pred)),
        "brier": float(brier_score_loss(y, prob)),
        "ece": compute_ece(y, prob),
        "logloss": float(log_loss(y, np.clip(prob, 1e-7, 1 - 1e-7))),
    }


def paired_bootstrap_eer(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 300):
    """Paired bootstrap test for delta EER = EER(b) - EER(a). Negative = b is better."""
    rng = np.random.default_rng(42)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        ea, _ = compute_eer_and_thr(y[idx], s_a[idx])
        eb, _ = compute_eer_and_thr(y[idx], s_b[idx])
        diffs.append(eb - ea)
    diffs = np.array(diffs)
    p_val = float(np.mean(diffs >= 0.0))  # one-sided: is b strictly lower EER than a?
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), p_val


def bootstrap_auroc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 500):
    rng = np.random.default_rng(42)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_clean(fp: str) -> pd.DataFrame:
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()
    return df.dropna(subset=["spoof_base", "spoof_active"] + PHYS_COLS).reset_index(drop=True)


def main():
    merged_dir = "results/merged"
    dfs = {}
    for fn, name, dom in BENCHMARKS:
        fp = os.path.join(merged_dir, fn)
        if os.path.exists(fp):
            dfs[name] = (load_clean(fp), dom)

    summary = {"exp01_models": {}, "exp01_ablation": {}, "exp02_rescue": {}, "exp03_lodo": {}, "exp03_cue_weights": {}}

    # =========================================================================
    # EXP 01 & EXP 02: Per-Benchmark Leakage-Free Models, Ablation & Rescue
    # =========================================================================
    print("=" * 88)
    print("EXP 01 (A1/A2/A3 + F): LEAKAGE-FREE COMPARATIVE PREDICTION & LEAVE-ONE-CUE-OUT")
    print("=" * 88)

    for name, (df, _) in dfs.items():
        y = df["label"].values.astype(int)
        X_base = df[["spoof_base"]].values
        X_act = df[["spoof_active"]].values
        X_phys = df[PHYS_COLS].values
        X_full = np.column_stack([X_act, X_phys])

        p_m1, _, pred_m1, _ = oof_logistic(X_base, y)
        p_m2, _, pred_m2, _ = oof_logistic(X_act, y)
        p_m3, logit_m3, pred_m3, _ = oof_logistic(X_phys, y)
        p_m4, _, pred_m4, coef_m4 = oof_logistic(X_full, y)

        m1, m2, m3, m4 = eval_metrics(y, p_m1, pred_m1), eval_metrics(y, p_m2, pred_m2), eval_metrics(y, p_m3, pred_m3), eval_metrics(y, p_m4, pred_m4)
        d_eer, ci_lo, ci_hi, p_boot = paired_bootstrap_eer(y, p_m2, p_m4)

        summary["exp01_models"][name] = {"M1_base": m1, "M2_active": m2, "M3_phys": m3, "M4_full": m4,
                                         "M4_vs_M2_delta_eer": [d_eer, ci_lo, ci_hi], "M4_vs_M2_p": p_boot}
        summary["exp03_cue_weights"][name] = {c: float(w) for c, w in zip(PHYS_COLS, coef_m4[1:])}

        print(f"\n--- {name} (n={len(df):,}) ---")
        print(f"  {'Model':<16} | {'EER%':>6} | {'AUROC':>6} | {'AUPRC':>6} | {'F1':>6} | {'Brier':>6} | {'ECE':>6} | {'LogLoss':>7}")
        for tag, m in [("M1 Base", m1), ("M2 Active", m2), ("M3 Phys-Only", m3), ("M4 Neural+Phys", m4)]:
            print(f"  {tag:<16} | {m['eer']:6.2f} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | {m['f1']:6.4f} | {m['brier']:6.4f} | {m['ece']:6.4f} | {m['logloss']:7.4f}")
        print(f"  Paired Bootstrap (M4 vs M2): dEER = {d_eer:+.2f}% [{ci_lo:+.2f}, {ci_hi:+.2f}], p = {p_boot:.4f}")

        # A3: Leave-one-cue-out
        abl = {}
        abl_str = []
        for idx, col in enumerate(PHYS_COLS):
            keep = [c for i, c in enumerate(PHYS_COLS) if i != idx]
            X_sub = np.column_stack([X_act, df[keep].values])
            p_sub, _, pred_sub, _ = oof_logistic(X_sub, y)
            ms = eval_metrics(y, p_sub, pred_sub)
            abl[f"wo_{col}"] = {"dEER": ms["eer"] - m4["eer"], "dLogLoss": ms["logloss"] - m4["logloss"]}
            abl_str.append(f"-{col}:{ms['eer']-m4['eer']:+.2f}%")
        summary["exp01_ablation"][name] = abl
        print("  Leave-1-Cue-Out dEER (+ means cue helped): " + " | ".join(abl_str))

        # EXP 02: Leakage-Free 4-Quadrant & Error-Slice Rescue (pred_m1 is strictly OOF!)
        err_mask = pred_m1 != y
        y_err, s_err = y[err_mask], logit_m3[err_mask]
        n_fp = int(((y == 0) & err_mask).sum())
        n_fn = int(((y == 1) & err_mask).sum())
        if n_fp > 5 and n_fn > 5:
            r_auroc = float(roc_auc_score(y_err, s_err))
            r_auprc = float(average_precision_score(y_err, s_err))
            r_lo, r_hi = bootstrap_auroc_ci(y_err, s_err)
        else:
            r_auroc, r_auprc, r_lo, r_hi = np.nan, np.nan, np.nan, np.nan

        quads = {}
        for qname, qmask in [("TP", (y == 1) & (pred_m1 == 1)), ("FN", (y == 1) & (pred_m1 == 0)),
                             ("FP", (y == 0) & (pred_m1 == 1)), ("TN", (y == 0) & (pred_m1 == 0))]:
            quads[qname] = {"n": int(qmask.sum()), **{c: float(df.loc[qmask, c].mean()) for c in PHYS_COLS}}

        summary["exp02_rescue"][name] = {
            "n_err": int(err_mask.sum()), "n_fp": n_fp, "n_fn": n_fn,
            "rescue_auroc": r_auroc, "rescue_ci95": [r_lo, r_hi], "rescue_auprc": r_auprc,
            "quadrants": quads,
        }

    print("\n" + "=" * 88)
    print("EXP 02 (B1..B4): LEAKAGE-FREE ERROR-SLICE RESCUE & 4-QUADRANT SUMMARY")
    print("=" * 88)
    print(f"  {'Benchmark':<16} | {'n_err':>5} (FP/FN)      | {'Rescue AUROC [95% CI]':<24} | {'AUPRC':>6}")
    for name, r in summary["exp02_rescue"].items():
        ci_s = f"{r['rescue_auroc']:.4f} [{r['rescue_ci95'][0]:.3f}, {r['rescue_ci95'][1]:.3f}]"
        print(f"  {name:<16} | {r['n_err']:5d} ({r['n_fp']:4d}/{r['n_fn']:4d}) | {ci_s:<24} | {r['rescue_auprc']:6.4f}")

    # =========================================================================
    # EXP 03 (C1): UTTERANCE-DISJOINT LEAVE-ONE-DATASET-OUT (LODO)
    # =========================================================================
    print("\n" + "=" * 88)
    print("EXP 03 (C1): UTTERANCE-DISJOINT LEAVE-ONE-DATASET-OUT (LODO) GENERALIZATION")
    print("=" * 88)
    print(f"  {'Held-Out Dataset':<16} | {'Base EER%':>9} | {'Active EER%':>11} | {'LODO ProSDD-Loc':>15} | {'dEER vs Base':>12}")

    asv19_keys = [k for k in dfs.keys() if "ASV5" not in k]
    for test_name, (df_te, te_dom) in dfs.items():
        # Train ONLY on disjoint domains (never include the same EmoFake utterances!)
        tr_parts, tr_weights = [], []
        for tr_name in asv19_keys:
            df_tr, tr_dom = dfs[tr_name]
            if tr_dom == te_dom:
                continue
            tr_parts.append(df_tr)
            # Dataset-balanced weights so ASV19 LA (71k) doesn't drown out EmoFake (17k)
            tr_weights.append(np.full(len(df_tr), 1.0 / len(df_tr)))

        df_train = pd.concat(tr_parts, ignore_index=True)
        w_train = np.concatenate(tr_weights)

        X_tr = np.column_stack([df_train["spoof_active"].values, df_train[PHYS_COLS].values])
        y_tr = df_train["label"].values.astype(int)
        X_te = np.column_stack([df_te["spoof_active"].values, df_te[PHYS_COLS].values])
        y_te = df_te["label"].values.astype(int)

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_tr_s, y_tr, sample_weight=w_train)
        p_lodo = clf.predict_proba(X_te_s)[:, 1]

        eer_base, _ = compute_eer_and_thr(y_te, df_te["spoof_base"].values)
        eer_act, _ = compute_eer_and_thr(y_te, df_te["spoof_active"].values)
        eer_lodo, _ = compute_eer_and_thr(y_te, p_lodo)

        summary["exp03_lodo"][test_name] = {"eer_base": eer_base, "eer_active": eer_act, "eer_lodo": eer_lodo, "delta_vs_base": eer_lodo - eer_base}
        print(f"  {test_name:<16} | {eer_base:8.2f}% | {eer_act:10.2f}% | {eer_lodo:14.2f}% | {eer_lodo - eer_base:+11.2f}%")

    print("\n" + "=" * 88)
    print("EXP 03 (C3): DOMAIN-SPECIFIC STANDARDIZED CUE WEIGHTS (M4 FULL MODEL)")
    print("=" * 88)
    print(f"  {'Benchmark':<16} | " + " | ".join(f"{c:>10}" for c in PHYS_COLS))
    for name, wdict in summary["exp03_cue_weights"].items():
        print(f"  {name:<16} | " + " | ".join(f"{wdict[c]:+10.3f}" for c in PHYS_COLS))

    out_fp = os.path.join(merged_dir, "summary_exp07_rigor.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[exp07] Saved full rigor summary -> {out_fp}")


if __name__ == "__main__":
    main()
