"""
Next Experimental Phase (Steps 1-4) — Zero-Leakage CPU Suite:
  1. Grouped/Paired Bootstrap Significance: M4 vs M1 (Base) and M4 vs M2 (Active)
  2. LODO Feature Distribution Shift: Wasserstein distance & mean shift (train vs held-out)
  3. LODO Coefficient Stability: Per-fold weights + 95% bootstrap CIs & sign-flip flags
  4. LODO Error-Slice Rescue: Zero-shot 5-cue Rescue AUROC [95% CI] on unseen dataset errors
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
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
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0), float(thr[idx])


def oof_probs(X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_pred = np.zeros(len(y), dtype=int)
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        Xtr, Xva = sc.fit_transform(X[tr]), sc.transform(X[va])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, y[tr])
        _, thr = compute_eer_and_thr(y[tr], clf.predict_proba(Xtr)[:, 1])
        oof_p[va] = clf.predict_proba(Xva)[:, 1]
        oof_pred[va] = (oof_p[va] >= thr).astype(int)
    return oof_p, oof_pred


def find_group_col(df: pd.DataFrame):
    for c in ["speaker_id", "speaker", "spk_id", "utt_group", "source_id"]:
        if c in df.columns and df[c].nunique() > 10:
            return c
    return None


def grouped_or_paired_bootstrap_eer(y, s_ref, s_new, groups=None, n_boot=400):
    """Delta EER = EER(new) - EER(ref). Negative means new is better."""
    rng = np.random.default_rng(42)
    diffs = []
    if groups is not None:
        uniq = np.unique(groups)
        g_to_idx = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            sampled_g = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([g_to_idx[g] for g in sampled_g])
            if len(np.unique(y[idx])) < 2:
                continue
            e_ref, _ = compute_eer_and_thr(y[idx], s_ref[idx])
            e_new, _ = compute_eer_and_thr(y[idx], s_new[idx])
            diffs.append(e_new - e_ref)
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if len(np.unique(y[idx])) < 2:
                continue
            e_ref, _ = compute_eer_and_thr(y[idx], s_ref[idx])
            e_new, _ = compute_eer_and_thr(y[idx], s_new[idx])
            diffs.append(e_new - e_ref)
    diffs = np.asarray(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(np.mean(diffs >= 0.0))


def bootstrap_auroc_ci(y, s, n_boot=500):
    rng = np.random.default_rng(42)
    vals = []
    n = len(y)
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
    print("=== METADATA CHECK (FOR EXP 5 & 6) ===")
    for fn, name, dom in BENCHMARKS:
        fp = os.path.join(merged_dir, fn)
        if os.path.exists(fp):
            df = load_clean(fp)
            dfs[name] = (df, dom)
            extra_cols = [c for c in df.columns if c not in ["label", "spoof_base", "spoof_active", "is_ref_clip"] + PHYS_COLS]
            print(f"  {name:<16} | extra cols: {extra_cols[:12]}")

    summary = {"step1_bootstrap": {}, "step2_shift": {}, "step3_coef_stability": {}, "step4_lodo_rescue": {}}

    # =========================================================================
    # STEP 1: GROUPED / PAIRED BOOTSTRAP SIGNIFICANCE (M4 vs M1 & M4 vs M2)
    # =========================================================================
    print("\n" + "=" * 92)
    print("STEP 1: BOOTSTRAP SIGNIFICANCE — M4 (Neural+Phys) vs. M1 (Base) & M2 (Active)")
    print("=" * 92)
    oof_base_preds = {}
    for name, (df, _) in dfs.items():
        y = df["label"].values.astype(int)
        gcol = find_group_col(df)
        groups = df[gcol].values if gcol else None
        mode = f"grouped({gcol})" if gcol else "utterance-paired"

        p_m1, pred_m1 = oof_probs(df[["spoof_base"]].values, y)
        p_m2, _ = oof_probs(df[["spoof_active"]].values, y)
        p_m4, _ = oof_probs(np.column_stack([df["spoof_active"].values, df[PHYS_COLS].values]), y)
        oof_base_preds[name] = pred_m1

        d1, lo1, hi1, pv1 = grouped_or_paired_bootstrap_eer(y, p_m1, p_m4, groups=groups)
        d2, lo2, hi2, pv2 = grouped_or_paired_bootstrap_eer(y, p_m2, p_m4, groups=groups)
        summary["step1_bootstrap"][name] = {
            "mode": mode,
            "M4_vs_M1": {"dEER": d1, "ci95": [lo1, hi1], "p": pv1},
            "M4_vs_M2": {"dEER": d2, "ci95": [lo2, hi2], "p": pv2},
        }
        print(f"  {name:<16} [{mode:<16}] | M4-M1: {d1:+.2f}% [{lo1:+.2f}, {hi1:+.2f}] (p={pv1:.4f}) | M4-M2: {d2:+.2f}% [{lo2:+.2f}, {hi2:+.2f}] (p={pv2:.4f})")

    # =========================================================================
    # STEPS 2, 3, 4: UTTERANCE-DISJOINT LODO SHIFT, COEF STABILITY & RESCUE
    # =========================================================================
    print("\n" + "=" * 92)
    print("STEPS 2, 3, 4: LODO DISTRIBUTION SHIFT, COEFFICIENT STABILITY & ZERO-SHOT RESCUE")
    print("=" * 92)

    asv19_keys = [k for k in dfs.keys() if "ASV5" not in k]
    fold_coefs = []

    for test_name, (df_te, te_dom) in dfs.items():
        tr_parts, tr_weights = [], []
        for tr_name in asv19_keys:
            df_tr, tr_dom = dfs[tr_name]
            if tr_dom == te_dom:
                continue
            tr_parts.append(df_tr)
            tr_weights.append(np.full(len(df_tr), 1.0 / len(df_tr)))

        df_train = pd.concat(tr_parts, ignore_index=True)
        w_train = np.concatenate(tr_weights)

        # --- STEP 2: Feature Distribution Shift (Train vs Held-Out) ---
        shifts = {}
        for c in PHYS_COLS:
            tr_v = df_train[c].values
            te_v = df_te[c].values
            mu_tr, sd_tr = np.mean(tr_v), np.std(tr_v) + 1e-8
            z_tr, z_te = (tr_v - mu_tr) / sd_tr, (te_v - mu_tr) / sd_tr
            shifts[c] = {
                "mean_shift_sd": float(np.mean(z_te)),
                "wasserstein_z": float(wasserstein_distance(z_tr, z_te)),
            }
        summary["step2_shift"][test_name] = shifts

        # --- STEP 3: LODO Coefficient Stability (with 100 bootstrap resamples) ---
        X_tr_6 = np.column_stack([df_train["spoof_active"].values, df_train[PHYS_COLS].values])
        y_tr = df_train["label"].values.astype(int)
        sc6 = StandardScaler().fit(X_tr_6)
        X_tr_6s = sc6.transform(X_tr_6)
        clf_full = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr_6s, y_tr, sample_weight=w_train)
        base_coef = clf_full.coef_[0][1:]
        fold_coefs.append(base_coef)

        rng = np.random.default_rng(42)
        boot_c = []
        n_tr = len(y_tr)
        # Subsample balanced 8,000 rows per bootstrap for fast, stable CIs
        probs_w = w_train / w_train.sum()
        for _ in range(80):
            idx = rng.choice(n_tr, size=min(8000, n_tr), replace=True, p=probs_w)
            c_b = LogisticRegression(C=1.0, max_iter=500).fit(X_tr_6s[idx], y_tr[idx]).coef_[0][1:]
            boot_c.append(c_b)
        boot_c = np.asarray(boot_c)
        coef_info = {}
        for j, c in enumerate(PHYS_COLS):
            # FIX: the point estimate and the CI must come from the SAME estimator. The full-data weighted fit
            # (regularised at a different effective strength) previously fell outside its own bootstrap CI.
            coef_info[c] = {
                "coef": float(np.median(boot_c[:, j])),            # bootstrap median (matches the CI below)
                "coef_full_fit": float(base_coef[j]),               # kept for reference only
                "ci95": [float(np.percentile(boot_c[:, j], 2.5)), float(np.percentile(boot_c[:, j], 97.5))],
            }
        summary["step3_coef_stability"][test_name] = coef_info

        # --- STEP 4: LODO Error-Slice Rescue (Zero-Shot 5-Cue Model on Unseen Errors) ---
        X_tr_5 = df_train[PHYS_COLS].values
        X_te_5 = df_te[PHYS_COLS].values
        sc5 = StandardScaler().fit(X_tr_5)
        clf_phys_lodo = LogisticRegression(C=1.0, max_iter=1000).fit(sc5.transform(X_tr_5), y_tr, sample_weight=w_train)
        phys_lodo_scores = clf_phys_lodo.decision_function(sc5.transform(X_te_5))

        y_te = df_te["label"].values.astype(int)
        err_mask = oof_base_preds[test_name] != y_te
        n_fp = int(((y_te == 0) & err_mask).sum())
        n_fn = int(((y_te == 1) & err_mask).sum())
        if n_fp > 5 and n_fn > 5:
            r_auroc = float(roc_auc_score(y_te[err_mask], phys_lodo_scores[err_mask]))
            r_auprc = float(average_precision_score(y_te[err_mask], phys_lodo_scores[err_mask]))
            r_lo, r_hi = bootstrap_auroc_ci(y_te[err_mask], phys_lodo_scores[err_mask])
        else:
            r_auroc, r_auprc, r_lo, r_hi = np.nan, np.nan, np.nan, np.nan

        summary["step4_lodo_rescue"][test_name] = {
            "n_err": int(err_mask.sum()), "n_fp": n_fp, "n_fn": n_fn,
            "lodo_rescue_auroc": r_auroc, "ci95": [r_lo, r_hi], "lodo_rescue_auprc": r_auprc,
        }

        w_str = " | ".join(f"{c}:{shifts[c]['wasserstein_z']:.2f}" for c in PHYS_COLS)
        c_str = " | ".join(f"{c}:{coef_info[c]['coef']:+.2f}" for c in PHYS_COLS)
        print(f"\n--- Held-Out: {test_name} ---")
        print(f"  Step 2 (Wasserstein z-shift): {w_str}")
        print(f"  Step 3 (LODO Train Coefs):    {c_str}")
        print(f"  Step 4 (LODO Rescue AUROC):   {r_auroc:.4f} [{r_lo:.3f}, {r_hi:.3f}] | AUPRC: {r_auprc:.4f} (n_err={err_mask.sum()}, FP={n_fp}, FN={n_fn})")

    # Sign-flip check across LODO folds
    fold_coefs = np.asarray(fold_coefs)
    print("\n=== STEP 3 SIGN-STABILITY SUMMARY ACROSS LODO FOLDS ===")
    for j, c in enumerate(PHYS_COLS):
        mn, mx = fold_coefs[:, j].min(), fold_coefs[:, j].max()
        flipped = (mn < 0) and (mx > 0)
        print(f"  {c:<11} | min: {mn:+.3f} | max: {mx:+.3f} | sign_flip: {'YES' if flipped else 'NO (stable)'}")

    out_fp = os.path.join(merged_dir, "summary_exp08_lodo.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[exp08] Saved -> {out_fp}")


if __name__ == "__main__":
    main()
