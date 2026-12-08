"""
Priorities 1 & 2 Audit Suite (CPU, ~30s):
  1. Metadata & utt_id inspection (for speaker-disjoint & attack/emotion parsing)
  2. EXP 09: Speaker-disjoint StratifiedGroupKFold vs. Random Utterance OOF (M1-M4)
  3. EXP 10: Strict Zero-Target-Audio LODO (excluding Fisher-Rao reference manifold)
  4. EXP 11: Error-rescue direction sanity check, Prevalence-Adjusted AUPRC, & In-the-Wild 0.3671 audit
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
PHYS_NO_FR = ["norm_tv", "norm_qv", "dfa_alpha", "teo_rough"]
BENCHMARKS = [
    ("prosdd_asv19__asv19_la.parquet", "ASV19 LA", "asv19_la"),
    ("prosdd_asv19__emofake.parquet", "EmoFake (ASV19)", "emofake"),
    ("prosdd_asv5__emofake.parquet", "EmoFake (ASV5)", "emofake"),
    ("prosdd_asv19__inthewild.parquet", "In-the-Wild", "inthewild"),
    ("prosdd_asv19__asv5.parquet", "ASVspoof 5", "asv5"),
]


def compute_eer(y_true, scores):
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0), float(thr[idx])


def oof_eval(X, y, groups=None):
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))

    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_pred = np.zeros(len(y), dtype=int)
    for tr, va in splits:
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        _, thr = compute_eer(y[tr], clf.predict_proba(sc.transform(X[tr]))[:, 1])
        oof_p[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        oof_pred[va] = (oof_p[va] >= thr).astype(int)
    eer, _ = compute_eer(y, oof_p)
    return eer, oof_p, oof_pred


def main():
    merged_dir = "results/merged"
    dfs = {}
    summary = {"metadata": {}, "exp09_speaker_disjoint": {}, "exp10_strict_lodo": {}, "exp11_direction_audit": {}}

    print("=" * 92)
    print("1. METADATA & EXTRACTION RELIABILITY AUDIT")
    print("=" * 92)
    for fn, name, dom in BENCHMARKS:
        fp = os.path.join(merged_dir, fn)
        if not os.path.exists(fp):
            continue
        raw = pd.read_parquet(fp)
        if "is_ref_clip" in raw.columns:
            raw = raw[~raw["is_ref_clip"]].copy()
        n_total = len(raw)
        clean = raw.dropna(subset=["spoof_base", "spoof_active"] + PHYS_COLS).reset_index(drop=True)
        n_drop = n_total - len(clean)
        dfs[name] = (clean, dom)

        n_spk = clean["speaker"].nunique() if "speaker" in clean.columns else 0
        sample_utts = clean["utt_id"].head(3).tolist() if "utt_id" in clean.columns else []
        sample_spks = clean["speaker"].dropna().unique()[:3].tolist() if "speaker" in clean.columns else []
        print(f"  {name:<16} | dropped NaN: {n_drop:4d}/{n_total:5d} ({100*n_drop/n_total:4.2f}%) | unique speakers: {n_spk:4d} {sample_spks} | utt_id[:2]: {sample_utts[:2]}")
        summary["metadata"][name] = {"n_total": n_total, "n_clean": len(clean), "drop_pct": 100 * n_drop / n_total, "n_speakers": int(n_spk)}

    # =========================================================================
    # EXP 09: SPEAKER-DISJOINT OOF vs. RANDOM UTTERANCE OOF
    # =========================================================================
    print("\n" + "=" * 92)
    print("2. EXP 09: SPEAKER-DISJOINT (StratifiedGroupKFold) vs. RANDOM UTTERANCE OOF (EER%)")
    print("=" * 92)
    oof_base_preds = {}
    for name, (df, _) in dfs.items():
        y = df["label"].values.astype(int)
        X_m1 = df[["spoof_base"]].values
        X_m2 = df[["spoof_active"]].values
        X_m4 = np.column_stack([df["spoof_active"].values, df[PHYS_COLS].values])

        e1_r, _, pred_m1 = oof_eval(X_m1, y, groups=None)
        e2_r, _, _ = oof_eval(X_m2, y, groups=None)
        e4_r, _, _ = oof_eval(X_m4, y, groups=None)
        oof_base_preds[name] = pred_m1

        valid_spk = ("speaker" in df.columns) and (df["speaker"].nunique() >= 10)
        if valid_spk:
            g = df["speaker"].astype(str).values
            e1_g, _, _ = oof_eval(X_m1, y, groups=g)
            e2_g, _, _ = oof_eval(X_m2, y, groups=g)
            e4_g, _, _ = oof_eval(X_m4, y, groups=g)
            print(f"  {name:<16} | Random OOF: M1={e1_r:5.2f} M2={e2_r:5.2f} M4={e4_r:5.2f} | Spk-Disjoint: M1={e1_g:5.2f} M2={e2_g:5.2f} M4={e4_g:5.2f} (dM4-M1={e4_g-e1_g:+.2f}%)")
            summary["exp09_speaker_disjoint"][name] = {"rand": [e1_r, e2_r, e4_r], "spk_disjoint": [e1_g, e2_g, e4_g]}
        else:
            print(f"  {name:<16} | Random OOF: M1={e1_r:5.2f} M2={e2_r:5.2f} M4={e4_r:5.2f} | Spk-Disjoint: N/A (<10 unique speaker IDs)")

    # =========================================================================
    # EXP 10 & EXP 11: STRICT ZERO-TARGET-AUDIO LODO & DIRECTION/PREVALENCE AUDIT
    # =========================================================================
    print("\n" + "=" * 92)
    print("3. EXP 10 & 11: STRICT LODO (NO FISHER-RAO) + RESCUE PREVALENCE & DIRECTION AUDIT")
    print("=" * 92)
    asv19_keys = [k for k in dfs.keys() if "ASV5" not in k]

    for test_name, (df_te, te_dom) in dfs.items():
        y_te = df_te["label"].values.astype(int)
        # Direction sanity check: mean spoof_base on Fake (1) vs Real (0)
        m_real = df_te.loc[y_te == 0, "spoof_base"].mean()
        m_fake = df_te.loc[y_te == 1, "spoof_base"].mean()
        dir_ok = bool(m_fake > m_real)

        tr_parts, tr_w = [], []
        for tr_name in asv19_keys:
            df_tr, tr_dom = dfs[tr_name]
            if tr_dom == te_dom:
                continue
            tr_parts.append(df_tr)
            tr_w.append(np.full(len(df_tr), 1.0 / len(df_tr)))
        df_tr_all = pd.concat(tr_parts, ignore_index=True)
        w_tr = np.concatenate(tr_w)
        y_tr = df_tr_all["label"].values.astype(int)

        # Strict LODO (4 cues without Fisher-Rao) — ZERO target-domain audio touched!
        X_tr_5 = np.column_stack([df_tr_all["spoof_active"].values, df_tr_all[PHYS_NO_FR].values])
        X_te_5 = np.column_stack([df_te["spoof_active"].values, df_te[PHYS_NO_FR].values])
        sc5 = StandardScaler().fit(X_tr_5)
        clf_lodo_nofr = LogisticRegression(C=1.0, max_iter=1000).fit(sc5.transform(X_tr_5), y_tr, sample_weight=w_tr)
        eer_base, _ = compute_eer(y_te, df_te["spoof_base"].values)
        eer_lodo_nofr, _ = compute_eer(y_te, clf_lodo_nofr.predict_proba(sc5.transform(X_te_5))[:, 1])

        # Zero-shot 5-cue Rescue + Prevalence-Adjusted AUPRC
        sc_p5 = StandardScaler().fit(df_tr_all[PHYS_COLS].values)
        clf_p5 = LogisticRegression(C=1.0, max_iter=1000).fit(sc_p5.transform(df_tr_all[PHYS_COLS].values), y_tr, sample_weight=w_tr)
        s_rescue = clf_p5.decision_function(sc_p5.transform(df_te[PHYS_COLS].values))

        err_mask = oof_base_preds[test_name] != y_te
        y_err = y_te[err_mask]
        prev_fn = float(y_err.mean())  # Positive class = 1 (Spoof / FN)
        r_auroc = float(roc_auc_score(y_err, s_rescue[err_mask]))
        r_auprc = float(average_precision_score(y_err, s_rescue[err_mask]))
        auprc_lift = r_auprc - prev_fn

        print(f"\n--- {test_name} | Label Dir OK: {dir_ok} (Real={m_real:+.2f}, Fake={m_fake:+.2f}) ---")
        print(f"  EXP 10 Strict LODO (No Fisher-Rao) | Base: {eer_base:5.2f}% -> LODO-4Cue: {eer_lodo_nofr:5.2f}% (dEER: {eer_lodo_nofr-eer_base:+.2f}%)")
        print(f"  EXP 11 Rescue Audit (Pos=Fake/FN)  | Prev: {prev_fn:.3f} | AUPRC: {r_auprc:.4f} (Lift: {auprc_lift:+.4f}) | AUROC: {r_auroc:.4f}")

        if test_name == "In-the-Wild":
            print("  [In-the-Wild 0.3671 Audit] Univariate AUROC on Error Slice vs. LODO Train Weight:")
            for j, c in enumerate(PHYS_COLS):
                u_auc = roc_auc_score(y_err, df_te.loc[err_mask, c].values)
                w_lodo = clf_p5.coef_[0][j]
                print(f"    {c:<11} | Error-Slice Univ. AUROC: {u_auc:.3f} | LODO Train Weight: {w_lodo:+.3f}")

        summary["exp10_strict_lodo"][test_name] = {"eer_base": eer_base, "eer_lodo_nofr": eer_lodo_nofr}
        summary["exp11_direction_audit"][test_name] = {"dir_ok": dir_ok, "prev_fn": prev_fn, "auprc": r_auprc, "auprc_lift": auprc_lift, "auroc": r_auroc}

    out_fp = os.path.join(merged_dir, "summary_exp10_audit.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[exp10] Saved -> {out_fp}")


if __name__ == "__main__":
    main()
