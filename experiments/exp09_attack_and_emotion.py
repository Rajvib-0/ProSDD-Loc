"""
Steps 5 & 6 — Attack-Family Generalization & Emotion Robustness (CPU):
  Step 5: Leave-One-Attack-Out (LOAO) evaluation on unseen synthesis/VC systems
  Step 6: Per-Emotion Bonafide False Positive Rate (FPR) audit
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
BENCHMARKS = [
    ("prosdd_asv19__asv19_la.parquet", "ASV19 LA"),
    ("prosdd_asv19__emofake.parquet", "EmoFake (ASV19)"),
    ("prosdd_asv5__emofake.parquet", "EmoFake (ASV5)"),
    ("prosdd_asv19__inthewild.parquet", "In-the-Wild"),
    ("prosdd_asv19__asv5.parquet", "ASVspoof 5"),
]


def compute_eer_and_thr(y_true: np.ndarray, scores: np.ndarray):
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0), float(thr[idx])


def load_clean(fp: str) -> pd.DataFrame:
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()
    return df.dropna(subset=["spoof_base", "spoof_active"] + PHYS_COLS).reset_index(drop=True)


def run_loao(df: pd.DataFrame, name: str):
    """Leave-One-Attack-Out: hold out each spoof attack system + 20% stratified bonafide."""
    fake_df = df[df["label"] == 1]
    real_df = df[df["label"] == 0]
    attacks = [a for a in fake_df["attack"].dropna().unique() if str(a).lower() not in ("", "unknown", "none", "bonafide", "nan")]
    if len(attacks) < 2:
        print(f"  [LOAO] {name}: skipped (unique fake attacks = {attacks})")
        return None

    rng = np.random.default_rng(42)
    real_idx = rng.permutation(len(real_df))
    n_te_real = max(50, len(real_df) // 5)
    real_te = real_df.iloc[real_idx[:n_te_real]]
    real_tr = real_df.iloc[real_idx[n_te_real:]]

    rows = []
    for atk in sorted(attacks, key=str):
        atk_te = fake_df[fake_df["attack"] == atk]
        if len(atk_te) < 30:
            continue
        atk_tr = fake_df[fake_df["attack"] != atk]

        tr_df = pd.concat([real_tr, atk_tr], ignore_index=True)
        te_df = pd.concat([real_te, atk_te], ignore_index=True)

        X_tr = np.column_stack([tr_df["spoof_active"].values, tr_df[PHYS_COLS].values])
        y_tr = tr_df["label"].values.astype(int)
        X_te = np.column_stack([te_df["spoof_active"].values, te_df[PHYS_COLS].values])
        y_te = te_df["label"].values.astype(int)

        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X_tr), y_tr)
        p_m4 = clf.predict_proba(sc.transform(X_te))[:, 1]

        eer_m1, _ = compute_eer_and_thr(y_te, te_df["spoof_base"].values)
        eer_m2, _ = compute_eer_and_thr(y_te, te_df["spoof_active"].values)
        eer_m4, _ = compute_eer_and_thr(y_te, p_m4)
        rows.append({"attack": str(atk), "n_fake": int(len(atk_te)), "eer_m1": eer_m1, "eer_m2": eer_m2, "eer_m4": eer_m4})

    if not rows:
        return None

    m1_avg = np.mean([r["eer_m1"] for r in rows])
    m2_avg = np.mean([r["eer_m2"] for r in rows])
    m4_avg = np.mean([r["eer_m4"] for r in rows])
    wins = sum(r["eer_m4"] < r["eer_m1"] for r in rows)
    print(f"\n--- STEP 5 LOAO: {name} ({len(rows)} unseen attack systems) ---")
    print(f"  Mean EER across unseen attacks | M1 Base: {m1_avg:.2f}% | M2 Active: {m2_avg:.2f}% | M4 ProSDD-Loc: {m4_avg:.2f}% (M4 < M1 on {wins}/{len(rows)} attacks)")
    for r in rows[:10]:
        print(f"    Attack {r['attack']:<12} (n={r['n_fake']:4d}) | M1: {r['eer_m1']:5.2f}% | M2: {r['eer_m2']:5.2f}% | M4: {r['eer_m4']:5.2f}% (dM4-M1: {r['eer_m4']-r['eer_m1']:+.2f}%)")
    if len(rows) > 10:
        print(f"    ... ({len(rows) - 10} more attacks saved in JSON)")
    return {"mean_m1": float(m1_avg), "mean_m2": float(m2_avg), "mean_m4": float(m4_avg), "wins_vs_m1": int(wins), "total_attacks": len(rows), "per_attack": rows}


def run_emotion_audit(df: pd.DataFrame, name: str):
    """Per-emotion Bonafide False Positive Rate (FPR) at OOF EER threshold."""
    emos = [e for e in df["emotion"].dropna().unique() if str(e).lower() not in ("", "unknown", "none", "nan")]
    if len(emos) < 2:
        return None

    y = df["label"].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = {"M1": np.zeros(len(y), dtype=int), "M2": np.zeros(len(y), dtype=int), "M4": np.zeros(len(y), dtype=int)}

    for key, cols in [("M1", ["spoof_base"]), ("M2", ["spoof_active"]), ("M4", ["spoof_active"] + PHYS_COLS)]:
        X = df[cols].values
        for tr, va in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
            _, thr = compute_eer_and_thr(y[tr], clf.predict_proba(sc.transform(X[tr]))[:, 1])
            preds[key][va] = (clf.predict_proba(sc.transform(X[va]))[:, 1] >= thr).astype(int)

    print(f"\n--- STEP 6 EMOTION ROBUSTNESS (Bonafide FPR%): {name} ---")
    out = {}
    for emo in sorted(emos, key=str):
        mask = (df["label"] == 0) & (df["emotion"] == emo)
        if mask.sum() < 10:
            continue
        fpr1 = 100.0 * preds["M1"][mask].mean()
        fpr2 = 100.0 * preds["M2"][mask].mean()
        fpr4 = 100.0 * preds["M4"][mask].mean()
        out[str(emo)] = {"n_real": int(mask.sum()), "fpr_m1": float(fpr1), "fpr_m2": float(fpr2), "fpr_m4": float(fpr4)}
        print(f"  Emotion {str(emo):<12} (n_real={mask.sum():4d}) | M1 FPR: {fpr1:5.2f}% | M2 FPR: {fpr2:5.2f}% | M4 FPR: {fpr4:5.2f}% (dM4-M1: {fpr4-fpr1:+.2f}%)")
    return out


def main():
    merged_dir = "results/merged"
    summary = {"step5_loao": {}, "step6_emotion": {}}
    for fn, name in BENCHMARKS:
        fp = os.path.join(merged_dir, fn)
        if not os.path.exists(fp):
            continue
        df = load_clean(fp)
        r5 = run_loao(df, name)
        if r5:
            summary["step5_loao"][name] = r5
        r6 = run_emotion_audit(df, name)
        if r6:
            summary["step6_emotion"][name] = r6

    out_fp = os.path.join(merged_dir, "summary_exp09_attack_emotion.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[exp09] Saved -> {out_fp}")


if __name__ == "__main__":
    main()
