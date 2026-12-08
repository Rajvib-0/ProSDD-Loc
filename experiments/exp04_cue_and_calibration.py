"""
Exp 4: Full-Scale Statistical Analysis, 5-Cue Physical Calibration & Shortcut Audit
Reads merged .parquet files from results/merged/ and computes:
  1. Detection benchmark with 95% bootstrap CIs:
       Physics-Only (5 cues) | Base ProSDD | Active-Speech ProSDD | Active-ProSDD + 5-Cue Physics (5-Fold CV)
  2. Shortcut Audit: Zero-Pad vs. Internal Pause vs. Active Speech spoof logits + pad fraction balance
  3. "Why" Physical Cue Separation: Cohen's d & Mann-Whitney p-values for all 5 cues
  4. Per-Emotion and Per-Attack breakdown (when metadata columns are present)
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.metrics import bootstrap_eer_ci, compute_eer_auroc, cue_separation_stats, evaluate_5fold_calibration

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]


def analyze_file(fp: str) -> dict:
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()

    y = df["label"].values.astype(int)
    X_phys = df[PHYS_COLS].values.astype(np.float64)
    sp_base = df["spoof_base"].values.astype(np.float64)
    sp_nonpad = df["spoof_nonpad"].values.astype(np.float64)
    sp_act = df["spoof_active"].values.astype(np.float64)

    oof_phys, _, _ = evaluate_5fold_calibration(X_phys, y)
    oof_comb, _, _ = evaluate_5fold_calibration(np.column_stack([sp_act, X_phys]), y)

    det = {
        "physics_only": bootstrap_eer_ci(y, oof_phys),
        "base_prosdd": bootstrap_eer_ci(y, sp_base),
        "nonpad_prosdd": bootstrap_eer_ci(y, sp_nonpad),
        "active_prosdd": bootstrap_eer_ci(y, sp_act),
        "prosdd_loc_calibrated": bootstrap_eer_ci(y, oof_comb),
    }

    # Shortcut audit on fake utterances
    fakes = df[df["label"] == 1]
    reals = df[df["label"] == 0]
    shortcut = {
        "real_pad_frac_pct": float(reals["pad_frac"].mean() * 100.0),
        "fake_pad_frac_pct": float(fakes["pad_frac"].mean() * 100.0),
        "fake_logit_zero_pad": float(fakes["mean_logit_pad"].mean()),
        "fake_logit_pause": float(fakes["mean_logit_pause"].mean()),
        "fake_logit_active": float(fakes["mean_logit_active"].mean()),
        "n_fake_with_pad": int(fakes["mean_logit_pad"].notna().sum()),
    }

    # Physical cue separation
    cues = {}
    for col in PHYS_COLS:
        cues[col] = cue_separation_stats(reals[col].values, fakes[col].values)

    # Per-emotion breakdown (if available)
    by_emotion = {}
    if "emotion" in df.columns and df["emotion"].nunique() > 1:
        df_tmp = df.copy()
        df_tmp["oof_comb"] = oof_comb
        for emo, g in df_tmp.groupby("emotion"):
            if g["label"].nunique() == 2 and len(g) >= 20:
                eb, ab = compute_eer_auroc(g["label"].values, g["spoof_base"].values)
                ea, aa = compute_eer_auroc(g["label"].values, g["spoof_active"].values)
                ec, ac = compute_eer_auroc(g["label"].values, g["oof_comb"].values)
                by_emotion[str(emo)] = {
                    "n": int(len(g)),
                    "base_eer": eb, "base_auroc": ab,
                    "active_eer": ea, "active_auroc": aa,
                    "cal_eer": ec, "cal_auroc": ac,
                }

    return {
        "n_eval": int(len(df)),
        "n_real": int(len(reals)),
        "n_fake": int(len(fakes)),
        "detection": det,
        "shortcut_audit": shortcut,
        "physical_cues": cues,
        "by_emotion": by_emotion,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged_dir", default="results/merged")
    p.add_argument("--out_json", default="results/merged/summary_exp04.json")
    args = p.parse_args()

    fps = sorted(glob.glob(os.path.join(args.merged_dir, "prosdd_*.parquet")))
    if not fps:
        print(f"No merged detection parquet files found in {args.merged_dir}")
        return

    summary = {}
    for fp in fps:
        key = os.path.basename(fp).replace(".parquet", "")
        print(f"\n================ {key} ================")
        res = analyze_file(fp)
        summary[key] = res
        for mname, d in res["detection"].items():
            print(
                f"  {mname:<22s} | EER: {d['eer']:5.2f}% [{d['eer_ci_lo']:5.2f}, {d['eer_ci_hi']:5.2f}] "
                f"| AUROC: {d['auroc']:.4f}"
            )
        sc = res["shortcut_audit"]
        print(
            f"  Shortcut Logits (Fakes) | Pad: {sc['fake_logit_zero_pad']:+.3f} "
            f"| Pause: {sc['fake_logit_pause']:+.3f} | Active: {sc['fake_logit_active']:+.3f}"
        )
        for col, c in res["physical_cues"].items():
            print(f"    Cue {col:<11s} | Real: {c['real_mean']:.3f} | Fake: {c['fake_mean']:.3f} | d={c['cohens_d']:+.3f} | p={c['p_value']:.2e}")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[exp04] Wrote full statistical summary -> {args.out_json}")


if __name__ == "__main__":
    main()
