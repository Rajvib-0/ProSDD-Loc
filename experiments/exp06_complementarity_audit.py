"""
Complementarity Audit for ProSDD-Loc (exp06):
  1. Marginal & Within-Class Spearman correlation (5 cues vs. spoof_base / spoof_active)
  2. Within-class R^2 (variance of spoof_active explained by 5 physical cues)
  3. Nested Likelihood-Ratio Test (spoof_active vs. spoof_active + 5 cues)
  4. Error-Slice Rescue AUROC (5 cues evaluated strictly on Base ProSDD's mistakes)
  5. Figure: speech_fig12_complementarity_audit.png & .pdf
"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SAGE = "#4A6B5D"
TERRA = "#C85A32"
SLATE = "#3D5A80"
CHARCOAL = "#2B2D42"

PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
CUE_LABELS = ["Norm-TV", "Norm-QV", r"DFA $\alpha$", "Fisher-Rao", "TEO Rough."]

BENCHMARKS = [
    ("prosdd_asv19__asv19_la.parquet", "ASV19 LA"),
    ("prosdd_asv19__emofake.parquet", "EmoFake (ASV19)"),
    ("prosdd_asv5__emofake.parquet", "EmoFake (ASV5)"),
    ("prosdd_asv19__inthewild.parquet", "In-the-Wild"),
    ("prosdd_asv19__asv5.parquet", "ASVspoof 5"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
})


def oof_physics_score(X_phys: np.ndarray, y: np.ndarray) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X_phys, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_phys[tr])
        Xva = sc.transform(X_phys[va])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.decision_function(Xva)
    return oof


def audit_benchmark(fp: str, name: str):
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()
    df = df.dropna(subset=["spoof_base", "spoof_active"] + PHYS_COLS).reset_index(drop=True)

    y = df["label"].values.astype(int)
    s_base = df["spoof_base"].values
    s_act = df["spoof_active"].values
    X_phys = df[PHYS_COLS].values

    # 1. Correlations (Marginal, Real-only, Fake-only) vs spoof_base
    corr_marg, corr_real, corr_fake = {}, {}, {}
    for c in PHYS_COLS:
        v = df[c].values
        corr_marg[c] = float(spearmanr(v, s_base).statistic)
        corr_real[c] = float(spearmanr(v[y == 0], s_base[y == 0]).statistic)
        corr_fake[c] = float(spearmanr(v[y == 1], s_base[y == 1]).statistic)

    # 2. Within-class R^2: how much variance of spoof_active do the 5 cues explain?
    r2_real = float(LinearRegression().fit(X_phys[y == 0], s_act[y == 0]).score(X_phys[y == 0], s_act[y == 0]))
    r2_fake = float(LinearRegression().fit(X_phys[y == 1], s_act[y == 1]).score(X_phys[y == 1], s_act[y == 1]))

    # 3. Nested Likelihood-Ratio Test (spoof_active vs. spoof_active + 5 cues)
    sc1 = StandardScaler().fit_transform(s_act.reshape(-1, 1))
    sc6 = StandardScaler().fit_transform(np.column_stack([s_act, X_phys]))
    m_red = LogisticRegression(C=1e6, max_iter=1000).fit(sc1, y)
    m_full = LogisticRegression(C=1e6, max_iter=1000).fit(sc6, y)
    ll_red = -log_loss(y, m_red.predict_proba(sc1), normalize=False)
    ll_full = -log_loss(y, m_full.predict_proba(sc6), normalize=False)
    lrt_stat = float(max(0.0, 2.0 * (ll_full - ll_red)))
    lrt_p = float(chi2.sf(lrt_stat, df=len(PHYS_COLS)))

    # 4. Error-Slice Rescue AUROC (5 cues evaluated strictly on Base ProSDD mistakes)
    fpr, tpr, thr = roc_curve(y, s_base)
    eer_thr = thr[int(np.nanargmin(np.abs((1.0 - tpr) - fpr)))]
    pred_base = (s_base >= eer_thr).astype(int)
    err_mask = pred_base != y
    phys_oof = oof_physics_score(X_phys, y)
    err_auroc = float(roc_auc_score(y[err_mask], phys_oof[err_mask])) if (y[err_mask].sum() > 5 and (1 - y[err_mask]).sum() > 5) else np.nan

    print(f"\n================ {name} (n={len(df):,}) ================")
    print(f"  Within-Class R^2 (5 cues -> spoof_active) | Real: {r2_real:.4f} ({100*r2_real:.2f}%) | Fake: {r2_fake:.4f} ({100*r2_fake:.2f}%)")
    print(f"  Likelihood-Ratio Test (df=5)              | chi2 = {lrt_stat:,.1f} | p = {lrt_p:.2e}")
    print(f"  Base ProSDD Error-Slice (n={err_mask.sum():,})      | 5-Cue Rescue AUROC = {err_auroc:.4f}")
    print("  Spearman rho vs. Base ProSDD Logit:")
    for c in PHYS_COLS:
        print(f"    {c:<11} | Marginal: {corr_marg[c]:+.3f} | Within-Real: {corr_real[c]:+.3f} | Within-Fake: {corr_fake[c]:+.3f}")

    return {
        "name": name,
        "corr_marg": corr_marg,
        "corr_real": corr_real,
        "corr_fake": corr_fake,
        "r2_real": r2_real,
        "r2_fake": r2_fake,
        "lrt_stat": lrt_stat,
        "lrt_p": lrt_p,
        "err_n": int(err_mask.sum()),
        "err_auroc": err_auroc,
        "df_vis": (s_act, phys_oof, y, err_mask) if "prosdd_asv19__emofake" in fp else None,
    }


def make_figure(results, out_dir: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Heatmap of Within-Class Fake Spearman rho (shows orthogonality across all 5 benchmarks)
    mat = np.array([[r["corr_fake"][c] for c in PHYS_COLS] for r in results])
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax1.set_xticks(range(len(PHYS_COLS)))
    ax1.set_xticklabels(CUE_LABELS, fontsize=9)
    ax1.set_yticks(range(len(results)))
    ax1.set_yticklabels([r["name"] for r in results], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax1.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                     color="white" if abs(mat[i, j]) > 0.28 else CHARCOAL, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(r"Within-Class Spearman $\rho$ (Spoof Clips)", fontsize=8.5)
    ax1.set_title(r"(A) Orthogonality: Physical Cues vs. Base ProSDD Logits", fontsize=10, fontweight="bold")

    # Right: Decision-Boundary Rescue Scatter on EmoFake (ASV19)
    emo = [r for r in results if r["df_vis"] is not None][0]
    s_act, phys_oof, y, err_mask = emo["df_vis"]
    rng = np.random.default_rng(42)

    # Background sample of correctly classified clips
    ok_r = np.where((y == 0) & (~err_mask))[0]
    ok_f = np.where((y == 1) & (~err_mask))[0]
    ax2.scatter(s_act[rng.choice(ok_r, min(400, len(ok_r)), replace=False)],
                phys_oof[rng.choice(ok_r, min(400, len(ok_r)), replace=False)],
                c=SAGE, s=10, alpha=0.14, label="Real (Base Correct)")
    ax2.scatter(s_act[rng.choice(ok_f, min(400, len(ok_f)), replace=False)],
                phys_oof[rng.choice(ok_f, min(400, len(ok_f)), replace=False)],
                c=TERRA, s=10, alpha=0.14, label="Fake (Base Correct)")

    # Highlight Base ProSDD's mistakes (False Positives & False Negatives)
    fp_idx = (y == 0) & err_mask
    fn_idx = (y == 1) & err_mask
    ax2.scatter(s_act[fp_idx], phys_oof[fp_idx], c=SAGE, edgecolor=CHARCOAL, s=26, lw=0.6, alpha=0.9, label=f"Base FP (Real, n={fp_idx.sum()})")
    ax2.scatter(s_act[fn_idx], phys_oof[fn_idx], c=TERRA, edgecolor=CHARCOAL, s=26, lw=0.6, alpha=0.9, label=f"Base FN (Fake, n={fn_idx.sum()})")

    ax2.set_xlim(np.percentile(s_act, 1), np.percentile(s_act, 99))
    ax2.set_ylim(np.percentile(phys_oof, 1), np.percentile(phys_oof, 99))
    ax2.set_xlabel("Active-Gated ProSDD Logit")
    ax2.set_ylabel("5-Cue Physical Prosody Score (OOF)")
    ax2.set_title(f"(B) EmoFake Error-Slice Complementarity (Rescue AUROC={emo['err_auroc']:.3f})", fontsize=10, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "speech_fig12_complementarity_audit.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "speech_fig12_complementarity_audit.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"\n[exp06] Saved {out_dir}/speech_fig12_complementarity_audit.png & .pdf")


def main():
    merged_dir = "results/merged"
    results = []
    for fn, name in BENCHMARKS:
        fp = os.path.join(merged_dir, fn)
        if os.path.exists(fp):
            results.append(audit_benchmark(fp, name))

    summary = [{k: v for k, v in r.items() if k != "df_vis"} for r in results]
    with open(os.path.join(merged_dir, "summary_exp06_complementarity.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    make_figure(results, "paper_assets")


if __name__ == "__main__":
    main()
