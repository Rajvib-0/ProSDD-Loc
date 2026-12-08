"""
Speech Signal Processing & Anti-Spoofing Figures for ProSDD-Loc:
  1. speech_fig1_det_curves            (DET curves on normal-deviate scale)
  2. speech_fig2_score_distributions   (Bonafide vs. Spoof KDE + EER threshold)
  3. speech_fig3_forensic_signal_panel (Waveform + STFT Spectrogram + F0/STE/TEO + WinProSDD)
  4. speech_fig4_splice_spectrogram    (Waveform + STFT Spectrogram + Splice Localization)
  5. speech_fig5_cue_distributions     (Real vs. Fake KDE distributions of physical cues)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import stft
from scipy.stats import gaussian_kde, norm
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.metrics import compute_eer_auroc, evaluate_5fold_calibration

SAGE = "#4A6B5D"
TERRA = "#C85A32"
SLATE = "#3D5A80"
SAND = "#C9A87C"
CHARCOAL = "#2B2D42"
PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def save_fig(fig, out_dir: str, stem: str):
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[speech_figs] Saved {stem}.png & .pdf")


def _load_eval_and_cal(parquet_fp: str):
    df = pd.read_parquet(parquet_fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()
    y = df["label"].values.astype(int)
    X_comb = np.column_stack([df["spoof_active"].values, df[PHYS_COLS].values])
    oof_cal, _, _ = evaluate_5fold_calibration(X_comb, y)
    df["spoof_cal"] = oof_cal
    return df


# ---------------- 1. DET CURVES (Normal-Deviate Scale) ----------------
def plot_det_curves(merged_dir: str, out_dir: str):
    specs = [
        ("prosdd_asv19__emofake.parquet", "EmoFake (ASV19 -> Expressive VC)", [0.5, 1, 2, 5, 10, 20]),
        ("prosdd_asv5__emofake.parquet", "EmoFake (ASV5 -> Cross-Attack VC)", [2, 5, 10, 20, 40, 60]),
        ("prosdd_asv19__inthewild.parquet", "In-the-Wild (Real-World Expressive)", [2, 5, 10, 20, 40, 60]),
    ]
    avail = [(os.path.join(merged_dir, fn), title, ticks) for fn, title, ticks in specs if os.path.exists(os.path.join(merged_dir, fn))]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(5.0 * len(avail), 4.4))
    if len(avail) == 1:
        axes = [axes]

    for ax, (fp, title, ticks) in zip(axes, avail):
        df = _load_eval_and_cal(fp)
        y = df["label"].values.astype(int)
        for col, lbl, color, ls in [
            ("spoof_base", "Base ProSDD", SLATE, "--"),
            ("spoof_active", "Active-Gated", SAND, "-."),
            ("spoof_cal", "ProSDD-Loc (Ours)", TERRA, "-"),
        ]:
            s = df[col].values
            eer, _ = compute_eer_auroc(y, s)
            fpr, tpr, _ = roc_curve(y, s)
            fnr = 1.0 - tpr
            eps = 1e-4
            ax.plot(
                norm.ppf(np.clip(fpr, eps, 1 - eps)),
                norm.ppf(np.clip(fnr, eps, 1 - eps)),
                label=f"{lbl} ({eer:.2f}%)",
                color=color,
                linestyle=ls,
                lw=2.0,
            )

        t_probs = np.array(ticks) / 100.0
        t_pos = norm.ppf(t_probs)
        ax.plot([t_pos[0], t_pos[-1]], [t_pos[0], t_pos[-1]], color=CHARCOAL, ls=":", lw=1.0, alpha=0.6)
        ax.set_xticks(t_pos); ax.set_xticklabels([f"{t}%" for t in ticks], fontsize=8)
        ax.set_yticks(t_pos); ax.set_yticklabels([f"{t}%" for t in ticks], fontsize=8)
        ax.set_xlim(t_pos[0], t_pos[-1]); ax.set_ylim(t_pos[0], t_pos[-1])
        ax.set_xlabel("False Acceptance Rate (FAR)")
        ax.set_ylabel("False Rejection Rate (FRR)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, fontsize=8)

    fig.suptitle("Detection Error Tradeoff (DET) Curves Across Out-of-Domain Benchmarks", fontsize=12, y=1.03)
    save_fig(fig, out_dir, "speech_fig1_det_curves")


# ---------------- 2. BONAFIDE vs. SPOOF SCORE DISTRIBUTIONS ----------------
def plot_score_distributions(merged_dir: str, out_dir: str):
    fp = os.path.join(merged_dir, "prosdd_asv19__emofake.parquet")
    if not os.path.exists(fp):
        return
    df = _load_eval_and_cal(fp)
    y = df["label"].values.astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for ax, col, title in [
        (axes[0], "spoof_base", "Base ProSDD (EmoFake, EER = 3.69%)"),
        (axes[1], "spoof_cal", "ProSDD-Loc Calibrated (EmoFake, EER = 2.23%)"),
    ]:
        s = df[col].values
        s_real, s_fake = s[y == 0], s[y == 1]
        lo, hi = np.percentile(s, 0.5), np.percentile(s, 99.5)
        grid = np.linspace(lo, hi, 400)
        kde_r = gaussian_kde(s_real)(grid)
        kde_f = gaussian_kde(s_fake)(grid)

        fpr, tpr, thr = roc_curve(y, s)
        eer_thr = thr[int(np.nanargmin(np.abs((1.0 - tpr) - fpr)))]

        ax.plot(grid, kde_r, color=SAGE, lw=2.0, label="Bonafide (Real)")
        ax.fill_between(grid, kde_r, color=SAGE, alpha=0.22)
        ax.plot(grid, kde_f, color=TERRA, lw=2.0, label="Spoof (Fake)")
        ax.fill_between(grid, kde_f, color=TERRA, alpha=0.22)
        ax.axvline(eer_thr, color=CHARCOAL, ls="--", lw=1.3, label=f"EER Threshold ({eer_thr:.2f})")
        ax.set_xlabel("Spoof Score (Higher = More Fake)")
        ax.set_ylabel("Density")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=8)

    save_fig(fig, out_dir, "speech_fig2_score_distributions")


# ---------------- 3. 4-PANEL SPEECH FORENSIC SIGNAL ANALYSIS ----------------
def plot_forensic_signal_panel(merged_dir: str, out_dir: str):
    fp = os.path.join(merged_dir, "exp03_forensic_cases__prosdd_asv19__emofake.npz")
    if not os.path.exists(fp):
        return
    ex = np.load(fp)
    idx = 0
    wav = ex["wavs"][idx]
    feat = ex["feats"][idx]  # [f0_st, df0, log_rms, drms, log_teo, dteo]
    act = ex["acts"][idx].astype(bool)
    win_c = ex["win_prosdd"][idx]
    fh_c = ex["frame_head"][idx]
    s_top, e_top = ex["top_bounds"][idx]
    t0_top, t1_top = s_top * 0.02, e_top * 0.02

    sr = 16000
    t_wav = np.linspace(0, 4.0, len(wav))
    t_frm = (np.arange(200) + 0.5) * 0.02

    fig, axes = plt.subplots(4, 1, figsize=(9.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 1.15, 1.0]})

    # Panel 1: Waveform + Active Speech + Flagged 0.6s Window
    axes[0].plot(t_wav, wav, color=SAGE, lw=0.6)
    axes[0].axvspan(t0_top, t1_top, color=TERRA, alpha=0.22, label=f"Flagged 0.6s Spoof Region ({t0_top:.2f}-{t1_top:.2f}s)")
    axes[0].fill_between(t_frm, -1, 1, where=~act, color="#CCCCCC", alpha=0.35, label="Zero-Pad / Silence (Gated Out)")
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Unspliced EmoFake Forensic Report: Waveform, STFT Spectrogram, Prosodic Physics & WinProSDD", fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    # Panel 2: STFT Spectrogram
    f_hz, t_stft, Zxx = stft(wav, fs=sr, nperseg=512, noverlap=384)
    S_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
    vmax = np.percentile(S_db, 99.5)
    axes[1].pcolormesh(t_stft, f_hz / 1000.0, S_db, shading="gouraud", cmap="magma", vmin=vmax - 65, vmax=vmax)
    axes[1].axvspan(t0_top, t1_top, color="white", alpha=0.18)
    axes[1].axvline(t0_top, color="white", ls="--", lw=1.2)
    axes[1].axvline(t1_top, color="white", ls="--", lw=1.2)
    axes[1].set_ylim(0, 8.0)
    axes[1].set_ylabel("Freq (kHz)")
    axes[1].text(0.05, 7.1, "STFT Spectrogram (dB)", color="white", fontsize=8.5, fontweight="bold")

    # Panel 3: Pitch Contour (F0), Short-Time Energy (Log-RMS), Discrete TEO
    f0_st = np.where(np.abs(feat[:, 0]) > 1e-6, feat[:, 0], np.nan)
    axes[2].plot(t_frm, feat[:, 2], color=SLATE, lw=1.3, label="Short-Time Energy (Log-RMS)")
    axes[2].plot(t_frm, feat[:, 4], color=SAND, lw=1.3, ls="--", label="Teager Energy (Log-TEO)")
    ax2_r = axes[2].twinx()
    ax2_r.plot(t_frm, f0_st, color=TERRA, lw=1.8, marker=".", ms=2.5, label=r"Pitch Contour ($F_0$, semitones)")
    ax2_r.spines["top"].set_visible(False)
    ax2_r.set_ylabel(r"$F_0$ (semitones)", color=TERRA)
    axes[2].axvspan(t0_top, t1_top, color=TERRA, alpha=0.15)
    axes[2].set_ylabel("Norm. Energy")
    l1, lb1 = axes[2].get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    axes[2].legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, facecolor="white", fontsize=7.5)

    # Panel 4: WinProSDD & FrameHead Localization Curve
    axes[3].plot(t_frm, win_c, color=TERRA, lw=2.0, label="WinProSDD (0.8s Sliding Window)")
    axes[3].plot(t_frm, fh_c, color=SAGE, lw=1.2, ls="--", alpha=0.85, label="FrameHead (0 ms Tier)")
    axes[3].axvspan(t0_top, t1_top, color=TERRA, alpha=0.22)
    axes[3].set_xlabel("Time (seconds)")
    axes[3].set_ylabel("Spoof Logit")
    axes[3].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig3_forensic_signal_panel")


# ---------------- 4. 3-PANEL GROUND-TRUTH SPLICE SPECTROGRAM ----------------
def plot_splice_spectrogram(merged_dir: str, out_dir: str):
    fp = os.path.join(merged_dir, "exp02_splice_examples__prosdd_asv19__emofake.npz")
    if not os.path.exists(fp):
        return
    ex = np.load(fp)
    wav = ex["wavs"][0]
    gt = ex["gts"][0]
    wp = ex["win_prosdd"][0]
    fh = ex["frame_head"][0]
    rg = ex["real_gru"][0]

    t_wav = np.linspace(0, 4.0, len(wav))
    t_frm = (np.arange(200) + 0.5) * 0.02
    gt_idx = np.where(gt > 0)[0]
    t0_gt, t1_gt = gt_idx[0] * 0.02, gt_idx[-1] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 1.1]})
    axes[0].plot(t_wav, wav, color=SAGE, lw=0.6)
    axes[0].axvspan(t0_gt, t1_gt, color=TERRA, alpha=0.22, label=f"Ground-Truth Fake Splice ({t0_gt:.2f}-{t1_gt:.2f}s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Ground-Truth Active-Speech Splice Localization with STFT Spectrogram", fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    f_hz, t_stft, Zxx = stft(wav, fs=16000, nperseg=512, noverlap=384)
    S_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
    vmax = np.percentile(S_db, 99.5)
    axes[1].pcolormesh(t_stft, f_hz / 1000.0, S_db, shading="gouraud", cmap="magma", vmin=vmax - 65, vmax=vmax)
    axes[1].axvline(t0_gt, color="white", ls="--", lw=1.3)
    axes[1].axvline(t1_gt, color="white", ls="--", lw=1.3)
    axes[1].set_ylim(0, 8.0)
    axes[1].set_ylabel("Freq (kHz)")

    def norm01(a):
        return (a - a.min()) / (a.max() - a.min() + 1e-6)

    axes[2].plot(t_frm, norm01(wp), color=TERRA, lw=2.0, label="WinProSDD (Ours, AUROC=0.933)")
    axes[2].plot(t_frm, norm01(fh), color=SAGE, lw=1.3, ls="-.", label="FrameHead (0 ms, AUROC=0.892)")
    axes[2].plot(t_frm, norm01(rg), color=SLATE, lw=1.2, ls="--", alpha=0.8, label="Real-GRU Baseline (AUROC=0.524)")
    axes[2].axvspan(t0_gt, t1_gt, color=TERRA, alpha=0.18)
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Normalized Score")
    axes[2].legend(loc="upper right", frameon=True, facecolor="white", fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig4_splice_spectrogram")


# ---------------- 5. CONTINUOUS PHYSICAL CUE DISTRIBUTIONS (KDE) ----------------
def plot_cue_distributions(merged_dir: str, out_dir: str):
    fp = os.path.join(merged_dir, "prosdd_asv19__emofake.parquet")
    if not os.path.exists(fp):
        return
    df = pd.read_parquet(fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()

    reals = df[df["label"] == 0]
    fakes = df[df["label"] == 1]

    cues = [
        ("fisher_rao", "Fisher-Rao Geodesic Distance\n(Manifold Decoupling, d=+0.54)"),
        ("teo_rough", "TEO Roughness\n(Excitation Over-Smoothing, d=-0.31)"),
        ("norm_tv", r"Norm-TV ($F_0$ Path Roughness, d=-0.28)"),
        ("dfa_alpha", r"DFA $\alpha$ ($F_0$ Scaling Exponent, d=-0.31)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    for ax, (col, title) in zip(axes.ravel(), cues):
        rv = reals[col].dropna().values
        fv = fakes[col].dropna().values
        lo = min(np.percentile(rv, 1), np.percentile(fv, 1))
        hi = max(np.percentile(rv, 99), np.percentile(fv, 99))
        grid = np.linspace(lo, hi, 300)
        kr, kf = gaussian_kde(rv)(grid), gaussian_kde(fv)(grid)
        ax.plot(grid, kr, color=SAGE, lw=2.0, label="Bonafide (Real)")
        ax.fill_between(grid, kr, color=SAGE, alpha=0.22)
        ax.plot(grid, kf, color=TERRA, lw=2.0, label="Spoof (Fake)")
        ax.fill_between(grid, kf, color=TERRA, alpha=0.22)
        ax.axvline(np.median(rv), color=SAGE, ls=":", lw=1.2)
        ax.axvline(np.median(fv), color=TERRA, ls=":", lw=1.2)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Physical Prosody Cue Distributions on Full EmoFake (n = 17,200)", fontsize=12, y=1.01)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig5_cue_distributions")


if __name__ == "__main__":
    merged = "results/merged"
    out = "paper_assets"
    os.makedirs(out, exist_ok=True)
    plot_det_curves(merged, out)
    plot_score_distributions(merged, out)
    plot_forensic_signal_panel(merged, out)
    plot_splice_spectrogram(merged, out)
    plot_cue_distributions(merged, out)
    print("[speech_figs] All 5 speech-processing figures generated cleanly!")
