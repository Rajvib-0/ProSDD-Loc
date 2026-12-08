"""
Formula-to-Visual Diagnostic Panel (speech_fig9_formula_diagnostics):
  (A) Norm-TV / Norm-QV: Zoomed F0 contour (Real vs. Fake)
  (B) DFA alpha: Log-log fluctuation scaling plot with fitted slopes
  (C) Fisher-Rao Manifold: 2D Covariance Ellipses (dF0 vs. dLogRMS)
  (D) Active-Speech Gating: FrameHead logits on Zero-Pad vs. Active Speech
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import yaml
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.prosody_physics import center_pad_crop

SAGE = "#4A6B5D"
TERRA = "#C85A32"
SLATE = "#3D5A80"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def extract_local_physics(wav: np.ndarray, sr: int = 16000, n_frames: int = 200) -> dict:
    """Self-contained 200-frame extraction of F0 (semitones), dF0, log-RMS, dLogRMS, and active mask."""
    hop = len(wav) // n_frames
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active_mask = rms > max(1e-4, 0.08 * np.max(rms))

    log_rms = np.log(rms + 1e-8)
    if active_mask.sum() > 2:
        log_rms = (log_rms - log_rms[active_mask].mean()) / (log_rms[active_mask].std() + 1e-6)
    drms = np.diff(log_rms, prepend=log_rms[0])

    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=65.0, pitch_ceiling=600.0)
    t_grid = (np.arange(n_frames) + 0.5) * 0.02
    f0_hz = np.array([pitch.get_value_at_time(float(t)) for t in t_grid], dtype=np.float64)
    f0_hz = np.nan_to_num(f0_hz, nan=0.0)
    voiced = f0_hz > 0

    f0_st = np.zeros(n_frames, dtype=np.float64)
    if voiced.sum() > 2:
        med = np.median(f0_hz[voiced])
        f0_st[voiced] = 12.0 * np.log2(f0_hz[voiced] / (med + 1e-8))
        f0_st[voiced] = (f0_st[voiced] - f0_st[voiced].mean()) / (f0_st[voiced].std() + 1e-6)
    df0 = np.diff(f0_st, prepend=f0_st[0])
    df0[~voiced] = 0.0

    feats = np.column_stack([f0_st, df0, log_rms, drms])
    return {"feats": feats, "active_mask": active_mask, "voiced": voiced}


def dfa_curve(x: np.ndarray):
    """Return log10(scales), log10(F(n)), and fitted slope alpha."""
    x = np.asarray(x, dtype=np.float64)
    y = np.cumsum(x - np.mean(x))
    scales = np.unique(np.logspace(np.log10(4), np.log10(max(12, len(y) // 4)), 12).astype(int))
    flucts, valid_s = [], []
    for s in scales:
        n_seg = len(y) // s
        if n_seg < 2:
            continue
        rms = []
        t = np.arange(s)
        for i in range(n_seg):
            seg = y[i * s : (i + 1) * s]
            p = np.polyfit(t, seg, 1)
            rms.append(np.sqrt(np.mean((seg - np.polyval(p, t)) ** 2)))
        val = np.mean(rms)
        if val > 1e-10:
            valid_s.append(s)
            flucts.append(val)
    lx, ly = np.log10(valid_s), np.log10(flucts)
    slope, intercept = np.polyfit(lx, ly, 1)
    return lx, ly, slope, intercept


def draw_cov_ellipse(ax, pts, color, label, n_std=1.8):
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-8))
    ell = Ellipse(xy=mean, width=w, height=h, angle=theta, edgecolor=color, facecolor=color, alpha=0.18, lw=2.2)
    ax.add_patch(ell)
    ax.plot(mean[0], mean[1], "o", color=color, ms=6, label=label)


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    r_feats, f_feats = [], []
    for item in iter_dataset_shard("emofake", cfg):
        y4 = center_pad_crop(item["wav"], 64000)
        phys = extract_local_physics(y4, sr=16000)
        if item["label"] == 0 and len(r_feats) < 60:
            r_feats.append(phys)
        elif item["label"] == 1 and len(f_feats) < 60:
            f_feats.append(phys)
        if len(r_feats) >= 60 and len(f_feats) >= 60:
            break

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8))

    # --- PANEL A: Norm-TV / Norm-QV on Zoomed Pitch Contour ---
    ax = axes[0, 0]
    def get_voiced_f0(p):
        f0 = p["feats"][:, 0]
        idx = np.where(p["voiced"])[0]
        return f0[idx[0] : idx[-1] + 1] if len(idx) > 10 else f0

    f0_r = get_voiced_f0(r_feats[0])[:60]
    f0_f = get_voiced_f0(f_feats[0])[:60]
    tv_r = np.mean(np.abs(np.diff(f0_r)))
    tv_f = np.mean(np.abs(np.diff(f0_f)))

    ax.plot(np.arange(len(f0_r)) * 0.02, f0_r, color=SAGE, lw=2.0, label=f"Bonafide $F_0$ (Norm-TV = {tv_r:.2f})")
    ax.plot(np.arange(len(f0_f)) * 0.02, f0_f, color=TERRA, lw=2.0, ls="--", label=f"EmoFake $F_0$ (Norm-TV = {tv_f:.2f})")
    ax.set_xlabel("Active Speech Time (s)")
    ax.set_ylabel("Normalized Pitch $F_0$ (semitones)")
    ax.set_title("(A) Pitch Micro-Dynamics: Norm-TV Over-Smoothing", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)

    # --- PANEL B: DFA alpha Log-Log Scaling Plot ---
    ax = axes[0, 1]
    r_f0_all = np.concatenate([get_voiced_f0(p) for p in r_feats[:25]])
    f_f0_all = np.concatenate([get_voiced_f0(p) for p in f_feats[:25]])
    lx_r, ly_r, a_r, b_r = dfa_curve(r_f0_all[:1500])
    lx_f, ly_f, a_f, b_f = dfa_curve(f_f0_all[:1500])

    ax.scatter(lx_r, ly_r, color=SAGE, s=28, alpha=0.8)
    ax.plot(lx_r, a_r * lx_r + b_r, color=SAGE, lw=2.0, label=rf"Bonafide Slope ($\alpha = {a_r:.2f}$)")
    ax.scatter(lx_f, ly_f, color=TERRA, s=28, alpha=0.8)
    ax.plot(lx_f, a_f * lx_f + b_f, color=TERRA, lw=2.0, ls="--", label=rf"EmoFake Slope ($\alpha = {a_f:.2f}$)")
    ax.set_xlabel(r"$\log_{10}(\text{Window Scale } n)$")
    ax.set_ylabel(r"$\log_{10}(\text{Fluctuation } F(n))$")
    ax.set_title(r"(B) DFA $\alpha$: Long-Range Prosodic Scaling Law", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)

    # --- PANEL C: Fisher-Rao 2D Prosody-Energy Manifold ---
    ax = axes[1, 0]
    r_pts = np.vstack([p["feats"][p["voiced"] & p["active_mask"], :][:, [1, 3]] for p in r_feats])
    f_pts = np.vstack([p["feats"][p["voiced"] & p["active_mask"], :][:, [1, 3]] for p in f_feats])
    rng = np.random.default_rng(42)
    r_sub = r_pts[rng.choice(len(r_pts), min(400, len(r_pts)), replace=False)]
    f_sub = f_pts[rng.choice(len(f_pts), min(400, len(f_pts)), replace=False)]
    ax.scatter(r_sub[:, 0], r_sub[:, 1], color=SAGE, s=8, alpha=0.18)
    ax.scatter(f_sub[:, 0], f_sub[:, 1], color=TERRA, s=8, alpha=0.18)
    draw_cov_ellipse(ax, r_pts, SAGE, "Bonafide Reference Manifold")
    draw_cov_ellipse(ax, f_pts, TERRA, "EmoFake Spoof Manifold")
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel(r"Pitch Velocity ($\Delta F_0$)")
    ax.set_ylabel(r"Energy Velocity ($\Delta \log\text{RMS}$)")
    ax.set_title(r"(C) Fisher-Rao Geometry: $F_0$-Energy Manifold Shift", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)

    # --- PANEL D: Active-Speech Gating (Shortcut Exposure) ---
    ax = axes[1, 1]
    ex = np.load("results/merged/exp03_forensic_cases__prosdd_asv19__emofake.npz")
    act = ex["acts"][0].astype(bool)
    fh = ex["frame_head"][0]
    wp = ex["win_prosdd"][0]
    t_frm = (np.arange(200) + 0.5) * 0.02

    ax.fill_between(t_frm, fh.min() - 0.5, fh.max() + 0.5, where=~act, color="#CCCCCC", alpha=0.45, label="Zero-Pad / Silence (Gated Out)")
    ax.plot(t_frm, fh, color=SLATE, lw=1.4, ls="--", label="Base FrameHead Logits")
    ax.plot(t_frm, wp, color=TERRA, lw=2.2, label="WinProSDD (Active Speech)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Spoof Logit")
    ax.set_title("(D) Active-Speech Gating & WinProSDD Localization", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8)

    fig.suptitle("How ProSDD-Loc Separates Real vs. Fake: Formula-to-Visual Diagnostics", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs("paper_assets", exist_ok=True)
    fig.savefig("paper_assets/speech_fig9_formula_diagnostics.png", dpi=300, bbox_inches="tight")
    fig.savefig("paper_assets/speech_fig9_formula_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[formula_diag] Saved paper_assets/speech_fig9_formula_diagnostics.png & .pdf")


if __name__ == "__main__":
    main()
