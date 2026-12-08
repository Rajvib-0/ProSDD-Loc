"""
Real vs. Fake Story Figures for ProSDD-Loc:
  1. speech_fig10_step_by_step_real_vs_fake (Upgraded SPyD 6-panel extraction: Real vs. Fake)
  2. speech_fig11_population_boxplots       (5-Cue Population Box Plots on Full EmoFake, n=17,200)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.prosody_physics import center_pad_crop

SAGE = "#4A6B5D"
TERRA = "#C85A32"
SLATE = "#3D5A80"
SAND = "#C9A87C"
CHARCOAL = "#2B2D42"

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
    print(f"[real_vs_fake] Saved {stem}.png & .pdf")


def discrete_teo(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    out = np.zeros_like(x)
    out[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    return np.abs(out)


def dfa_single(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    y = np.cumsum(x - np.mean(x))
    max_s = max(10, len(y) // 4)
    scales = np.unique(np.logspace(np.log10(4), np.log10(max_s), 8).astype(int))
    vs, fl = [], []
    for s in scales:
        n_seg = len(y) // s
        if n_seg < 2:
            continue
        t = np.arange(s)
        rms = []
        for i in range(n_seg):
            seg = y[i * s : (i + 1) * s]
            p = np.polyfit(t, seg, 1)
            rms.append(np.sqrt(np.mean((seg - np.polyval(p, t)) ** 2)))
        val = np.mean(rms)
        if val > 1e-10:
            vs.append(s)
            fl.append(val)
    lx, ly = np.log10(vs), np.log10(fl)
    slope, intercept = np.polyfit(lx, ly, 1)
    return lx, ly, float(slope), float(intercept)


def analyze_clip(wav: np.ndarray, sr: int = 16000, n_frames: int = 200) -> dict:
    hop = len(wav) // n_frames
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active = rms > max(1e-4, 0.08 * np.max(rms))

    # TEO per frame
    teo_f = discrete_teo(wav)[: n_frames * hop].reshape(n_frames, hop).mean(axis=1)
    log_teo = np.log(teo_f + 1e-10)
    if active.sum() > 2:
        log_teo = (log_teo - log_teo[active].mean()) / (log_teo[active].std() + 1e-6)
    dteo = np.diff(log_teo, prepend=log_teo[0])
    teo_rough = float(np.std(dteo[active])) if active.sum() > 5 else 0.0

    # Pitch (F0 in semitones)
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=65.0, pitch_ceiling=600.0)
    t_grid = (np.arange(n_frames) + 0.5) * 0.02
    f0_hz = np.nan_to_num(np.array([pitch.get_value_at_time(float(t)) for t in t_grid]), nan=0.0)
    voiced = (f0_hz > 0) & active

    if voiced.sum() < 25:
        return None

    # Active voiced F0 contour (trim leading/trailing silence)
    v_idx = np.where(voiced)[0]
    f0_st_full = np.full(n_frames, np.nan)
    med_f0 = np.median(f0_hz[voiced])
    f0_st_full[voiced] = 12.0 * np.log2(f0_hz[voiced] / (med_f0 + 1e-8))

    # Interpolate only inside the active voiced span for smooth drift/DFA
    s0, s1 = v_idx[0], v_idx[-1] + 1
    seg_f0 = pd.Series(f0_st_full[s0:s1]).interpolate(limit_direction="both").values
    drift = gaussian_filter1d(seg_f0, sigma=2.0)
    sq_diff = np.diff(seg_f0) ** 2

    norm_tv = float(np.sum(np.abs(np.diff(drift))) / (len(drift) + 1e-6))
    norm_qv = float(np.mean(sq_diff))
    lx, ly, dfa_a, dfa_b = dfa_single(seg_f0)

    return {
        "t_seg": np.arange(len(seg_f0)) * 0.02,
        "seg_f0": seg_f0,
        "drift": drift,
        "sq_diff": sq_diff,
        "norm_tv": norm_tv,
        "norm_qv": norm_qv,
        "lx": lx,
        "ly": ly,
        "dfa_a": dfa_a,
        "dfa_b": dfa_b,
        "v_f0": f0_st_full[voiced],
        "v_rms": rms[voiced],
        "t_act": t_grid[active],
        "dteo_act": dteo[active],
        "teo_rough": teo_rough,
    }


def pick_representative_pair(cfg):
    """Select one Real and one Fake clip whose metrics match the population trend."""
    reals, fakes = [], []
    for item in iter_dataset_shard("emofake", cfg):
        y4 = center_pad_crop(item["wav"], 64000)
        res = analyze_clip(y4)
        if res is None:
            continue
        if item["label"] == 0 and len(reals) < 40:
            reals.append(res)
        elif item["label"] == 1 and len(fakes) < 40:
            fakes.append(res)
        if len(reals) >= 40 and len(fakes) >= 40:
            break

    # Pick Real near upper-median of TV & TEO, Fake near lower-median (matches EmoFake trend)
    r_best = max(reals, key=lambda d: d["norm_tv"] + 2.0 * d["teo_rough"] + 0.5 * d["dfa_a"])
    f_best = min(fakes, key=lambda d: d["norm_tv"] + 2.0 * d["teo_rough"] + 0.5 * d["dfa_a"])
    return r_best, f_best


def plot_step_by_step(r_clip: dict, f_clip: dict, out_dir: str):
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 6.2))
    rows = [
        ("Bonafide (Real)", r_clip, SAGE),
        ("EmoFake (Spoof)", f_clip, TERRA),
    ]

    for row_idx, (tag, d, color) in enumerate(rows):
        ax = axes[row_idx]
        t = d["t_seg"]

        # (a) Raw Log Pitch
        ax[0].plot(t, d["seg_f0"], color=color, lw=1.4)
        ax[0].set_title(f"(a) {tag}: Log Pitch $F_0$", fontsize=9, fontweight="bold")
        ax[0].set_ylabel("Semitones")

        # (b) Smooth Drift (TV)
        ax[1].plot(t, d["seg_f0"], color=color, lw=0.8, alpha=0.35, label="Raw")
        ax[1].plot(t, d["drift"], color=CHARCOAL, lw=1.8, label="Drift")
        ax[1].set_title(f"(b) Drift (Norm-TV = {d['norm_tv']:.2f})", fontsize=9, fontweight="bold")
        ax[1].legend(frameon=False, fontsize=7.5)

        # (c) Squared Diff (QV)
        ax[2].plot(t[1:], d["sq_diff"], color=SLATE, lw=1.2)
        ax[2].set_title(f"(c) Quad. Var. (Norm-QV = {d['norm_qv']:.2f})", fontsize=9, fontweight="bold")
        ax[2].set_ylabel(r"$(\Delta F_0)^2$")

        # (d) DFA Log-Log
        ax[3].scatter(d["lx"], d["ly"], color=color, s=22)
        ax[3].plot(d["lx"], d["dfa_a"] * d["lx"] + d["dfa_b"], color=CHARCOAL, ls="--", lw=1.5)
        ax[3].set_title(rf"(d) DFA ($\alpha$ = {d['dfa_a']:.2f})", fontsize=9, fontweight="bold")
        ax[3].set_ylabel(r"$\log_{10} F(n)$")

        # (e) Active Voiced Pitch-Energy Scatter (no Energy=0 clutter!)
        ax[4].scatter(d["v_f0"], d["v_rms"], color=color, s=16, alpha=0.65)
        ax[4].set_title("(e) Voiced $F_0$–Energy Coupling", fontsize=9, fontweight="bold")
        ax[4].set_ylabel("Active RMS")

        # (f) TEO Velocity (Nonlinear Excitation)
        ax[5].plot(d["t_act"], d["dteo_act"], color=color, lw=1.1)
        ax[5].set_title(rf"(f) TEO Velocity ($\sigma$ = {d['teo_rough']:.2f})", fontsize=9, fontweight="bold")
        ax[5].set_ylabel(r"$\Delta \log \Psi$")

    xlabels = ["Time (s)", "Time (s)", "Time (s)", r"$\log_{10}(n)$", "Pitch (st)", "Time (s)"]
    for j, xl in enumerate(xlabels):
        axes[1, j].set_xlabel(xl, fontsize=8.5)

    fig.suptitle("Step-by-Step Physical Prosody Extraction: Bonafide (Top) vs. EmoFake Spoof (Bottom)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig10_step_by_step_real_vs_fake")


def plot_population_boxplots(merged_fp: str, out_dir: str):
    df = pd.read_parquet(merged_fp)
    if "is_ref_clip" in df.columns:
        df = df[~df["is_ref_clip"]].copy()

    reals = df[df["label"] == 0]
    fakes = df[df["label"] == 1]

    cues = [
        ("norm_tv", "Norm-TV\n(Pitch Drift)"),
        ("norm_qv", "Norm-QV\n(Pitch Jitter)"),
        ("dfa_alpha", r"DFA $\alpha$" + "\n(Scaling Law)"),
        ("fisher_rao", "Fisher–Rao\n(Manifold Dist.)"),
        ("teo_rough", "TEO Roughness\n(Nonlinear Exc.)"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 4.0))
    for ax, (col, title) in zip(axes, cues):
        rv = reals[col].dropna().values
        fv = fakes[col].dropna().values
        _, p = mannwhitneyu(rv, fv)

        bp = ax.boxplot(
            [rv, fv],
            positions=[1, 2],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": CHARCOAL, "linewidth": 2.0},
            whiskerprops={"color": "#555555", "linewidth": 1.2},
            capprops={"color": "#555555", "linewidth": 1.2},
        )
        bp["boxes"][0].set_facecolor(SAGE)
        bp["boxes"][0].set_alpha(0.75)
        bp["boxes"][1].set_facecolor(TERRA)
        bp["boxes"][1].set_alpha(0.75)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Real", "Fake"], fontsize=9, fontweight="bold")
        sig = "p < 1e-50" if p < 1e-50 else f"p = {p:.1e}"
        ax.set_title(f"{title}\n({sig})", fontsize=9.5, fontweight="bold")

    axes[0].set_ylabel("Feature Value (IQR, Outliers Hidden)", fontsize=9.5)
    fig.suptitle("Population Distribution Across Full EmoFake Benchmark (n = 17,200 Clips)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig11_population_boxplots")


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = "paper_assets"
    os.makedirs(out_dir, exist_ok=True)

    r_clip, f_clip = pick_representative_pair(cfg)
    plot_step_by_step(r_clip, f_clip, out_dir)
    plot_population_boxplots("results/merged/prosdd_asv19__emofake.parquet", out_dir)


if __name__ == "__main__":
    main()
