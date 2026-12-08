"""
Nonlinear & Spectrogram-Quality Speech Analysis for ProSDD-Loc:
  1. speech_fig6_nonlinear_teo_phase  (Subband TEO energy + Nonlinear TEO Phase-Space Portrait)
  2. speech_fig7_spectrogram_quality  (Real vs. Fake Narrowband STFT + Mean PSD 0-8 kHz)
  3. speech_fig8_quality_vs_physics   (Spectral Flatness, HF Ratio, Spectral Flux distributions)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.signal import butter, sosfilt, stft, welch
from scipy.stats import gaussian_kde, mannwhitneyu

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
    print(f"[nl_quality] Saved {stem}.png & .pdf")


def discrete_teo(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    out = np.zeros_like(x)
    out[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    return np.abs(out)


def subband_teo_roughness(wav: np.ndarray, sr: int = 16000) -> dict:
    """Compute TEO velocity std in 3 bands: Low (80-2000 Hz), Mid (2000-4000 Hz), High (4000-7800 Hz)."""
    bands = {"Low (0-2 kHz)": (80, 2000), "Mid (2-4 kHz)": (2000, 4000), "High (4-8 kHz)": (4000, 7800)}
    hop = len(wav) // 200
    res = {}
    for name, (lo, hi) in bands.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        xb = sosfilt(sos, wav)
        t_eng = discrete_teo(xb)[: 200 * hop].reshape(200, hop).mean(axis=1)
        lt = np.log(t_eng + 1e-10)
        lt = (lt - lt.mean()) / (lt.std() + 1e-6)
        res[name] = float(np.std(np.diff(lt)))
    return res


def spectral_quality_metrics(wav: np.ndarray, sr: int = 16000) -> dict:
    """Compute PSD, High-Freq Ratio (4-8 kHz), Spectral Flatness (Wiener entropy), and Spectral Flux."""
    freqs, Pxx = welch(wav, fs=sr, nperseg=1024, noverlap=512)
    Pxx = np.maximum(Pxx, 1e-14)
    psd_db = 10.0 * np.log10(Pxx)

    # High-frequency energy ratio (4-8 kHz vs total)
    hf_ratio = float(Pxx[freqs >= 4000].sum() / (Pxx.sum() + 1e-14))

    # Spectral flatness (geometric mean / arithmetic mean of power spectrum)
    geo_mean = np.exp(np.mean(np.log(Pxx)))
    arith_mean = np.mean(Pxx)
    flatness = float(geo_mean / (arith_mean + 1e-14))

    # Spectral flux from STFT magnitude
    _, _, Zxx = stft(wav, fs=sr, nperseg=512, noverlap=384)
    mag = np.abs(Zxx)
    mag_norm = mag / (np.linalg.norm(mag, axis=0, keepdims=True) + 1e-8)
    flux = float(np.mean(np.sqrt(np.sum(np.diff(mag_norm, axis=1) ** 2, axis=0))))

    return {"freqs": freqs, "psd_db": psd_db, "hf_ratio": hf_ratio, "flatness": flatness, "flux": flux}


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "paper_assets"
    os.makedirs(out_dir, exist_ok=True)

    # Collect 200 real + 200 fake clips from EmoFake
    reals, fakes = [], []
    for item in iter_dataset_shard("emofake", cfg):
        y4 = center_pad_crop(item["wav"], 64000)
        if item["label"] == 0 and len(reals) < 200:
            reals.append(y4)
        elif item["label"] == 1 and len(fakes) < 200:
            fakes.append(y4)
        if len(reals) >= 200 and len(fakes) >= 200:
            break

    print(f"[nl_quality] Collected {len(reals)} real + {len(fakes)} fake EmoFake clips.")

    # Compute metrics
    r_sub = [subband_teo_roughness(w) for w in reals]
    f_sub = [subband_teo_roughness(w) for w in fakes]
    r_sq = [spectral_quality_metrics(w) for w in reals]
    f_sq = [spectral_quality_metrics(w) for w in fakes]

    # ---------------- FIG 6: Subband TEO + Nonlinear Phase-Space Portrait ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    band_names = ["Low (0-2 kHz)", "Mid (2-4 kHz)", "High (4-8 kHz)"]
    r_means = [np.mean([d[b] for d in r_sub]) for b in band_names]
    f_means = [np.mean([d[b] for d in f_sub]) for b in band_names]
    r_se = [np.std([d[b] for d in r_sub]) / np.sqrt(len(r_sub)) for b in band_names]
    f_se = [np.std([d[b] for d in f_sub]) / np.sqrt(len(f_sub)) for b in band_names]

    x = np.arange(len(band_names))
    w = 0.34
    ax1.bar(x - w / 2, r_means, yerr=r_se, width=w, color=SAGE, capsize=3, label="Bonafide (Real)")
    ax1.bar(x + w / 2, f_means, yerr=f_se, width=w, color=TERRA, capsize=3, label="Spoof (Fake)")
    for i, b in enumerate(band_names):
        _, p = mannwhitneyu([d[b] for d in r_sub], [d[b] for d in f_sub])
        sig = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
        ax1.text(i, max(r_means[i], f_means[i]) + 0.015, sig, ha="center", fontsize=10, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(band_names)
    ax1.set_ylabel(r"Subband TEO Roughness ($\sigma_{\Delta\log\Psi}$)")
    ax1.set_title("Subband Nonlinear TEO Modulation (n=400)", fontweight="bold")
    ax1.legend(frameon=False)

    # Panel 2: Nonlinear TEO Phase-Space Portrait (log-TEO vs d(log-TEO)) for a representative Real vs Fake
    def teo_phase(wav):
        hop = len(wav) // 200
        t_e = discrete_teo(wav)[: 200 * hop].reshape(200, hop).mean(axis=1)
        lt = np.log(t_e + 1e-8)
        lt = (lt - lt.mean()) / (lt.std() + 1e-6)
        dlt = np.diff(lt, prepend=lt[0])
        return lt, dlt

    lt_r, dlt_r = teo_phase(reals[0])
    lt_f, dlt_f = teo_phase(fakes[0])
    ax2.plot(lt_r, dlt_r, color=SAGE, lw=1.1, alpha=0.85, label="Bonafide Trajectory")
    ax2.plot(lt_f, dlt_f, color=TERRA, lw=1.1, alpha=0.85, label="Expressive Fake Trajectory")
    ax2.set_xlabel(r"Normalized $\log\Psi[t]$ (Nonlinear Energy)")
    ax2.set_ylabel(r"Velocity $\Delta\log\Psi[t]$")
    ax2.set_title("Nonlinear TEO Phase-Space Portrait", fontweight="bold")
    ax2.legend(frameon=False)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig6_nonlinear_teo_phase")

    # ---------------- FIG 7: Narrowband STFT Spectrograms + Mean PSD (0-8 kHz) ----------------
    fig = plt.figure(figsize=(10.5, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    ax_r = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1], sharey=ax_r)
    ax_psd = fig.add_subplot(gs[1, :])

    for ax, wav, title in [(ax_r, reals[0], "Bonafide Narrowband STFT Spectrogram"),
                           (ax_f, fakes[0], "EmoFake Narrowband STFT Spectrogram")]:
        f_hz, t_s, Zxx = stft(wav, fs=16000, nperseg=1024, noverlap=768)  # narrowband for harmonics
        S_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
        vmax = np.percentile(S_db, 99.5)
        ax.pcolormesh(t_s, f_hz / 1000.0, S_db, shading="gouraud", cmap="magma", vmin=vmax - 65, vmax=vmax)
        ax.set_ylim(0, 8.0)
        ax.set_xlabel("Time (s)")
        ax.set_title(title, fontsize=10, fontweight="bold")
    ax_r.set_ylabel("Frequency (kHz)")

    freqs = r_sq[0]["freqs"] / 1000.0
    r_psds = np.stack([d["psd_db"] for d in r_sq])
    f_psds = np.stack([d["psd_db"] for d in f_sq])
    r_m, r_s = r_psds.mean(axis=0), r_psds.std(axis=0)
    f_m, f_s = f_psds.mean(axis=0), f_psds.std(axis=0)

    ax_psd.plot(freqs, r_m, color=SAGE, lw=2.0, label="Bonafide Mean PSD (n=200)")
    ax_psd.fill_between(freqs, r_m - 0.5 * r_s, r_m + 0.5 * r_s, color=SAGE, alpha=0.18)
    ax_psd.plot(freqs, f_m, color=TERRA, lw=2.0, label="EmoFake Mean PSD (n=200)")
    ax_psd.fill_between(freqs, f_m - 0.5 * f_s, f_m + 0.5 * f_s, color=TERRA, alpha=0.18)
    ax_psd.axvspan(4.0, 8.0, color=SAND, alpha=0.15, label="High-Frequency Vocoder Band (4-8 kHz)")
    ax_psd.set_xlim(0, 8.0)
    ax_psd.set_xlabel("Frequency (kHz)")
    ax_psd.set_ylabel("Power Spectral Density (dB/Hz)")
    ax_psd.set_title("Mean Power Spectral Density (PSD): Harmonic & High-Frequency Quality Audit", fontweight="bold")
    ax_psd.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig7_spectrogram_quality")

    # ---------------- FIG 8: Spectral Quality Metric Distributions (KDE) ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    q_specs = [
        ("hf_ratio", "High-Freq Energy Ratio\n(4-8 kHz / Total)"),
        ("flatness", "Spectral Flatness\n(Wiener Entropy)"),
        ("flux", "Spectral Flux\n(Frame-to-Frame Change)"),
    ]
    for ax, (key, title) in zip(axes, q_specs):
        rv = np.array([d[key] for d in r_sq])
        fv = np.array([d[key] for d in f_sq])
        _, p = mannwhitneyu(rv, fv)
        lo = min(np.percentile(rv, 1), np.percentile(fv, 1))
        hi = max(np.percentile(rv, 99), np.percentile(fv, 99))
        grid = np.linspace(lo, hi, 300)
        kr, kf = gaussian_kde(rv)(grid), gaussian_kde(fv)(grid)
        ax.plot(grid, kr, color=SAGE, lw=2.0, label="Bonafide")
        ax.fill_between(grid, kr, color=SAGE, alpha=0.22)
        ax.plot(grid, kf, color=TERRA, lw=2.0, label="EmoFake")
        ax.fill_between(grid, kf, color=TERRA, alpha=0.22)
        ax.set_title(f"{title}\n(p = {p:.1e})", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    save_fig(fig, out_dir, "speech_fig8_quality_vs_physics")


if __name__ == "__main__":
    main()
