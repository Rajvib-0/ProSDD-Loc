"""
Generate Publication-Ready 300 DPI Figures & Booktabs LaTeX Tables from results/merged/.
Clean minimalist palette: sage green (#4A6B5D), burnt terracotta (#C85A32), slate (#3D5A80), sand (#D9C5B2).
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SAGE = "#4A6B5D"
TERRA = "#C85A32"
SLATE = "#3D5A80"
SAND = "#C9A87C"
CHARCOAL = "#2B2D42"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def save_fig(fig, out_dir: str, stem: str):
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] Saved {stem}.png & .pdf")


def build_detection_table_and_shortcut_plot(summary: dict, out_dir: str):
    # LaTeX Table 1: Detection Benchmark
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Detection performance (EER\% $\downarrow$ / AUROC $\uparrow$) across full evaluation benchmarks.}",
        r"\label{tab:main_detection}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Model / Dataset} & \textbf{Physics-Only} & \textbf{Base ProSDD} & \textbf{Active-Gated} & \textbf{ProSDD-Loc (Cal.)} \\",
        r"\midrule",
    ]
    keys, pad_l, pau_l, act_l = [], [], [], []
    for k, v in summary.items():
        d = v["detection"]
        label = k.replace("_", "\\_")
        lines.append(
            f"{label} & {d['physics_only']['eer']:.2f} / {d['physics_only']['auroc']:.4f} "
            f"& {d['base_prosdd']['eer']:.2f} / {d['base_prosdd']['auroc']:.4f} "
            f"& {d['active_prosdd']['eer']:.2f} / {d['active_prosdd']['auroc']:.4f} "
            f"& \textbf{{{d['prosdd_loc_calibrated']['eer']:.2f}}} / \textbf{{{d['prosdd_loc_calibrated']['auroc']:.4f}}} \\"
        )
        sc = v["shortcut_audit"]
        keys.append(k.replace("__", "\n"))
        pad_l.append(sc["fake_logit_zero_pad"])
        pau_l.append(sc["fake_logit_pause"])
        act_l.append(sc["fake_logit_active"])

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(out_dir, "table1_detection.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Fig 1: Shortcut Audit Bar Chart (Zero-Pad vs Pause vs Active Speech)
    if keys:
        x = np.arange(len(keys))
        w = 0.25
        fig, ax = plt.subplots(figsize=(max(6, 2.6 * len(keys)), 4.0))
        ax.bar(x - w, pad_l, width=w, label="Zero-Padding", color=TERRA)
        ax.bar(x, pau_l, width=w, label="Internal Pause", color=SAND)
        ax.bar(x + w, act_l, width=w, label="Active Speech", color=SAGE)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, fontsize=9)
        ax.set_ylabel("Mean Frame Spoof Logit (Fakes)")
        ax.set_title("ProSDD Temporal Shortcut Audit: Zero-Padding vs. Active Speech")
        ax.legend(frameon=False)
        save_fig(fig, out_dir, "fig1_shortcut_audit")


def build_physical_cue_plot_and_table(summary: dict, out_dir: str):
    # Pick first EmoFake run if available, else first run
    target_key = next((k for k in summary if "emofake" in k.lower()), next(iter(summary)))
    cues = summary[target_key]["physical_cues"]

    names = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
    pretty = ["Norm-TV\n(F0 Path)", "Norm-QV\n(F0 Jitter)", "DFA $\\alpha$\n(Scaling)", "Fisher-Rao\n(Manifold)", "TEO Rough.\n(Excitation)"]
    ds = [cues[n]["cohens_d"] for n in names]
    ps = [cues[n]["p_value"] for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    colors = [TERRA if d > 0 else SAGE for d in ds]
    bars = ax.barh(pretty, ds, color=colors, height=0.58)
    ax.axvline(0, color=CHARCOAL, lw=1.0)
    for bar, d, pv in zip(bars, ds, ps):
        sig = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "ns"))
        offset = 0.03 if d >= 0 else -0.03
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, bar.get_y() + bar.get_height() / 2, f"d={d:+.2f} ({sig})", va="center", ha=ha, fontsize=9)
    ax.set_xlabel("Effect Size (Cohen's d: Fake minus Real)")
    ax.set_title(f"Physical Prosody Signature ({target_key}): Over-Smoothing vs. Manifold Decoupling")
    ax.set_xlim(min(ds) - 0.35, max(ds) + 0.35)
    save_fig(fig, out_dir, "fig2_physical_cues")


def build_splice_and_faithfulness_plots(merged_dir: str, out_dir: str):
    # Exp 2 Splice Localization
    sp_fps = sorted(glob.glob(os.path.join(merged_dir, "exp02_splice_gt__*.parquet")))
    if sp_fps:
        df = pd.read_parquet(sp_fps[0])
        methods = [("real_gru", "Real-GRU"), ("cnn_grad", "CNN-Grad"), ("frame_head", "FrameHead\n(0 ms)"), ("win_prosdd", "WinProSDD\n(Ours)")]
        aucs = [df[f"{m}_auroc"].mean() for m, _ in methods]
        hits = [df[f"{m}_hit"].mean() * 100.0 for m, _ in methods]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
        labs = [lbl for _, lbl in methods]
        cols = [SAND, SLATE, SAGE, TERRA]
        ax1.bar(labs, aucs, color=cols, width=0.55)
        ax1.axhline(0.5, color=CHARCOAL, ls=":", lw=1.0, label="Chance")
        ax1.set_ylim(0.35, 1.05)
        ax1.set_ylabel("Active Frame-AUROC")
        ax1.set_title(f"Ground-Truth Splice Localization (n={len(df)})")
        for i, v in enumerate(aucs):
            ax1.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

        ax2.bar(labs, hits, color=cols, width=0.55)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Peak Hit Rate (%)")
        ax2.set_title("Peak Localization Accuracy")
        for i, v in enumerate(hits):
            ax2.text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
        save_fig(fig, out_dir, "fig3_splice_localization")

        # Save example splice overlay if npz exists
        ex_fp = sp_fps[0].replace("exp02_splice_gt__", "exp02_splice_examples__").replace(".parquet", ".npz")
        if os.path.exists(ex_fp):
            ex = np.load(ex_fp)
            t_ax = (np.arange(200) + 0.5) * 0.02
            fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.2), sharex=True)
            axes[0].plot(np.linspace(0, 4, 64000), ex["wavs"][0], lw=0.5, color=SAGE)
            gt0 = ex["gts"][0]
            axes[0].fill_between(t_ax, -1, 1, where=gt0 > 0, color=TERRA, alpha=0.2, label="Ground-Truth Fake Splice")
            axes[0].set_ylabel("Amplitude")
            axes[0].legend(loc="upper right", frameon=False, fontsize=8)
            axes[0].set_title("Qualitative Ground-Truth Splice Localization")

            wp = ex["win_prosdd"][0]
            wp_n = (wp - wp.min()) / (wp.max() - wp.min() + 1e-6)
            rg = ex["real_gru"][0]
            rg_n = (rg - rg.min()) / (rg.max() - rg.min() + 1e-6)
            axes[1].plot(t_ax, wp_n, color=TERRA, lw=1.8, label="WinProSDD (Ours)")
            axes[1].plot(t_ax, rg_n, color=SLATE, lw=1.2, ls="--", alpha=0.8, label="Real-GRU Baseline")
            axes[1].fill_between(t_ax, 0, 1, where=gt0 > 0, color=TERRA, alpha=0.15)
            axes[1].set_xlabel("Time (s)")
            axes[1].set_ylabel("Normalized Score")
            axes[1].legend(loc="upper right", frameon=False, fontsize=8)
            save_fig(fig, out_dir, "fig4_splice_case_study")

    # Exp 3 Contiguous-Block Faithfulness
    f_fps = sorted(glob.glob(os.path.join(merged_dir, "exp03_faithfulness__*.parquet")))
    if f_fps:
        df = pd.read_parquet(f_fps[0])
        methods = [("real_gru", "Real-GRU"), ("frame_head", "FrameHead"), ("cnn_grad", "CNN-Grad"), ("win_prosdd", "WinProSDD")]
        x = np.arange(len(methods))
        w = 0.25
        top_v = [df[f"{m}_drop_top"].mean() for m, _ in methods]
        rnd_v = [df[f"{m}_drop_rand"].mean() for m, _ in methods]
        bot_v = [df[f"{m}_drop_bot"].mean() for m, _ in methods]

        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.bar(x - w, top_v, width=w, label="Delete Top 0.6s (Flagged)", color=TERRA)
        ax.bar(x, rnd_v, width=w, label="Delete Random 0.6s", color=SAND)
        ax.bar(x + w, bot_v, width=w, label="Delete Bottom 0.6s (Calmest)", color=SAGE)
        ax.axhline(0, color=CHARCOAL, lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods])
        ax.set_ylabel("Spoof Logit Drop ($\\Delta S$, higher = more faithful)")
        ax.set_title(f"Matched Contiguous-Block Deletion Faithfulness (n={len(df)} fakes)")
        ax.legend(frameon=False)
        save_fig(fig, out_dir, "fig5_contiguous_faithfulness")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged_dir", default="results/merged")
    p.add_argument("--out_dir", default="paper_assets")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sum_fp = os.path.join(args.merged_dir, "summary_exp04.json")
    if os.path.exists(sum_fp):
        with open(sum_fp, "r", encoding="utf-8") as f:
            summary = json.load(f)
        build_detection_table_and_shortcut_plot(summary, args.out_dir)
        build_physical_cue_plot_and_table(summary, args.out_dir)
    else:
        print(f"[figures] Skipping Exp 1/4 plots (run exp04_cue_and_calibration.py first to create {sum_fp}).")

    build_splice_and_faithfulness_plots(args.merged_dir, args.out_dir)
    print(f"[figures] Done! All assets written to {args.out_dir}/")


if __name__ == "__main__":
    main()
