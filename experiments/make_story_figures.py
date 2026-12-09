"""
Presentation + paper figures that tell the story, one question per figure.  Run AFTER exp12_story_analysis.py.

  fig00_pipeline            what the system does (detector -> where -> why)
  fig01_reproduction        our frozen-ProSDD numbers vs the published ProSDD / baseline numbers (sanity + context)
  fig02_score_distributions real vs fake detector score + the "unreliable zone"
  fig03_cue_effects         how strongly each physical cue separates real from fake (Cohen's d with CI)  [horizontal]
  fig04_cue_distributions   real vs fake distributions of each cue per dataset                          [violins]
  fig05_orthogonality       cue x detector-logit and cue x cue correlations                             [heatmaps]
  fig06_detection_ladder    EER with 95% CI: base / active / cues-only / fusion / zero-shot / generic controls
  fig07_delta_forest        paired change in EER with CI (gating, fusion, zero-shot, controls)           [forest]
  fig08_rescue              can cues separate the detector's OWN errors? in-domain vs zero-shot vs controls
  fig09_confidence_strata   *central* : where is the detector unreliable, and do the cues help THERE?
  fig10_error_slice         scatter: detector logit vs cue score, errors highlighted
  fig11_ablation            drop-one / add-one cue                                                      [heatmaps]
  fig12_attack_emotion      per-attack EER and per-emotion false-positive rate
  fig13_shortcut            zero-padding shortcut audit (+ how strong padding alone is as a classifier)

Everything is read from results/merged (summary_story.json + story_scores__*.parquet).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.fusion import PHYS_COLS  # noqa: E402

SAGE, TERRA, SLATE, SAND, GOLD, GREY = "#4A6B5D", "#C85A32", "#3D5A80", "#D9C5B2", "#C9A227", "#8A8A8A"
CUE_NAME = {"norm_tv": "Norm-TV\n(F0 path)", "norm_qv": "Norm-QV\n(F0 jitter)", "dfa_alpha": "DFA α\n(scaling)",
            "fisher_rao": "Fisher-Rao\n(manifold)", "teo_rough": "TEO rough.\n(excitation)"}
CUE_ONE = {k: v.replace("\n", " ") for k, v in CUE_NAME.items()}
DS_NAME = {"asv19_la": "ASVspoof 2019 LA", "asv5": "ASVspoof 5", "emofake": "EmoFake", "inthewild": "In-the-Wild"}
MODEL_SHORT = {"prosdd_asv19": "ASV19-trained", "prosdd_asv5": "ASV5-trained"}
PALETTE = [SLATE, TERRA, SAGE, GOLD, "#7A4E8C", "#2F8F9D", "#A0522D", "#556B2F"]

# Published numbers, Mahapatra et al. 2026 (ProSDD), Table 1 - used as CONTEXT only (we do not retrain these systems).
PUB = {
    "prosdd_asv19": {"asv19_la": {"RawNet2": 4.60, "AASIST": 0.83, "XLSR-SLS": 0.56, "ProSDD (published)": 0.42},
                     "asv5": {"RawNet2": 40.67, "AASIST": 35.53, "XLSR-SLS": 25.43, "ProSDD (published)": 16.14},
                     "emofake": {"RawNet2": 21.71, "AASIST": 13.64, "XLSR-SLS": 8.84, "ProSDD (published)": 3.70}},
    "prosdd_asv5": {"asv19_la": {"RawNet2": 24.75, "AASIST": 23.16, "XLSR-SLS": 27.00, "ProSDD (published)": 19.04},
                    "asv5": {"RawNet2": 43.61, "AASIST": 25.77, "XLSR-SLS": 39.62, "ProSDD (published)": 7.38},
                    "emofake": {"RawNet2": 49.49, "AASIST": 62.71, "XLSR-SLS": 58.57, "ProSDD (published)": 25.06}},
}


def save(fig, out, stem):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, stem + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(out, stem + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved", stem)


def err1(pt, lo, hi):
    """Asymmetric error bar that can never be negative (bootstrap CIs may not bracket the full-data point estimate)."""
    return [[max(0.0, pt - lo)], [max(0.0, hi - pt)]]


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.titleweight": "bold", "figure.dpi": 100})


def label(key, multi_model):
    model, ds = key.split("__", 1)
    return f"{DS_NAME.get(ds, ds)}" + (f"\n[{MODEL_SHORT.get(model, model)}]" if multi_model else "")


def pairs_sorted(S):
    order = {"asv19_la": 0, "asv5": 1, "emofake": 2, "inthewild": 3}
    return sorted(S.keys(), key=lambda k: (k.split("__")[0], order.get(k.split("__")[1], 9)))


# ----------------------------------------------------------------------------- figures
def fig00_pipeline(out):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6)

    def box(x, y, w, h, text, fc, ec=None, fs=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec or "#444", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#444"))

    box(0.1, 1.8, 1.7, 1.0, "Speech\n(any length)\n4 s chunks", "#F4EFE8")
    box(2.5, 2.9, 3.2, 1.2, "A. FROZEN ProSDD (not ours)\nXLS-R CNN → 24-layer Transformer\n→ pool ACTIVE frames → MLP head", "#DCE6F2")
    box(2.5, 1.2, 3.2, 1.2, "B. WHERE (ours)\nWinProSDD: 0.8 s windows, 0.2 s stride\nFrameHead: head on every frame", "#E4EEE8")
    box(2.5, -0.1, 3.2, 1.1, "C. WHY (ours)\nPraat F0 + energy + Teager energy →\n5 physical prosody cues", "#F7E3D8")
    box(6.6, 2.9, 2.5, 1.2, "Spoof score\n→ threshold + uncertain band\nFAKE / UNCERTAIN / REAL", "#DCE6F2")
    box(6.6, 1.2, 2.5, 1.2, "Flagged segments\n(start–end seconds)\nrelatively most suspicious", "#E4EEE8")
    box(6.6, -0.1, 2.5, 1.1, "Cues vs real / fake\nreference populations\nsupports / contradicts / inconclusive", "#F7E3D8")
    box(10.0, 1.0, 2.8, 2.2, "Evidence report\n• verdict + score\n• where (timeline)\n• why (cues, numbers)\n• reliability flag", "#FFF6D6", fs=9.5)
    for y in (3.5, 1.8, 0.45):
        arrow(5.75, y, 6.55, y)
        arrow(9.15, y, 9.95, 2.1)
    arrow(1.85, 2.4, 2.45, 3.4); arrow(1.85, 2.3, 2.45, 1.9); arrow(1.85, 2.1, 2.45, 0.7)
    ax.set_title("ProSDD-Loc: detector (frozen) + temporal localization + interpretable physical evidence", fontsize=12)
    save(fig, out, "fig00_pipeline")


def fig01_reproduction(S, out):
    models = [m for m in PUB if any(k.startswith(m + "__") for k in S)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(7.2 * len(models), 4.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        dss = [d for d in PUB[m] if f"{m}__{d}" in S]
        names = ["RawNet2", "AASIST", "XLSR-SLS", "ProSDD (published)", "ProSDD (ours, reproduced)", "+ Active gating", "+ Fusion (grouped CV)"]
        cols = [SAND, SAND, SAND, SLATE, SAGE, GOLD, TERRA]
        w = 0.8 / len(names)
        for j, nm in enumerate(names):
            vals = []
            for d in dss:
                det = S[f"{m}__{d}"]["detection"]
                if nm in PUB[m][d]:
                    vals.append(PUB[m][d][nm])
                elif nm.startswith("ProSDD (ours"):
                    vals.append(det["base"]["eer"])
                elif nm.startswith("+ Active"):
                    vals.append(det["active"]["eer"])
                else:
                    vals.append(det["fusion"]["eer"])
            ax.bar(np.arange(len(dss)) + (j - len(names) / 2 + 0.5) * w, vals, w * 0.95, color=cols[j],
                   edgecolor="#555", lw=0.5, label=nm if j in (0, 3, 4, 5, 6) else None, hatch="//" if j < 3 else None)
        ax.set_xticks(range(len(dss))); ax.set_xticklabels([DS_NAME[d] for d in dss]); ax.set_yscale("log")
        ax.set_ylabel("EER % (log scale, lower is better)"); ax.set_title(f"{MODEL_SHORT[m]} setting")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Our frozen-ProSDD numbers reproduce the published ones; hatched = other published systems (context only)", y=1.02)
    save(fig, out, "fig01_reproduction")


def fig02_scores(S, SC, out):
    keys = pairs_sorted(S)
    n = len(keys); nc = min(3, n); nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5 * nc, 3.4 * nr), squeeze=False)
    multi = len({k.split("__")[0] for k in keys}) > 1
    for ax, k in zip(axes.ravel(), keys):
        d = SC[k]; thr = S[k]["eer_thr"]
        lo, hi = np.percentile(d["active"], [0.5, 99.5]); bins = np.linspace(lo, hi, 70)
        ax.hist(d.loc[d.label == 0, "active"], bins, color=SAGE, alpha=0.6, density=True, label="real")
        ax.hist(d.loc[d.label == 1, "active"], bins, color=TERRA, alpha=0.6, density=True, label="fake")
        c20 = np.quantile(np.abs(d["active"] - thr), 0.2)
        ax.axvspan(thr - c20, thr + c20, color=GOLD, alpha=0.25, label="least-confident 20%")
        ax.axvline(thr, color="k", ls="--", lw=1)
        ax.set_title(label(k, multi).replace("\n", " ") + f"\nEER {S[k]['detection']['active']['eer']:.2f}%", fontsize=9.5)
        ax.set_xlabel("active-gated spoof logit")
    axes[0, 0].legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Detector score distributions: the overlap region is where errors live", y=1.01)
    fig.tight_layout(); save(fig, out, "fig02_score_distributions")


def fig03_cue_effects(S, out):
    keys = [k for k in pairs_sorted(S)]
    seen, ks = set(), []
    for k in keys:  # cue effects depend on data not on the model: one entry per dataset
        ds = k.split("__")[1]
        if ds not in seen:
            seen.add(ds); ks.append(k)
    fig, ax = plt.subplots(figsize=(8.5, 1.1 * len(PHYS_COLS) * len(ks) / 2 + 2))
    ypos, yt, yl = 0, [], []
    for ci_, c in enumerate(PHYS_COLS):
        for j, k in enumerate(ks):
            e = S[k]["cues"][c]
            ax.errorbar(e["d"], ypos, xerr=err1(e["d"], e["d_ci"][0], e["d_ci"][1]), fmt="o", color=PALETTE[j % 8],
                        capsize=3, label=DS_NAME[k.split("__")[1]] if ci_ == 0 else None)
            ypos += 1
        yt.append(ypos - len(ks) / 2 - 0.5); yl.append(CUE_ONE[c]); ypos += 0.8
    ax.axvline(0, color="k", lw=1); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.invert_yaxis()
    ax.set_xlabel("Cohen's d  (fake − real);  95% cluster-bootstrap CI"); ax.legend(fontsize=8)
    ax.set_title("How strongly does each physical cue separate fake from real?  (|d|<0.5 = small–medium; sign can flip by dataset)")
    save(fig, out, "fig03_cue_effects")


def fig04_cue_dist(S, SC, out):
    seen, ks = set(), []
    for k in pairs_sorted(S):
        ds = k.split("__")[1]
        if ds not in seen:
            seen.add(ds); ks.append(k)
    fig, axes = plt.subplots(len(ks), len(PHYS_COLS), figsize=(2.6 * len(PHYS_COLS), 2.4 * len(ks)), squeeze=False)
    rng = np.random.default_rng(0)
    for i, k in enumerate(ks):
        d = SC[k]
        for j, c in enumerate(PHYS_COLS):
            ax = axes[i, j]
            data = []
            for lab in (0, 1):
                v = d.loc[d.label == lab, c].values
                v = v[np.isfinite(v)]
                lo, hi = np.percentile(d[c], [1, 99])
                data.append(np.clip(rng.choice(v, min(len(v), 4000), replace=False), lo, hi))
            parts = ax.violinplot(data, showmedians=True, showextrema=False)
            for pc, col in zip(parts["bodies"], (SAGE, TERRA)):
                pc.set_facecolor(col); pc.set_alpha(0.65)
            ax.set_xticks([1, 2]); ax.set_xticklabels(["real", "fake"])
            if i == 0:
                ax.set_title(CUE_NAME[c], fontsize=9)
            if j == 0:
                ax.set_ylabel(DS_NAME[k.split("__")[1]], fontsize=9)
    fig.suptitle("Real vs fake distributions of the five physical cues (heavy overlap = weak evidence per clip)", y=1.0)
    fig.tight_layout(); save(fig, out, "fig04_cue_distributions")


def fig05_orthogonality(S, out):
    keys = pairs_sorted(S)
    seen, ks = set(), []
    for k in keys:
        ds = k.split("__")[1]
        if ds not in seen:
            seen.add(ds); ks.append(k)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, cls, ttl in zip(axes[:2], ("fake", "real"), ("Fake clips", "Real clips")):
        M = np.array([[S[k]["cues"][c][f"rho_logit_{cls}"] for c in PHYS_COLS] for k in ks])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        ax.set_xticks(range(5)); ax.set_xticklabels([CUE_NAME[c] for c in PHYS_COLS], fontsize=7.5)
        ax.set_yticks(range(len(ks))); ax.set_yticklabels([DS_NAME[k.split("__")[1]] for k in ks], fontsize=8.5)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{ttl}: Spearman ρ (cue vs detector logit)"); ax.grid(False)
    cm = np.mean([np.array(S[k]["cue_corr"]) for k in ks], axis=0)
    im2 = axes[2].imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[2].set_xticks(range(5)); axes[2].set_xticklabels([CUE_NAME[c] for c in PHYS_COLS], fontsize=7.5)
    axes[2].set_yticks(range(5)); axes[2].set_yticklabels([CUE_ONE[c] for c in PHYS_COLS], fontsize=8)
    for i in range(5):
        for j in range(5):
            axes[2].text(j, i, f"{cm[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    axes[2].set_title("Cue × cue Spearman (mean over datasets)"); axes[2].grid(False)
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    fig.suptitle("Orthogonality: |ρ| with the detector stays small, so the cues carry different information", y=1.04)
    save(fig, out, "fig05_orthogonality")


def fig06_ladder(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    n = len(keys); nc = min(3, n); nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.3 * nr), squeeze=False)
    meth = [("base", "Base ProSDD", GREY), ("active", "Active-gated", SLATE), ("phys_only", "Cues only (grouped CV)", SAND),
            ("fusion", "Fusion (grouped CV)", TERRA), ("lodo", "Fusion (zero-shot LODO)", SAGE),
            ("fusion_gen5", "Generic-5 control", GOLD), ("fusion_mfcc26", "MFCC-26 control", "#B58F6A")]
    for ax, k in zip(axes.ravel(), keys):
        det = S[k]["detection"]; ms = [m for m in meth if m[0] in det]
        for i, (key, nm, col) in enumerate(ms):
            e = det[key]
            ax.barh(i, e["eer"], color=col, edgecolor="#444", lw=0.5,
                    xerr=err1(e["eer"], e["eer_ci"][0], e["eer_ci"][1]), capsize=3)
            ax.text(e["eer"], i, f"  {e['eer']:.2f}", va="center", fontsize=8)
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([m[1] for m in ms], fontsize=8); ax.invert_yaxis()
        ax.set_xlabel("EER %"); ax.set_title(label(k, multi).replace("\n", " "), fontsize=9.5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Detection EER with 95% cluster-bootstrap CI (lower is better)", y=1.01)
    fig.tight_layout(); save(fig, out, "fig06_detection_ladder")


def fig07_delta(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    rows = [("nonpad_vs_base", "Non-pad pooling vs base"), ("active_vs_base", "Active gating vs base"),
            ("fusion_vs_active", "Fusion (grouped CV) vs active"), ("lodo_vs_active", "Fusion (zero-shot LODO) vs active"),
            ("fusion_gen5_vs_active", "Generic-5 fusion vs active"), ("fusion_mfcc26_vs_active", "MFCC-26 fusion vs active")]
    fig, ax = plt.subplots(figsize=(9.5, 0.33 * len(keys) * len(rows) + 2))
    y = 0; yt, yl = [], []
    for rkey, rname in rows:
        for k in keys:
            d = S[k]["deltas"].get(rkey)
            if not d:
                continue
            e = d["eer"]; sig = e["ci_hi"] < 0 or e["ci_lo"] > 0
            col = SAGE if (sig and e["delta"] < 0) else (TERRA if sig else GREY)
            ax.errorbar(e["delta"], y, xerr=err1(e["delta"], e["ci_lo"], e["ci_hi"]), fmt="o", color=col, capsize=2.5)
            yt.append(y); yl.append(label(k, multi).replace("\n", " ")); y += 1
        y += 1.2
        ax.text(ax.get_xlim()[0] if False else 0, y - 1.0, "", fontsize=1)
    ax.axvline(0, color="k", lw=1); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.invert_yaxis()
    # block titles
    ycur = 0
    for rkey, rname in rows:
        n_in = sum(1 for k in keys if S[k]["deltas"].get(rkey))
        if n_in:
            ax.text(1.005, ycur + n_in / 2 - 0.5, rname, transform=ax.get_yaxis_transform(), fontsize=8, va="center", color=SLATE)
            ycur += n_in + 1.2
    ax.set_xlabel("Δ EER (percentage points). Left of 0 = better.  green: significant gain, red: significant loss, grey: n.s.")
    ax.set_title("Paired change in EER with 95% cluster-bootstrap CI")
    save(fig, out, "fig07_delta_forest")


def fig08_rescue(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    series = [("cues_grouped_oof", "Cues (in-domain, grouped CV)", TERRA),
              ("cues_lodo_zero_shot", "Cues (zero-shot, LODO)", SAGE), ("generic5_grouped_oof", "Generic-5 control", GOLD),
              ("mfcc26_grouped_oof", "MFCC-26 control", "#B58F6A")]
    fig, ax = plt.subplots(figsize=(1.9 * len(keys) + 3, 4.6))
    w = 0.85 / len(series)
    for j, (sk, nm, col) in enumerate(series):
        xs, vs, lo, hi = [], [], [], []
        for i, k in enumerate(keys):
            r = S[k]["rescue"].get(sk)
            if r and r["auroc"] is not None:
                xs.append(i + (j - len(series) / 2 + 0.5) * w); vs.append(r["auroc"])
                lo.append(max(0.0, r["auroc"] - (r["ci_lo"] if r["ci_lo"] is not None else r["auroc"])))
                hi.append(max(0.0, (r["ci_hi"] if r["ci_hi"] is not None else r["auroc"]) - r["auroc"]))
        if xs:
            ax.bar(xs, vs, w * 0.95, color=col, edgecolor="#444", lw=0.5, yerr=[lo, hi], capsize=2, label=nm)
    ax.axhline(0.5, color="k", ls="--", lw=1); ax.set_ylim(0, 1)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([label(k, multi) for k in keys], fontsize=8)
    ax.set_ylabel("AUROC separating missed fakes from false alarms\n(only among the detector's errors)")
    ax.set_title("Rescue: do the cues carry evidence exactly where the detector is wrong?  (0.5 = chance)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, "fig08_rescue")


def fig09_confidence(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for j, k in enumerate(keys):
        b = S[k]["confidence_bins"]; x = np.arange(len(b)); col = PALETTE[j % 8]; nm = label(k, multi).replace("\n", " ")
        axes[0].plot(x, [r["detector_error_pct"] for r in b], "-o", color=col, label=nm)
        yv = [r.get("auroc_cues", {}).get("auroc", np.nan) for r in b]
        lo = [r.get("auroc_cues", {}).get("ci_lo", np.nan) for r in b]; hi = [r.get("auroc_cues", {}).get("ci_hi", np.nan) for r in b]
        axes[1].plot(x, yv, "-o", color=col); axes[1].fill_between(x, lo, hi, color=col, alpha=0.12)
        if "auroc_fusion" in b[0] or any("auroc_fusion" in r for r in b):
            gain = [r.get("auroc_fusion", {}).get("auroc", np.nan) - r.get("auroc_detector", {}).get("auroc", np.nan) for r in b]
            axes[2].plot(x, gain, "-o", color=col)
    for ax in axes:
        ax.set_xticks(range(len(S[keys[0]]["confidence_bins"])))
        ax.set_xticklabels(["least\nconfident"] + [""] * (len(S[keys[0]]["confidence_bins"]) - 2) + ["most\nconfident"])
        ax.set_xlabel("detector confidence |score − EER threshold| (quantile bins)")
    axes[0].set_ylabel("detector error rate %"); axes[0].set_title("A. The detector fails where it is unsure")
    axes[1].set_ylabel("AUROC of cues alone (grouped CV)"); axes[1].axhline(0.5, color="k", ls="--", lw=1)
    axes[1].set_title("B. Do the cues still discriminate in each stratum?")
    axes[2].set_ylabel("AUROC(fusion) − AUROC(detector)"); axes[2].axhline(0, color="k", ls="--", lw=1)
    axes[2].set_title("C. Where does fusion add value?")
    axes[0].legend(fontsize=7)
    fig.suptitle("Central question: complementary evidence 'particularly when the detector's predictions are unreliable'", y=1.03, fontsize=12)
    fig.tight_layout(); save(fig, out, "fig09_confidence_strata")


def fig10_error_slice(S, SC, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    n = len(keys); nc = min(3, n); nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4 * nr), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, k in zip(axes.ravel(), keys):
        d = SC[k]; sub = d.sample(min(len(d), 6000), random_state=0)
        ok = sub[~sub.is_error]
        ax.scatter(ok.active, ok.phys_only, s=3, color="#BBBBBB", alpha=0.25, rasterized=True)
        fn = d[d.is_error & (d.label == 1)]; fp = d[d.is_error & (d.label == 0)]
        ax.scatter(fn.active.values[:2000], fn.phys_only.values[:2000], s=8, color=TERRA, alpha=0.6, label=f"missed fake (n={len(fn)})", rasterized=True)
        ax.scatter(fp.active.values[:2000], fp.phys_only.values[:2000], s=8, color=SAGE, alpha=0.7, label=f"false alarm (n={len(fp)})", rasterized=True)
        ax.axvline(S[k]["eer_thr"], color="k", ls="--", lw=0.8)
        ax.set_xlabel("detector logit"); ax.set_ylabel("cue score (grouped OOF)")
        r = S[k]["rescue"]["cues_grouped_oof"]["auroc"]
        ax.set_title(f"{label(k, multi).replace(chr(10), ' ')}\nrescue AUROC {r:.2f}", fontsize=9.5); ax.legend(fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Error slice: the detector's mistakes (colour) in detector-logit × cue-score space", y=1.01)
    fig.tight_layout(); save(fig, out, "fig10_error_slice")


def fig11_ablation(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(keys) + 2.5))
    for ax, which, ttl in zip(axes, ("drop_one", "add_one"), ("Drop one cue from the full fusion: ΔEER (pp)\n(positive = the cue was helping)",
                                                                 "Add ONE cue to the detector alone: ΔEER (pp)\n(negative = the cue helps)")):
        M = np.array([[S[k]["ablation"][which][c]["delta"] for c in PHYS_COLS] for k in keys])
        sig = np.array([[(S[k]["ablation"][which][c]["ci_lo"] > 0 or S[k]["ablation"][which][c]["ci_hi"] < 0) for c in PHYS_COLS] for k in keys])
        v = max(0.3, np.nanmax(np.abs(M)))
        ax.imshow(M, cmap="RdBu_r" if which == "drop_one" else "RdBu", vmin=-v, vmax=v, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}{'*' if sig[i, j] else ''}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(5)); ax.set_xticklabels([CUE_NAME[c] for c in PHYS_COLS], fontsize=8)
        ax.set_yticks(range(len(keys))); ax.set_yticklabels([label(k, multi).replace("\n", " ") for k in keys], fontsize=8)
        ax.set_title(ttl, fontsize=10); ax.grid(False)
    fig.suptitle("Cue ablation  (* = 95% CI excludes 0)", y=1.02)
    fig.tight_layout(); save(fig, out, "fig11_ablation")


def fig12_attack_emotion(S, out):
    cand = [k for k in pairs_sorted(S) if S[k].get("per_attack")]
    em = [k for k in pairs_sorted(S) if S[k].get("per_emotion")]
    if not cand and not em:
        print("  (no per-attack / per-emotion metadata yet - skipping fig12)"); return
    fig, axes = plt.subplots(1, len(cand) + len(em), figsize=(6.2 * (len(cand) + len(em)), 5), squeeze=False)
    ai = 0
    for k in cand:
        ax = axes[0, ai]; ai += 1
        pa = S[k]["per_attack"]; names = sorted(pa, key=lambda a: -pa[a]["eer_base"]); y = np.arange(len(names)); h = 0.27
        for off, key, col, nm in ((-h, "eer_base", GREY, "base"), (0, "eer_active", SLATE, "active"), (h, "eer_fusion", TERRA, "fusion")):
            ax.barh(y + off, [pa[a][key] for a in names], h, color=col, label=nm)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("EER %")
        ax.set_title("Per-attack EER\n" + label(k, True).replace("\n", " "), fontsize=9.5); ax.legend(fontsize=8)
    for k in em:
        ax = axes[0, ai]; ai += 1
        pe = S[k]["per_emotion"]; names = sorted(pe); x = np.arange(len(names)); w = 0.27
        for off, key, col, nm in ((-w, "fpr_base", GREY, "base"), (0, "fpr_active", SLATE, "active"), (w, "fpr_fusion", TERRA, "fusion")):
            ax.bar(x + off, [pe[e][key] for e in names], w, color=col, label=nm)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20); ax.set_ylabel("false-positive rate on REAL speech %")
        ax.set_title("Per-emotion false positives\n" + label(k, True).replace("\n", " "), fontsize=9.5); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, out, "fig12_attack_emotion")


def fig13_shortcut(S, out):
    keys = pairs_sorted(S); multi = len({k.split("__")[0] for k in keys}) > 1
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(keys)); w = 0.27
    for off, c, col, nm in ((-w, "mean_logit_pad_fake", TERRA, "zero-pad"), (0, "mean_logit_pause_fake", GOLD, "internal pause"),
                            (w, "mean_logit_active_fake", SAGE, "active speech")):
        axes[0].bar(x + off, [S[k]["shortcut"].get(c, np.nan) for k in keys], w, color=col, label=nm)
    axes[0].set_xticks(x); axes[0].set_xticklabels([label(k, multi) for k in keys], fontsize=7.5)
    axes[0].set_ylabel("mean frame spoof logit (fake clips)"); axes[0].axhline(0, color="k", lw=0.8); axes[0].legend(fontsize=8)
    axes[0].set_title("Frame logits by frame type (frame logits are not calibrated: read the DIFFERENCE)")
    axes[1].bar(x, [S[k]["shortcut"]["pad_frac_only_auroc"] for k in keys], color=SLATE)
    axes[1].axhline(0.5, color="k", ls="--", lw=1); axes[1].set_ylim(0.3, 1)
    axes[1].set_xticks(x); axes[1].set_xticklabels([label(k, multi) for k in keys], fontsize=7.5)
    axes[1].set_ylabel("AUROC of padding fraction ALONE"); axes[1].set_title("How much can zero-padding alone tell real from fake?")
    fig.tight_layout(); save(fig, out, "fig13_shortcut")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged_dir", default="results/merged")
    ap.add_argument("--out_dir", default="paper_assets/story")
    args = ap.parse_args()
    style()
    fp = os.path.join(args.merged_dir, "summary_story.json")
    if not os.path.exists(fp):
        raise SystemExit(f"{fp} not found - run experiments/exp12_story_analysis.py first")
    S = json.load(open(fp, encoding="utf-8"))
    SC = {k: pd.read_parquet(os.path.join(args.merged_dir, f"story_scores__{k}.parquet")) for k in S}
    print(f"[story] {len(S)} pairs -> {args.out_dir}")
    for fn, a in ((fig00_pipeline, (args.out_dir,)), (fig01_reproduction, (S, args.out_dir)), (fig02_scores, (S, SC, args.out_dir)),
                  (fig03_cue_effects, (S, args.out_dir)), (fig04_cue_dist, (S, SC, args.out_dir)),
                  (fig05_orthogonality, (S, args.out_dir)), (fig06_ladder, (S, args.out_dir)), (fig07_delta, (S, args.out_dir)),
                  (fig08_rescue, (S, args.out_dir)), (fig09_confidence, (S, args.out_dir)), (fig10_error_slice, (S, SC, args.out_dir)),
                  (fig11_ablation, (S, args.out_dir)), (fig12_attack_emotion, (S, args.out_dir)), (fig13_shortcut, (S, args.out_dir))):
        try:
            fn(*a)
        except Exception as e:  # keep going; one broken panel must not block the rest
            print(f"  !! {fn.__name__} failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
