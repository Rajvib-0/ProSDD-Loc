"""
Exp 12: ONE analysis that produces every number needed for the paper / supervisor talk (CPU only).

For each (model x dataset) pair found in results/merged/prosdd_*__*.parquet it computes, with GROUP-AWARE
cross-validation (speaker groups; sentence groups for EmoFake; random folds only if no metadata) and CLUSTER
bootstrap CIs:

  1. detection      : Base | Non-pad | Active | Physics-only | Fusion(grouped CV) | Fusion(LODO, zero-target)
                      + generic-feature CONTROLS (gen5, mfcc26) when results/generic/*.parquet exist
  2. deltas         : paired delta-EER / delta-AUROC with 95% CI and p  (gating; fusion; LODO; controls)
  3. cues           : Cohen's d with CI, quartiles per class, within-class correlations with the detector logit
  4. rescue         : among the detector's OWN errors, how well do cues separate missed fakes from false alarms?
                      (in-domain grouped-OOF and zero-shot LODO; generic controls)
  5. confidence     : the same, stratified by detector confidence  ->  "cues matter most when the detector is unsure"
  6. ablation       : drop-one-cue / add-one-cue
  7. per attack / per emotion breakdowns (when metadata exist)

Outputs:  results/merged/summary_story.json   and   results/merged/story_scores__<model>__<dataset>.parquet
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.fusion import (CUES4, PHYS_COLS, auroc, cluster_boot, cohens_d, derive_groups, ci, eer_pct,  # noqa: E402
                         eer_threshold, load_pair, lodo_scores, make_folds, oof_scores)

GEN5 = ["gen_centroid", "gen_flatness", "gen_flux", "gen_hf_ratio", "gen_zcr"]
MFCC26 = [f"mfcc_m{i}" for i in range(13)] + [f"mfcc_s{i}" for i in range(13)]


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# ----------------------------------------------------------------------------- bootstrap helpers
def subsample_idx(groups, n, max_n, seed=0):
    """Subsample whole groups until ~max_n clips (CIs from a subsample are conservative)."""
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(uniq))
    sizes = np.bincount(inv)
    keep, tot = [], 0
    for g in order:
        keep.append(g)
        tot += sizes[g]
        if tot >= max_n:
            break
    return np.where(np.isin(inv, keep))[0]


def boot_block(y, scores, groups, n_boot, max_n, seed=0):
    """Return point metrics (full data) and bootstrap draws (subsample) for EER and AUROC; same resamples for all."""
    sub = subsample_idx(groups, len(y), max_n, seed)
    ys, gs = y[sub], groups[sub]
    ss = {k: np.asarray(v)[sub] for k, v in scores.items()}
    d_eer = cluster_boot(ys, ss, gs, eer_pct, n_boot, seed)
    d_auc = cluster_boot(ys, ss, gs, auroc, n_boot, seed)
    pts = {k: {"eer": eer_pct(y, v), "auroc": auroc(y, v)} for k, v in scores.items()}
    return pts, d_eer, d_auc


def delta_stats(pts, d_eer, d_auc, new, ref):
    out = {}
    for m, d in (("eer", d_eer), ("auroc", d_auc)):
        dd = d[new] - d[ref]
        dd = dd[np.isfinite(dd)]
        pt = pts[new][m] - pts[ref][m]
        lo, hi = (float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))) if len(dd) else (np.nan, np.nan)
        p = float(min(1.0, 2 * min((dd >= 0).mean(), (dd <= 0).mean()))) if len(dd) else np.nan
        out[m] = {"delta": pt, "ci_lo": lo, "ci_hi": hi, "p": p}
    return out


def slice_auroc(y, s, n_boot=300, seed=0):
    y = np.asarray(y)
    s = np.asarray(s)
    pt = auroc(y, s)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return {"auroc": pt, "ci_lo": np.nan, "ci_hi": np.nan, "n": int(len(y))}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(auroc(y[i], s[i]))
    lo, hi = (np.percentile(d, [2.5, 97.5]) if d else (np.nan, np.nan))
    return {"auroc": pt, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(y))}


# ----------------------------------------------------------------------------- per-pair analysis
def analyze_pair(name, df, others, generic, args):
    model, dataset = name
    y = df["label"].values.astype(int)
    groups = df["group"].values.astype(str)
    kind = df.attrs.get("group_kind", "none")
    folds = make_folds(y, groups, kind)
    act = df["spoof_active"].values
    P = df[PHYS_COLS].values
    res = {"model": model, "dataset": dataset, "n": int(len(df)), "n_real": int((y == 0).sum()),
           "n_fake": int((y == 1).sum()), "group_kind": kind, "n_groups": int(len(np.unique(groups)))}

    S = {"base": df["spoof_base"].values, "nonpad": df["spoof_nonpad"].values, "active": act}
    S["phys_only"] = oof_scores(P, y, folds)
    S["fusion"] = oof_scores(np.column_stack([act, P]), y, folds)
    S["fusion_nofr"] = oof_scores(np.column_stack([act, df[CUES4].values]), y, folds)
    S["cues4_only"] = oof_scores(df[CUES4].values, y, folds)
    if others:
        S["lodo"] = lodo_scores(others, df.assign(_one=0), ["spoof_active"] + CUES4)
        S["lodo_cues"] = lodo_scores(others, df, CUES4)
    have_gen = generic is not None
    if have_gen:
        d = df.merge(generic, on="global_idx", how="left")
        ok = d[GEN5 + MFCC26].notna().all(axis=1).values
        if ok.mean() > 0.9:
            G5, G26 = d[GEN5].fillna(0).values, d[MFCC26].fillna(0).values
            S["gen5_only"] = oof_scores(G5, y, folds)
            S["mfcc26_only"] = oof_scores(G26, y, folds)
            S["fusion_gen5"] = oof_scores(np.column_stack([act, G5]), y, folds)
            S["fusion_mfcc26"] = oof_scores(np.column_stack([act, G26]), y, folds)
        else:
            have_gen = False
    res["has_generic_control"] = bool(have_gen)

    # ---- 1/2. detection + paired deltas
    pts, d_eer, d_auc = boot_block(y, S, groups, args.n_boot, args.max_boot_n)
    res["detection"] = {}
    for k in S:
        e_lo, e_hi = ci(d_eer[k])
        a_lo, a_hi = ci(d_auc[k])
        res["detection"][k] = {"eer": pts[k]["eer"], "eer_ci": [e_lo, e_hi], "auroc": pts[k]["auroc"], "auroc_ci": [a_lo, a_hi]}
    pairs = [("nonpad", "base"), ("active", "base"), ("fusion", "active"), ("fusion_nofr", "active"),
             ("phys_only", "active")]
    if "lodo" in S:
        pairs += [("lodo", "active")]
    if have_gen:
        pairs += [("fusion_gen5", "active"), ("fusion_mfcc26", "active"), ("fusion", "fusion_gen5"), ("fusion", "fusion_mfcc26")]
    res["deltas"] = {f"{a}_vs_{b}": delta_stats(pts, d_eer, d_auc, a, b) for a, b in pairs}
    res["shortcut"] = {"pad_frac_only_auroc": auroc(y, df["pad_frac"].values) if "pad_frac" in df else np.nan,
                       "real_pad_pct": float(df.loc[y == 0, "pad_frac"].mean() * 100) if "pad_frac" in df else np.nan,
                       "fake_pad_pct": float(df.loc[y == 1, "pad_frac"].mean() * 100) if "pad_frac" in df else np.nan}
    for c in ("mean_logit_pad", "mean_logit_pause", "mean_logit_active"):
        if c in df:
            res["shortcut"][c + "_fake"] = float(df.loc[y == 1, c].mean())

    # ---- 3. cues
    cues = {}
    sub = subsample_idx(groups, len(y), args.max_boot_n)
    cdraw = cluster_boot(y[sub], {c: df[c].values[sub] for c in PHYS_COLS}, groups[sub],
                         lambda yy, ss: cohens_d(ss[yy == 0], ss[yy == 1]), min(args.n_boot, 200))
    for c in PHYS_COLS:
        v = df[c].values
        r, f = v[y == 0], v[y == 1]
        lo, hi = ci(cdraw[c])
        rho_r = spearmanr(v[y == 0], act[y == 0])[0]
        rho_f = spearmanr(v[y == 1], act[y == 1])[0]
        cues[c] = {"d": cohens_d(r, f), "d_ci": [lo, hi], "real_q": np.percentile(r, [25, 50, 75]).tolist(),
                   "fake_q": np.percentile(f, [25, 50, 75]).tolist(), "rho_logit_real": float(rho_r), "rho_logit_fake": float(rho_f),
                   "auroc_alone": auroc(y, v)}
    res["cues"] = cues
    ssub = np.random.default_rng(0).choice(len(df), min(len(df), 20000), replace=False)
    cm = spearmanr(df[PHYS_COLS].values[ssub])[0]
    res["cue_corr"] = np.asarray(cm).tolist()
    if have_gen:
        gen_ab = {c: float(spearmanr(d[c].values[ssub], act[ssub])[0]) for c in GEN5}
        res["gen_corr_logit"] = gen_ab

    # ---- 4. rescue on the detector's own errors
    thr = eer_threshold(y, act)
    err = (act > thr) != (y == 1)
    res["eer_thr"] = thr
    res["error_rate_pct"] = float(err.mean() * 100)
    ysl = y[err]
    rescue = {"n_errors": int(err.sum()), "frac_missed_fakes": float((ysl == 1).mean()) if err.sum() else np.nan,
              "detector_inside_errors": slice_auroc(ysl, act[err]),
              "cues_grouped_oof": slice_auroc(ysl, S["phys_only"][err]),
              "cues4_grouped_oof": slice_auroc(ysl, S["cues4_only"][err])}
    if "lodo_cues" in S:
        rescue["cues_lodo_zero_shot"] = slice_auroc(ysl, S["lodo_cues"][err])
    if "gen5_only" in S:
        rescue["generic5_grouped_oof"] = slice_auroc(ysl, S["gen5_only"][err])
        rescue["mfcc26_grouped_oof"] = slice_auroc(ysl, S["mfcc26_only"][err])
    res["rescue"] = rescue

    # ---- 5. detector-confidence strata
    conf = np.abs(act - thr)
    edges = np.quantile(conf, np.linspace(0, 1, args.n_bins + 1))
    bins = []
    for b in range(args.n_bins):
        m = (conf >= edges[b]) & ((conf <= edges[b + 1]) if b == args.n_bins - 1 else (conf < edges[b + 1]))
        yb = y[m]
        row = {"bin": b, "conf_lo": float(edges[b]), "conf_hi": float(edges[b + 1]), "n": int(m.sum()),
               "n_real": int((yb == 0).sum()), "n_fake": int((yb == 1).sum()),
               "detector_error_pct": float(err[m].mean() * 100) if m.sum() else np.nan}
        if (yb == 0).sum() >= 30 and (yb == 1).sum() >= 30:
            for k, nm in (("active", "detector"), ("phys_only", "cues"), ("fusion", "fusion"), ("gen5_only", "generic5"),
                          ("lodo_cues", "cues_lodo")):
                if k in S:
                    row[f"auroc_{nm}"] = slice_auroc(yb, S[k][m], n_boot=150)
        bins.append(row)
    res["confidence_bins"] = bins

    # ---- 6. ablation (fewer bootstrap draws)
    A = {"full": S["fusion"], "active": act}
    for c in PHYS_COLS:
        others_c = [x for x in PHYS_COLS if x != c]
        A[f"drop_{c}"] = oof_scores(np.column_stack([act, df[others_c].values]), y, folds)
        A[f"add_{c}"] = oof_scores(np.column_stack([act, df[[c]].values]), y, folds)
    pa, da_e, da_a = boot_block(y, A, groups, max(60, args.n_boot // 3), args.max_boot_n)
    res["ablation"] = {"drop_one": {c: delta_stats(pa, da_e, da_a, f"drop_{c}", "full")["eer"] for c in PHYS_COLS},
                       "add_one": {c: delta_stats(pa, da_e, da_a, f"add_{c}", "active")["eer"] for c in PHYS_COLS}}

    # ---- 7. per attack / per emotion
    if "attack" in df and df["attack"].astype(str).str.lower().nunique() > 2:
        per = {}
        reals = (y == 0)
        for atk, g in df[y == 1].groupby("attack"):
            if str(atk).lower() in {"unknown", "", "none", "nan"} or len(g) < 100:
                continue
            m = reals | (df["attack"].values == atk) & (y == 1)
            per[str(atk)] = {"n_fake": int(len(g)),
                             "eer_active": eer_pct(y[m], act[m]), "eer_fusion": eer_pct(y[m], S["fusion"][m]),
                             "eer_base": eer_pct(y[m], S["base"][m])}
        res["per_attack"] = per
    if "emotion" in df and df["emotion"].astype(str).str.lower().nunique() > 2:
        per = {}
        thr_f = eer_threshold(y, S["fusion"])
        thr_b = eer_threshold(y, S["base"])
        for emo, g in df[y == 0].groupby("emotion"):
            if str(emo).lower() in {"unknown", "", "none", "nan"} or len(g) < 50:
                continue
            ix = g.index.values
            per[str(emo)] = {"n_real": int(len(g)), "fpr_base": float((S["base"][ix] > thr_b).mean() * 100),
                             "fpr_active": float((act[ix] > thr).mean() * 100),
                             "fpr_fusion": float((S["fusion"][ix] > thr_f).mean() * 100)}
        res["per_emotion"] = per

    # ---- save per-clip scores for the figure script
    out = pd.DataFrame({"global_idx": df["global_idx"].values if "global_idx" in df else np.arange(len(df)),
                        "label": y, "group": groups, "is_error": err})
    for k, v in S.items():
        out[k] = v
    for c in PHYS_COLS:
        out[c] = df[c].values
    for c in ("pad_frac", "attack", "emotion", "speaker"):
        if c in df:
            out[c] = df[c].values
    return res, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged_dir", default="results/merged")
    ap.add_argument("--generic_dir", default="results/generic")
    ap.add_argument("--out_json", default="results/merged/summary_story.json")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--max_boot_n", type=int, default=30000, help="subsample size used only for bootstrap draws")
    ap.add_argument("--n_bins", type=int, default=5)
    ap.add_argument("--only", default=None, help="substring filter, e.g. emofake")
    args = ap.parse_args()

    fps = sorted(glob.glob(os.path.join(args.merged_dir, "prosdd_*__*.parquet")))
    if args.only:
        fps = [f for f in fps if args.only in f]
    pairs = {}
    for fp in fps:
        base = os.path.basename(fp)[:-8]
        model, dataset = base.split("__", 1)
        pairs[(model, dataset)] = load_pair(fp)
    print(f"[exp12] found {len(pairs)} (model, dataset) pairs: {[f'{m}/{d}' for m, d in pairs]}")

    # generic features, if extracted
    gen = {}
    for fp in glob.glob(os.path.join(args.generic_dir, "generic__*.parquet")):
        ds = os.path.basename(fp).split("__")[1]
        gen.setdefault(ds, []).append(pd.read_parquet(fp))
    gen = {k: pd.concat(v, ignore_index=True).drop_duplicates("global_idx") for k, v in gen.items()}

    summary = {}
    for (model, dataset), df in pairs.items():
        t0 = time.time()
        others = [d for (m, ds), d in pairs.items() if m == model and ds != dataset]
        res, scores = analyze_pair((model, dataset), df, others, gen.get(dataset), args)
        summary[f"{model}__{dataset}"] = res
        scores.to_parquet(os.path.join(args.merged_dir, f"story_scores__{model}__{dataset}.parquet"), index=False)
        det = res["detection"]
        print(f"\n=== {model} / {dataset} | n={res['n']:,} | groups={res['group_kind']}({res['n_groups']}) | {time.time()-t0:.0f}s ===")
        for k in ("base", "active", "phys_only", "fusion", "lodo", "fusion_gen5", "fusion_mfcc26"):
            if k in det:
                d = det[k]
                print(f"  {k:<14s} EER {d['eer']:6.2f}% [{d['eer_ci'][0]:6.2f},{d['eer_ci'][1]:6.2f}]  AUROC {d['auroc']:.4f}")
        r = res["rescue"]
        print(f"  rescue (errors n={r['n_errors']}): cues OOF AUROC {r['cues_grouped_oof']['auroc']:.3f}"
              + (f" | LODO {r['cues_lodo_zero_shot']['auroc']:.3f}" if "cues_lodo_zero_shot" in r else "")
              + (f" | generic5 {r['generic5_grouped_oof']['auroc']:.3f}" if "generic5_grouped_oof" in r else ""))

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, indent=1, cls=NpEncoder)
    print(f"\n[exp12] wrote {args.out_json}")


if __name__ == "__main__":
    main()
