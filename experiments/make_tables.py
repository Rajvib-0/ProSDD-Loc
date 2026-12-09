"""
Tables + an auto-generated plain-English DIGEST of what is (and is not) supported, from summary_story.json.
Writes to paper_assets/tables/*.csv|.tex and results/merged/results_digest.md

The digest applies fixed, pre-declared rules (95% CI excludes 0 / 0.5), so the write-up cannot drift from the data.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

DS = {"asv19_la": "ASVspoof 2019 LA", "asv5": "ASVspoof 5", "emofake": "EmoFake", "inthewild": "In-the-Wild"}
MS = {"prosdd_asv19": "ASV19-trained", "prosdd_asv5": "ASV5-trained"}
PUB = {("prosdd_asv19", "asv19_la"): 0.42, ("prosdd_asv19", "asv5"): 16.14, ("prosdd_asv19", "emofake"): 3.70,
       ("prosdd_asv5", "asv19_la"): 19.04, ("prosdd_asv5", "asv5"): 7.38, ("prosdd_asv5", "emofake"): 25.06}


def nm(k):
    m, d = k.split("__", 1)
    return f"{DS.get(d, d)} [{MS.get(m, m)}]"


def fmt_e(e):
    return f"{e['eer']:.2f} [{e['eer_ci'][0]:.2f}, {e['eer_ci'][1]:.2f}]"


def sig(d):
    return "better" if d["ci_hi"] < 0 else ("worse" if d["ci_lo"] > 0 else "n.s.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged_dir", default="results/merged")
    ap.add_argument("--out_dir", default="paper_assets/tables")
    args = ap.parse_args()
    S = json.load(open(os.path.join(args.merged_dir, "summary_story.json"), encoding="utf-8"))
    os.makedirs(args.out_dir, exist_ok=True)
    keys = sorted(S)

    # ---- detection table
    cols = [("base", "Base ProSDD"), ("active", "Active-gated"), ("phys_only", "Cues only"), ("fusion", "Fusion (grouped CV)"),
            ("lodo", "Fusion (zero-shot LODO)"), ("fusion_gen5", "Generic-5 control"), ("fusion_mfcc26", "MFCC-26 control")]
    rows = []
    for k in keys:
        r = {"Pair": nm(k), "n": S[k]["n"], "CV groups": f"{S[k]['group_kind']}({S[k]['n_groups']})"}
        for c, t in cols:
            r[t] = fmt_e(S[k]["detection"][c]) if c in S[k]["detection"] else "-"
        pub = PUB.get(tuple(k.split("__", 1)))
        r["Published ProSDD EER"] = f"{pub:.2f}" if pub is not None else "-"
        rows.append(r)
    det = pd.DataFrame(rows); det.to_csv(os.path.join(args.out_dir, "table_detection.csv"), index=False)
    det.to_latex(os.path.join(args.out_dir, "table_detection.tex"), index=False, escape=True)

    # ---- deltas
    rows = []
    for k in keys:
        for name, d in S[k]["deltas"].items():
            e = d["eer"]; a = d["auroc"]
            rows.append({"Pair": nm(k), "Comparison": name, "dEER": round(e["delta"], 3), "CI lo": round(e["ci_lo"], 3),
                         "CI hi": round(e["ci_hi"], 3), "p": round(e["p"], 4), "verdict": sig(e), "dAUROC": round(a["delta"], 4)})
    dl = pd.DataFrame(rows); dl.to_csv(os.path.join(args.out_dir, "table_deltas.csv"), index=False)

    # ---- rescue + cues
    rows = []
    for k in keys:
        r = S[k]["rescue"]; row = {"Pair": nm(k), "detector error %": round(S[k]["error_rate_pct"], 2), "n errors": r["n_errors"],
                                    "missed-fake share": round(r["frac_missed_fakes"], 3) if r["frac_missed_fakes"] is not None else None}
        for kk, t in (("cues_grouped_oof", "cues in-domain"), ("cues_lodo_zero_shot", "cues zero-shot"),
                      ("generic5_grouped_oof", "generic-5"), ("mfcc26_grouped_oof", "MFCC-26")):
            if kk in r and r[kk]["auroc"] is not None:
                row[t] = f"{r[kk]['auroc']:.3f} [{r[kk]['ci_lo']:.3f}, {r[kk]['ci_hi']:.3f}]"
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "table_rescue.csv"), index=False)
    rows = []
    for k in keys:
        for c, e in S[k]["cues"].items():
            rows.append({"Pair": nm(k), "cue": c, "Cohen d": round(e["d"], 3), "CI lo": round(e["d_ci"][0], 3), "CI hi": round(e["d_ci"][1], 3),
                         "AUROC alone": round(e["auroc_alone"], 3), "rho(real)": round(e["rho_logit_real"], 3), "rho(fake)": round(e["rho_logit_fake"], 3)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "table_cues.csv"), index=False)

    # ---- digest (fixed rules)
    def count(comp):
        v = [sig(S[k]["deltas"][comp]["eer"]) for k in keys if comp in S[k]["deltas"]]
        return v.count("better"), v.count("worse"), v.count("n.s."), len(v)

    L = ["# Results digest (auto-generated; rules: 95% CI excludes 0)\n"]
    L.append(f"Pairs analysed: {len(keys)}  |  total clips: {sum(S[k]['n'] for k in keys):,}\n")
    kinds = {k: f"{S[k]['group_kind']}({S[k]['n_groups']})" for k in keys}
    L.append("CV grouping per pair: " + "; ".join(f"{nm(k)}: {v}" for k, v in kinds.items()) + "\n")
    if any(S[k]["group_kind"] == "none" for k in keys):
        L.append("**WARNING:** pairs with grouping 'none' use random folds (no speaker/sentence metadata): their fusion numbers are optimistic.\n")
    for comp, text in (("active_vs_base", "Active-speech gating vs base"), ("nonpad_vs_base", "Non-pad pooling vs base"),
                       ("fusion_vs_active", "Cue fusion (grouped CV) vs active"), ("lodo_vs_active", "Cue fusion (zero-shot LODO) vs active"),
                       ("fusion_vs_fusion_gen5", "Physical-cue fusion vs GENERIC-5 fusion"), ("fusion_vs_fusion_mfcc26", "Physical-cue fusion vs MFCC-26 fusion")):
        b, w, n, t = count(comp)
        if t:
            L.append(f"- **{text}:** significantly better on {b}/{t}, worse on {w}/{t}, not significant on {n}/{t}.")
    L.append("")
    ok_in = [(nm(k), S[k]["rescue"]["cues_grouped_oof"]["ci_lo"]) for k in keys]
    ok_in = [n for n, lo in ok_in if lo is not None and lo > 0.5]
    L.append(f"- **Rescue (in-domain, grouped CV):** cue score beats chance on the detector's errors for {len(ok_in)}/{len(keys)} pairs.")
    z = [(k, S[k]["rescue"].get("cues_lodo_zero_shot")) for k in keys]
    z = [(k, r) for k, r in z if r]
    L.append(f"- **Rescue (zero-shot LODO):** beats chance for {sum(1 for k, r in z if r['ci_lo'] is not None and r['ci_lo'] > 0.5)}/{len(z)}; "
             f"BELOW chance for {sum(1 for k, r in z if r['ci_hi'] is not None and r['ci_hi'] < 0.5)}/{len(z)} (direction flips).")
    rho = [abs(e[f"rho_logit_{c}"]) for k in keys for e in S[k]["cues"].values() for c in ("real", "fake") if e[f"rho_logit_{c}"] is not None]
    L.append(f"- **Orthogonality:** max |Spearman rho| between any cue and the detector logit (within class) = {max(rho):.2f}; median = {np.median(rho):.2f}.")
    L.append("")
    L.append("## Reproduction check vs published ProSDD EER")
    for k in keys:
        pub = PUB.get(tuple(k.split("__", 1)))
        if pub is not None:
            L.append(f"- {nm(k)}: ours {S[k]['detection']['base']['eer']:.2f}% vs published {pub:.2f}%  (n={S[k]['n']:,})")
    L.append("\n## Confidence strata (lowest-confidence bin)")
    for k in keys:
        b = S[k]["confidence_bins"][0]
        cu = b.get("auroc_cues")
        L.append(f"- {nm(k)}: detector error {b['detector_error_pct']:.1f}% in the least-confident bin; cue AUROC there = "
                 + (f"{cu['auroc']:.3f} [{cu['ci_lo']:.3f}, {cu['ci_hi']:.3f}]" if cu and cu['auroc'] is not None else "n/a (too few of one class)"))
    open(os.path.join(args.merged_dir, "results_digest.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[tables] wrote CSV/LaTeX to {args.out_dir} and digest to {args.merged_dir}/results_digest.md")


if __name__ == "__main__":
    main()
