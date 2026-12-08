"""
Exp 3: Large-Scale Matched Contiguous-Block Deletion Faithfulness (n=500-1000 Fakes)
Tests whether deleting the Top-0.6s active window flagged by each localizer drops spoof confidence
significantly more than deleting a matched Random or Bottom 0.6s window (no OOD zero-fill artifacts).
Also extracts localized physical cue attributions inside the top WinProSDD window.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.faithfulness import matched_contiguous_block_faithfulness
from core.localizers import fit_real_prosody_gru, localize_gru, localize_prosdd_suite
from core.prosdd_model import ProSDDLocModel, resolve_checkpoint
from core.prosody_physics import center_pad_crop, explain_flagged_window, extract_prosody_physics
from scripts.git_sync import sync_files_to_git


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prosdd_asv19", choices=["prosdd_asv19", "prosdd_asv5"])
    p.add_argument("--dataset", default="emofake")
    p.add_argument("--num_fakes", type=int, default=500)
    p.add_argument("--gru_ref_clips", type=int, default=150)
    p.add_argument("--ref_npz", type=str, default=None)
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--local_manifest", type=str, default=None)
    p.add_argument("--out_dir", default="results/merged")
    p.add_argument("--git_push", action="store_true")
    p.add_argument("--git_branch", default="runs")
    args = p.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_checkpoint(args.model, cfg, ckpt_path=args.ckpt_path)
    model = ProSDDLocModel(ckpt, backbone_name=cfg["models"][args.model]["backbone"]).to(device)

    ref_path = args.ref_npz or f"configs/ref_stats_{args.dataset}.npz"
    ref_data = np.load(ref_path) if os.path.exists(ref_path) else None
    cov_ref = ref_data["cov_ref"] if ref_data is not None else np.eye(6)
    ref_teo = float(ref_data["ref_teo_median"]) if ref_data is not None else 0.30
    ref_tv = float(ref_data["ref_tv_median"]) if ref_data is not None else 0.65

    real_wavs, fake_items = [], []
    print(f"[exp03] Collecting {args.gru_ref_clips} real ref + {args.num_fakes} fake clips from {args.dataset}...")
    for item in iter_dataset_shard(args.dataset, cfg, local_manifest=args.local_manifest):
        y4 = center_pad_crop(item["wav"], cfg["target_samples"])
        if item["label"] == 0 and len(real_wavs) < args.gru_ref_clips:
            real_wavs.append(y4)
        elif item["label"] == 1 and len(fake_items) < args.num_fakes:
            item["wav4"] = y4
            fake_items.append(item)
        if len(real_wavs) >= args.gru_ref_clips and len(fake_items) >= args.num_fakes:
            break

    ref_feats, ref_acts = [], []
    for w in tqdm(real_wavs, desc="Fitting Real-GRU"):
        ph = extract_prosody_physics(w)
        ref_feats.append(ph["feat"])
        ref_acts.append(ph["is_active"])
    gru, f_mu, f_sd = fit_real_prosody_gru(ref_feats, ref_acts, device=device, seed=cfg["seed"])

    rows = []
    forensic_pack = []
    for idx, item in enumerate(tqdm(fake_items, desc="Contiguous-block faithfulness")):
        w = item["wav4"]
        ph = extract_prosody_physics(w)
        act = ph["is_active"]

        suite = localize_prosdd_suite(
            model, w, act, device=device,
            win_frames=cfg["win_prosdd_frames"], stride=cfg["win_prosdd_stride"], compute_grad=True
        )
        x_cnn = suite["x_cnn"]
        c_gru = localize_gru(gru, ph["feat"], act, f_mu, f_sd, device)

        rec = {"idx": idx, "utt_id": item["utt_id"], "emotion": item["emotion"], "attack": item["attack"]}
        valid = True
        for name, c in [
            ("real_gru", c_gru),
            ("frame_head", suite["frame_head"]),
            ("cnn_grad", suite["cnn_grad"]),
            ("win_prosdd", suite["win_prosdd"]),
        ]:
            res = matched_contiguous_block_faithfulness(
                model, x_cnn, c, act, block_frames=cfg["faithfulness_block_frames"], rng_seed=cfg["seed"] + idx
            )
            if res is None:
                valid = False
                break
            for k, v in res.items():
                rec[f"{name}_{k}"] = v
        if not valid:
            continue

        # Localized "Why" physical explanation inside top WinProSDD window
        s_w = int(rec["win_prosdd_top_start_frame"])
        e_w = int(rec["win_prosdd_top_end_frame"])
        rec.update(explain_flagged_window(ph["feat"], s_w, e_w, cov_ref, ref_teo, ref_tv))
        rows.append(rec)

        if len(forensic_pack) < 6:
            forensic_pack.append(
                {
                    "wav": w,
                    "feat": ph["feat"],
                    "act": act,
                    "win_prosdd": suite["win_prosdd"],
                    "frame_head": suite["frame_head"],
                    "top_start": s_w,
                    "top_end": e_w,
                }
            )

    os.makedirs(args.out_dir, exist_ok=True)
    out_fp = os.path.join(args.out_dir, f"exp03_faithfulness__{args.model}__{args.dataset}.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(out_fp, index=False)

    ex_fp = os.path.join(args.out_dir, f"exp03_forensic_cases__{args.model}__{args.dataset}.npz")
    if forensic_pack:
        np.savez_compressed(
            ex_fp,
            wavs=np.stack([e["wav"] for e in forensic_pack]),
            feats=np.stack([e["feat"] for e in forensic_pack]),
            acts=np.stack([e["act"] for e in forensic_pack]),
            win_prosdd=np.stack([e["win_prosdd"] for e in forensic_pack]),
            frame_head=np.stack([e["frame_head"] for e in forensic_pack]),
            top_bounds=np.array([[e["top_start"], e["top_end"]] for e in forensic_pack]),
        )

    print(f"\n=== EXP 3 SUMMARY (n={len(df)} fakes on {args.dataset}) ===")
    for name in ["real_gru", "frame_head", "cnn_grad", "win_prosdd"]:
        print(
            f"  {name:<12s} | Top: {df[f'{name}_drop_top'].mean():+.4f} "
            f"| Rand: {df[f'{name}_drop_rand'].mean():+.4f} "
            f"| Bot: {df[f'{name}_drop_bot'].mean():+.4f} "
            f"| Gap(Top-Rand): {df[f'{name}_gap_top_rand'].mean():+.4f}"
        )

    if args.git_push:
        sync_files_to_git([out_fp, ex_fp], f"exp03: faithfulness {args.dataset} (n={len(df)})", args.git_branch)


if __name__ == "__main__":
    main()
