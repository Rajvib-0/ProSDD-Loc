"""
Fit and save a shared, frozen real-speech physical reference (6x6 SPD covariance + TEO/TV stats)
so all 5-6 Colab accounts evaluate Fisher-Rao distances against the exact same reference manifold.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.prosody_physics import center_pad_crop, extract_prosody_physics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Dataset key in configs/config.yaml")
    p.add_argument("--num_real", type=int, default=300, help="Number of bonafide clips for reference manifold")
    p.add_argument("--local_manifest", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_path = args.out or f"configs/ref_stats_{args.dataset}.npz"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    ref_frames, ref_ids, tv_list, teo_list = [], [], [], []
    pbar = tqdm(total=args.num_real, desc=f"Fitting real ref ({args.dataset})")
    for item in iter_dataset_shard(args.dataset, cfg, start_idx=0, end_idx=None, local_manifest=args.local_manifest):
        if item["label"] != 0:
            continue
        y4 = center_pad_crop(item["wav"], cfg["target_samples"])
        phys = extract_prosody_physics(y4, sr=cfg["sample_rate"], n_frames=cfg["n_frames"], cov_reg=cfg["cov_reg"])
        ref_frames.append(phys["feat"])
        ref_ids.append(item["global_idx"])
        tv_list.append(phys["norm_tv"])
        teo_list.append(phys["teo_rough"])
        pbar.update(1)
        if len(ref_ids) >= args.num_real:
            break
    pbar.close()

    stacked = np.concatenate(ref_frames, axis=0).astype(np.float64)
    mu_ref = stacked.mean(axis=0)
    cov_ref = np.cov(stacked.T) + cfg["cov_reg"] * np.eye(6)

    np.savez(
        out_path,
        mu_ref=mu_ref,
        cov_ref=cov_ref,
        ref_global_indices=np.array(ref_ids, dtype=np.int64),
        ref_tv_median=float(np.median(tv_list)),
        ref_teo_median=float(np.median(teo_list)),
    )
    print(f"[fit_reference] Saved shared reference ({len(ref_ids)} real clips) -> {out_path}")


if __name__ == "__main__":
    main()
