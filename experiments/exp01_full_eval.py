"""
Exp 1: Sharded Full-Dataset Evaluation
Runs frozen ProSDD in a single GPU pass per batch and logs per-utterance:
  - Base ProSDD (all 200 frames), Non-Pad ProSDD, and Active-Speech Gated ProSDD spoof scores
  - Shortcut Audit: mean frame spoof logits on Zero-Pad vs. Internal Pause vs. Active Speech
  - 5 Physical Prosody Cues: Norm-TV, Norm-QV, DFA alpha, Fisher-Rao SPD distance, TEO roughness
  - Supports automatic checkpointing (--save_every), --resume, and optional --git_push
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.metrics import compute_eer_auroc
from core.prosdd_model import ProSDDLocModel, resolve_checkpoint
from core.prosody_physics import center_pad_crop, extract_prosody_physics, fisher_rao_cov_dist
from scripts.git_sync import sync_files_to_git


def flush_batch(model, device, batch_items, cov_ref, ref_idx_set):
    wavs = np.stack([b["wav4"] for b in batch_items], axis=0)
    act_masks = np.stack([b["phys"]["is_active"] for b in batch_items], axis=0)
    nonpad_masks = np.stack([~b["phys"]["is_pad"] for b in batch_items], axis=0)

    wb = torch.tensor(wavs, dtype=torch.float32, device=device)
    act_t = torch.tensor(act_masks, dtype=torch.float32, device=device)
    np_t = torch.tensor(nonpad_masks, dtype=torch.float32, device=device)

    out = model.forward_full(wb, active_mask=act_t, nonpad_mask=np_t, return_latents=False)
    sp_base = out["spoof_base"].cpu().numpy()
    sp_nonpad = out["spoof_nonpad"].cpu().numpy()
    sp_active = out["spoof_active"].cpu().numpy()
    f_spoof = out["frame_spoof"].cpu().numpy()

    rows = []
    for i, item in enumerate(batch_items):
        p = item["phys"]
        fs = f_spoof[i]
        m_pad, m_pau, m_act = p["is_pad"], p["is_pause"], p["is_active"]
        fr_dist = fisher_rao_cov_dist(p["cov_u"], cov_ref) if cov_ref is not None else float("nan")
        rows.append(
            {
                "global_idx": item["global_idx"],
                "utt_id": item["utt_id"],
                "label": item["label"],
                "is_ref_clip": item["global_idx"] in ref_idx_set,
                "emotion": item["emotion"],
                "attack": item["attack"],
                "speaker": item["speaker"],
                "spoof_base": float(sp_base[i]),
                "spoof_nonpad": float(sp_nonpad[i]),
                "spoof_active": float(sp_active[i]),
                "mean_logit_pad": float(fs[m_pad].mean()) if m_pad.any() else float("nan"),
                "mean_logit_pause": float(fs[m_pau].mean()) if m_pau.any() else float("nan"),
                "mean_logit_active": float(fs[m_act].mean()) if m_act.any() else float("nan"),
                "norm_tv": p["norm_tv"],
                "norm_qv": p["norm_qv"],
                "dfa_alpha": p["dfa_alpha"],
                "fisher_rao": fr_dist,
                "teo_rough": p["teo_rough"],
                "teo_rough_active": p["teo_rough_active"],
                "pad_frac": p["pad_frac"],
                "pause_frac": p["pause_frac"],
                "active_frac": p["active_frac"],
                "voiced_frac": p["voiced_frac"],
                "framehead_peak_sec": float((int(np.argmax(np.where(m_act, fs, -1e9))) + 0.5) * 0.02) if m_act.any() else float("nan"),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prosdd_asv19", choices=["prosdd_asv19", "prosdd_asv5"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--ref_npz", type=str, default=None, help="Shared real reference .npz from fit_reference.py")
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--local_manifest", type=str, default=None)
    p.add_argument("--out_dir", default="results/shards")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--git_push", action="store_true")
    p.add_argument("--git_branch", default="runs")
    args = p.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_checkpoint(args.model, cfg, ckpt_path=args.ckpt_path)
    model = ProSDDLocModel(ckpt, backbone_name=cfg["models"][args.model]["backbone"]).to(device)

    ref_path = args.ref_npz or f"configs/ref_stats_{args.dataset}.npz"
    if not os.path.exists(ref_path):
        raise FileNotFoundError(
            f"Shared reference file not found: {ref_path}. "
            f"Run `python scripts/fit_reference.py --dataset {args.dataset}` first so all shards share the exact same Fisher-Rao reference."
        )
    ref_data = np.load(ref_path)
    cov_ref = ref_data["cov_ref"]
    ref_idx_set = set(int(i) for i in ref_data["ref_global_indices"])

    os.makedirs(args.out_dir, exist_ok=True)
    end_tag = f"{args.end_idx:06d}" if args.end_idx is not None else "END"
    out_fp = os.path.join(args.out_dir, f"{args.model}__{args.dataset}__{args.start_idx:06d}_{end_tag}.parquet")

    done_ids = set()
    all_rows = []
    if args.resume and os.path.exists(out_fp):
        prev = pd.read_parquet(out_fp)
        all_rows = prev.to_dict(orient="records")
        done_ids = set(int(i) for i in prev["global_idx"])
        print(f"[exp01] Resuming {out_fp}: {len(done_ids):,} clips already completed.")

    batch = []
    processed_since_save = 0
    t0 = time.time()
    total_est = (args.end_idx - args.start_idx) if args.end_idx is not None else None
    pbar = tqdm(total=total_est, desc=f"{args.model} | {args.dataset} [{args.start_idx}:{end_tag}]")

    for item in iter_dataset_shard(
        args.dataset, cfg, start_idx=args.start_idx, end_idx=args.end_idx, local_manifest=args.local_manifest
    ):
        pbar.update(1)
        if item["global_idx"] in done_ids:
            continue
        wav4 = center_pad_crop(item["wav"], cfg["target_samples"])
        phys = extract_prosody_physics(
            wav4,
            sr=cfg["sample_rate"],
            n_frames=cfg["n_frames"],
            cov_reg=cfg["cov_reg"],
            active_rms_ratio=cfg["active_rms_ratio"],
            zero_pad_peak_eps=cfg["zero_pad_peak_eps"],
        )
        item["wav4"] = wav4
        item["phys"] = phys
        batch.append(item)

        if len(batch) >= args.batch_size:
            all_rows.extend(flush_batch(model, device, batch, cov_ref, ref_idx_set))
            processed_since_save += len(batch)
            batch.clear()

        if processed_since_save >= args.save_every:
            pd.DataFrame(all_rows).to_parquet(out_fp, index=False)
            processed_since_save = 0
            if args.git_push:
                sync_files_to_git([out_fp], f"checkpoint: {os.path.basename(out_fp)} ({len(all_rows)} rows)", args.git_branch)

    if batch:
        all_rows.extend(flush_batch(model, device, batch, cov_ref, ref_idx_set))
        batch.clear()
    pbar.close()

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_fp, index=False)
    dt = time.time() - t0
    print(f"\n[exp01] Saved {len(df):,} rows -> {out_fp} ({dt:.1f}s, {dt/max(1,len(df))*1000:.1f} ms/clip)")

    ev = df[~df["is_ref_clip"]]
    if len(ev) > 0 and ev["label"].nunique() == 2:
        e_b, a_b = compute_eer_auroc(ev["label"].values, ev["spoof_base"].values)
        e_a, a_a = compute_eer_auroc(ev["label"].values, ev["spoof_active"].values)
        print(f"  Shard Summary (excl. ref, n={len(ev):,}):")
        print(f"    Base ProSDD (All 200) | EER: {e_b:5.2f}% | AUROC: {a_b:.4f}")
        print(f"    Active-Speech Gated   | EER: {e_a:5.2f}% | AUROC: {a_a:.4f}")

    if args.git_push:
        sync_files_to_git([out_fp], f"done: {os.path.basename(out_fp)} ({len(df)} rows)", args.git_branch)


if __name__ == "__main__":
    main()
