"""
Exp 2: Ground-Truth Active-Speech Splice Localization Benchmark (Large-Scale, n=500-1000)
Compares 4 localizers on exact known fake splice timestamps:
  1. Real-GRU (Stage-I baseline)
  2. FrameHead (ProSDD zero-overhead)
  3. CNN-Grad  (Pre-encoder gradient attribution)
  4. WinProSDD (Locked primary localizer: 0.8s sliding-window ProSDD)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data_loader import iter_dataset_shard
from core.faithfulness import create_active_splice
from core.localizers import fit_real_prosody_gru, localize_gru, localize_prosdd_suite
from core.prosdd_model import ProSDDLocModel, resolve_checkpoint
from core.prosody_physics import center_pad_crop, classify_frames, extract_prosody_physics
from scripts.git_sync import sync_files_to_git


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prosdd_asv19", choices=["prosdd_asv19", "prosdd_asv5"])
    p.add_argument("--dataset", default="emofake")
    p.add_argument("--num_splices", type=int, default=500)
    p.add_argument("--gru_ref_clips", type=int, default=150)
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--local_manifest", type=str, default=None)
    p.add_argument("--splice_source", choices=["fake", "real"], default="fake",
                   help="'real' = CONTROL: insert a segment from ANOTHER REAL utterance. If localizers still score high, "
                        "they are detecting boundaries / speaker change, not fakeness.")
    p.add_argument("--splice_frames", type=int, default=None, help="override config splice length (20 ms frames)")
    p.add_argument("--win_frames", type=int, default=None, help="override WinProSDD window length (frames)")
    p.add_argument("--out_dir", default="results/merged")
    p.add_argument("--git_push", action="store_true")
    p.add_argument("--git_branch", default="runs")
    args = p.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    splice_frames = args.splice_frames or cfg["splice_frames"]
    win_frames = args.win_frames or cfg["win_prosdd_frames"]
    tag = "" if (args.splice_source == "fake" and args.splice_frames is None and args.win_frames is None) \
        else f"__src-{args.splice_source}_sf{splice_frames}_wf{win_frames}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_checkpoint(args.model, cfg, ckpt_path=args.ckpt_path)
    model = ProSDDLocModel(ckpt, backbone_name=cfg["models"][args.model]["backbone"]).to(device)

    need_real = args.gru_ref_clips + args.num_splices + 100
    need_fake = args.num_splices + 100
    real_wavs, fake_wavs = [], []

    print(f"[exp02] Collecting {need_real} real + {need_fake} fake clips from {args.dataset}...")
    for item in iter_dataset_shard(args.dataset, cfg, local_manifest=args.local_manifest):
        y4 = center_pad_crop(item["wav"], cfg["target_samples"])
        if item["label"] == 0 and len(real_wavs) < need_real:
            real_wavs.append(y4)
        elif item["label"] == 1 and len(fake_wavs) < need_fake:
            fake_wavs.append(y4)
        if len(real_wavs) >= need_real and len(fake_wavs) >= need_fake:
            break

    # Train Real-GRU strictly on disjoint reference real clips
    ref_feats, ref_acts = [], []
    for w in tqdm(real_wavs[: args.gru_ref_clips], desc="Extracting GRU real ref"):
        ph = extract_prosody_physics(w)
        ref_feats.append(ph["feat"])
        ref_acts.append(ph["is_active"])
    gru, f_mu, f_sd = fit_real_prosody_gru(ref_feats, ref_acts, device=device, seed=cfg["seed"])

    eval_reals = real_wavs[args.gru_ref_clips :]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    saved_examples = []

    pbar = tqdm(total=args.num_splices, desc="Evaluating splices")
    idx = 0
    while len(rows) < args.num_splices and idx < min(len(eval_reals), len(fake_wavs)):
        if args.splice_source == "real":
            src = eval_reals[(idx + len(eval_reals) // 2 + 1) % len(eval_reals)]   # a different real clip
        else:
            src = fake_wavs[idx]
        sp = create_active_splice(eval_reals[idx], src, splice_frames=splice_frames, rng=rng)
        idx += 1
        if sp is None:
            continue
        spliced, gt, s_r, e_r = sp
        ph = extract_prosody_physics(spliced)
        act = ph["is_active"]
        if gt[act].sum() == 0 or (gt[act] == 0).sum() == 0:
            continue

        c_gru = localize_gru(gru, ph["feat"], act, f_mu, f_sd, device)
        suite = localize_prosdd_suite(
            model, spliced, act, device=device,
            win_frames=win_frames, stride=cfg["win_prosdd_stride"], compute_grad=True
        )

        row = {"splice_id": len(rows), "start_frame": s_r, "end_frame": e_r}
        for name, c in [
            ("real_gru", c_gru),
            ("frame_head", suite["frame_head"]),
            ("cnn_grad", suite["cnn_grad"]),
            ("win_prosdd", suite["win_prosdd"]),
        ]:
            auc = float(roc_auc_score(gt[act], c[act]))
            peak_t = int(np.where(act)[0][np.argmax(c[act])])
            hit = int(gt[peak_t] == 1)
            # IoU at top-20% active frames
            thr = float(np.percentile(c[act], 80))
            pred_bin = (c >= thr) & act
            inter = int((pred_bin & (gt == 1)).sum())
            union = int((pred_bin | ((gt == 1) & act)).sum())
            iou = float(inter / max(1, union))
            row[f"{name}_auroc"] = auc
            row[f"{name}_hit"] = hit
            row[f"{name}_iou"] = iou
        rows.append(row)

        if len(saved_examples) < 5:
            saved_examples.append(
                {
                    "wav": spliced,
                    "gt": gt,
                    "act": act,
                    "win_prosdd": suite["win_prosdd"],
                    "frame_head": suite["frame_head"],
                    "real_gru": c_gru,
                }
            )
        pbar.update(1)
    pbar.close()

    os.makedirs(args.out_dir, exist_ok=True)
    out_fp = os.path.join(args.out_dir, f"exp02_splice_gt__{args.model}__{args.dataset}{tag}.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(out_fp, index=False)

    ex_fp = os.path.join(args.out_dir, f"exp02_splice_examples__{args.model}__{args.dataset}{tag}.npz")
    if saved_examples:
        np.savez_compressed(
            ex_fp,
            wavs=np.stack([e["wav"] for e in saved_examples]),
            gts=np.stack([e["gt"] for e in saved_examples]),
            acts=np.stack([e["act"] for e in saved_examples]),
            win_prosdd=np.stack([e["win_prosdd"] for e in saved_examples]),
            frame_head=np.stack([e["frame_head"] for e in saved_examples]),
            real_gru=np.stack([e["real_gru"] for e in saved_examples]),
        )

    print(f"\n=== EXP 2 SUMMARY (n={len(df)} splices on {args.dataset} | source={args.splice_source} | "
          f"splice={splice_frames}f | window={win_frames}f) ===")
    for name in ["real_gru", "cnn_grad", "frame_head", "win_prosdd"]:
        print(
            f"  {name:<12s} | Frame-AUROC: {df[f'{name}_auroc'].mean():.4f} +/- {df[f'{name}_auroc'].std():.4f} "
            f"| Peak Hit: {df[f'{name}_hit'].mean()*100:5.1f}% | IoU@20: {df[f'{name}_iou'].mean():.3f}"
        )

    if args.git_push:
        sync_files_to_git([out_fp, ex_fp], f"exp02: splice GT {args.dataset} (n={len(df)})", args.git_branch)


if __name__ == "__main__":
    main()
