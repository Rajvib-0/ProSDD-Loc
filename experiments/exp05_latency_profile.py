"""
Exp 5: Inference Latency & Parameter Overhead Profiling
Measures exact ms/clip for:
  1. Frozen ProSDD Base (XLS-R 300M + Head)
  2. Active-Speech Gating + FrameHead (zero extra GPU forward pass)
  3. 5-Cue Physical Prosody Extraction (CPU parselmouth + TEO + Fisher-Rao)
  4. High-Precision WinProSDD Forensic Localization (17 sliding 0.8s windows)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.localizers import localize_win_prosdd
from core.prosdd_model import ProSDDLocModel, resolve_checkpoint
from core.prosody_physics import extract_prosody_physics, fisher_rao_cov_dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="prosdd_asv19")
    p.add_argument("--num_clips", type=int, default=100)
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--out_json", default="results/merged/exp05_latency.json")
    args = p.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_checkpoint(args.model, cfg, ckpt_path=args.ckpt_path)
    model = ProSDDLocModel(ckpt, backbone_name=cfg["models"][args.model]["backbone"]).to(device)

    rng = np.random.default_rng(42)
    wavs = [rng.normal(0, 0.1, size=64000).astype(np.float32) for _ in range(args.num_clips)]
    cov_ref = np.eye(6)

    # Warmup
    wb0 = torch.tensor(wavs[0], device=device).unsqueeze(0)
    _ = model.forward_full(wb0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. Base ProSDD + Active-Speech + FrameHead (batch=1 latency)
    t0 = time.perf_counter()
    for w in wavs:
        wb = torch.tensor(w, device=device).unsqueeze(0)
        act = torch.ones((1, 200), device=device)
        _ = model.forward_full(wb, active_mask=act)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_base = (time.perf_counter() - t0) / args.num_clips * 1000.0

    # 2. 5-Cue Physical Prosody (CPU)
    t0 = time.perf_counter()
    for w in wavs:
        ph = extract_prosody_physics(w)
        _ = fisher_rao_cov_dist(ph["cov_u"], cov_ref)
    ms_phys = (time.perf_counter() - t0) / args.num_clips * 1000.0

    # 3. High-Precision WinProSDD Localization (GPU, 17 windows batched)
    t0 = time.perf_counter()
    for w in wavs[: min(50, args.num_clips)]:
        wb = torch.tensor(w, device=device).unsqueeze(0)
        x_cnn = model.extract_cnn_latents(wb)
        _ = localize_win_prosdd(model, x_cnn, win_frames=cfg["win_prosdd_frames"], stride=cfg["win_prosdd_stride"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_win = (time.perf_counter() - t0) / min(50, args.num_clips) * 1000.0

    total_params = sum(p.numel() for p in model.parameters())
    res = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "frozen_backbone_params": int(total_params),
        "trainable_calibration_params": 6,  # 1 Active-ProSDD logit + 5 physical cues
        "ms_prosdd_base_plus_active_framehead": round(ms_base, 2),
        "ms_5cue_prosody_physics_cpu": round(ms_phys, 2),
        "ms_win_prosdd_forensic_gpu": round(ms_win, 2),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
