"""
CPU-only extraction of GENERIC acoustic features, used as a CONTROL for the physical prosody cues.

Question it answers: would ANY five (or twenty-six) extra features rescue the detector's errors as well as the five
interpretable physical cues do?   Two control sets are produced per clip (same 4 s centre crop as exp01):
    gen5  : spectral centroid, spectral flatness, spectral flux, high-frequency energy ratio, zero-crossing rate
    mfcc26: mean and std of 13 MFCCs
No model / GPU needed.  Output keyed by global_idx so it joins onto results/shards by that column.

    python scripts/extract_generic_features.py --dataset emofake --start_idx 0 --end_idx 17500
"""
import argparse
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.prosody_physics import center_pad_crop  # noqa: E402

GEN5 = ["gen_centroid", "gen_flatness", "gen_flux", "gen_hf_ratio", "gen_zcr"]
MFCC26 = [f"mfcc_m{i}" for i in range(13)] + [f"mfcc_s{i}" for i in range(13)]


def generic_features(y16k: np.ndarray, sr: int = 16000, target: int = 64000) -> dict:
    y = center_pad_crop(y16k, target)
    # analyse only the non-padded part so zero-padding cannot leak in as a "feature"
    nz = np.where(np.abs(y) > 1e-7)[0]
    if len(nz) > 2048:
        y = y[nz[0]: nz[-1] + 1]
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=160)) + 1e-10
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    flux = np.sqrt((np.diff(S, axis=1) ** 2).sum(axis=0))
    flux = flux / (np.linalg.norm(S, axis=0)[1:] + 1e-10)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    hf = (S[freqs >= 4000] ** 2).sum(axis=0) / ((S ** 2).sum(axis=0) + 1e-10)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=160)[0]
    out = {"gen_centroid": float(cent.mean()), "gen_flatness": float(flat.mean()), "gen_flux": float(flux.mean()),
           "gen_hf_ratio": float(hf.mean()), "gen_zcr": float(zcr.mean())}
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=40)), n_mfcc=13)
    for i in range(13):
        out[f"mfcc_m{i}"] = float(mf[i].mean())
        out[f"mfcc_s{i}"] = float(mf[i].std())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--local_manifest", default=None)
    p.add_argument("--out_dir", default="results/generic")
    p.add_argument("--git_push", action="store_true")
    p.add_argument("--git_branch", default="runs")
    args = p.parse_args()

    from core.data_loader import iter_dataset_shard  # imported late so unit tests need no `datasets`
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    end_tag = f"{args.end_idx:06d}" if args.end_idx is not None else "END"
    out_fp = os.path.join(args.out_dir, f"generic__{args.dataset}__{args.start_idx:06d}_{end_tag}.parquet")

    rows = []
    total = (args.end_idx - args.start_idx) if args.end_idx is not None else None
    for item in tqdm(iter_dataset_shard(args.dataset, cfg, args.start_idx, args.end_idx, args.local_manifest), total=total):
        try:
            feats = generic_features(item["wav"])
        except Exception:
            continue
        rows.append({"global_idx": item["global_idx"], **feats})
    pd.DataFrame(rows).to_parquet(out_fp, index=False)
    print(f"[generic] saved {len(rows):,} rows -> {out_fp}")
    if args.git_push:
        from scripts.git_sync import sync_files_to_git
        sync_files_to_git([out_fp], f"generic features {os.path.basename(out_fp)}", args.git_branch)


if __name__ == "__main__":
    main()
