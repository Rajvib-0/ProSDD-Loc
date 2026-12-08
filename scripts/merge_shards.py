"""Merge & deduplicate sharded .parquet results across Colab accounts."""
import argparse
import glob
import os
from collections import defaultdict

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="results/shards")
    p.add_argument("--out_dir", default="results/merged")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, "*.parquet")))
    if not files:
        print(f"No .parquet shards found in {args.input_dir}")
        return

    groups = defaultdict(list)
    for fp in files:
        base = os.path.basename(fp)
        parts = base.replace(".parquet", "").split("__")
        if len(parts) >= 3:
            key = f"{parts[0]}__{parts[1]}"
        else:
            key = base.replace(".parquet", "")
        groups[key].append(fp)

    for key, fps in groups.items():
        dfs = [pd.read_parquet(f) for f in fps]
        merged = pd.concat(dfs, ignore_index=True)
        if "global_idx" in merged.columns:
            merged = merged.drop_duplicates(subset=["global_idx"]).sort_values("global_idx").reset_index(drop=True)
        out_fp = os.path.join(args.out_dir, f"{key}.parquet")
        merged.to_parquet(out_fp, index=False)
        n_real = int((merged["label"] == 0).sum()) if "label" in merged.columns else -1
        n_fake = int((merged["label"] == 1).sum()) if "label" in merged.columns else -1
        print(f"[merge_shards] {key}: {len(fps)} shard(s) -> {len(merged):,} rows (real={n_real:,}, fake={n_fake:,}) -> {out_fp}")


if __name__ == "__main__":
    main()
