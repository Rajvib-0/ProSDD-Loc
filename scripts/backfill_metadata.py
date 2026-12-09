"""
Backfill speaker / attack / emotion / codec onto EXISTING shards (no audio decoding, no GPU).
The benchmark datasets store metadata as a JSON string in the `notes` column.

    python scripts/backfill_metadata.py emofake      # also: asv19_la | asv5 | inthewild
Aborts (does not overwrite) if the streamed labels do not match the shard labels.
"""
import glob
import json
import sys

import pandas as pd
from datasets import load_dataset

HF = {"emofake": "SpeechAntiSpoofingBenchmarks/EmoFake_test", "asv19_la": "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
      "asv5": "SpeechAntiSpoofingBenchmarks/ASVspoof5", "inthewild": "SpeechAntiSpoofingBenchmarks/InTheWild"}

key = sys.argv[1]
try:  # only the small columns -> no audio download
    ds = load_dataset(HF[key], split="test", streaming=True, columns=["path", "label", "notes"])
except TypeError:
    ds = load_dataset(HF[key], split="test", streaming=True).remove_columns(["audio"])

rows = []
for i, it in enumerate(ds):
    n = json.loads(it["notes"]) if isinstance(it["notes"], str) else (it["notes"] or {})
    rows.append({"global_idx": i, "meta_label": int(it["label"]), "utt_id": n.get("utterance_id", it["path"]),
                 "speaker": str(n.get("speaker_id") or n.get("speaker") or "unknown"),
                 "emotion": str(n.get("emotion") or "unknown"), "attack": str(n.get("attack_id") or n.get("method") or "unknown"),
                 "codec": str(n.get("codec") or "unknown")})
meta = pd.DataFrame(rows)

for fp in sorted(glob.glob(f"results/shards/*__{key}__*.parquet")):
    d = pd.read_parquet(fp).drop(columns=["utt_id", "speaker", "emotion", "attack", "codec"], errors="ignore")
    m = d.merge(meta, on="global_idx", how="left")
    assert (m["label"] == m["meta_label"]).all(), f"LABEL MISMATCH in {fp}: not overwriting"
    m.drop(columns=["meta_label"]).to_parquet(fp, index=False)
    print(fp, "OK | speakers:", m.speaker.nunique(), "| attacks:", m.attack.nunique())
