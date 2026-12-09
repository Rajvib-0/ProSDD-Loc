import glob
import json
import sys

import pandas as pd
from datasets import load_dataset

HF = {
    "emofake": "SpeechAntiSpoofingBenchmarks/EmoFake_test",
    "asv19_la": "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    "asv5": "SpeechAntiSpoofingBenchmarks/ASVspoof5",
    "inthewild": "SpeechAntiSpoofingBenchmarks/InTheWild",
}

key = sys.argv[1]
files = sorted(glob.glob(f"results/shards/*__{key}__*.parquet"))
if not files:
    print(f"[warn] No shard files matched results/shards/*__{key}__*.parquet")
    sys.exit(0)

max_idx = max(int(pd.read_parquet(fp, columns=["global_idx"])["global_idx"].max()) for fp in files)

try:
    ds = load_dataset(HF[key], split="test", streaming=True, columns=["path", "label", "notes"])
except TypeError:
    ds = load_dataset(HF[key], split="test", streaming=True).remove_columns(["audio"])

rows = []
for i, it in enumerate(ds):
    if i > max_idx:
        break
    n = json.loads(it["notes"]) if isinstance(it["notes"], str) else (it["notes"] or {})
    rows.append({
        "global_idx": i,
        "meta_label": int(it["label"]),
        "utt_id": str(n.get("utterance_id") or it["path"]),
        "speaker": str(n.get("speaker_id") or n.get("speaker") or "unknown"),
        "emotion": str(n.get("emotion") or "unknown"),
        "attack": str(n.get("attack_id") or n.get("method") or "unknown"),
        "codec": str(n.get("codec") or "unknown"),
    })
meta = pd.DataFrame(rows)

for fp in files:
    d = pd.read_parquet(fp).drop(columns=["utt_id", "speaker", "emotion", "attack", "codec"], errors="ignore")
    m = d.merge(meta, on="global_idx", how="left")
    assert (m["label"] == m["meta_label"]).all(), f"LABEL MISMATCH in {fp}, do not use"
    m.drop(columns=["meta_label"]).to_parquet(fp, index=False)
    print(f"{fp} OK | speakers: {m.speaker.nunique()} | attacks: {m.attack.nunique()} | emotions: {m.emotion.nunique()}")
