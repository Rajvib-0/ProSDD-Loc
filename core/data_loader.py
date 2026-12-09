import io
import json
from typing import Dict, Iterator, Optional

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset


def _parse_label(raw_lbl) -> int:
    """Normalize dataset labels to 0 = bonafide (real), 1 = spoof (fake)."""
    if isinstance(raw_lbl, (bool, np.bool_)):
        return int(raw_lbl)
    if isinstance(raw_lbl, (int, np.integer)):
        return int(raw_lbl)
    s = str(raw_lbl).strip().lower()
    if s in ("0", "0.0"):
        return 0
    if s in ("1", "1.0"):
        return 1
    if any(k in s for k in ("bona", "real", "human", "genuine")):
        return 0
    return 1


def _decode_audio_item(audio_field, target_sr: int = 16000) -> Optional[np.ndarray]:
    """Decode Hugging Face Audio(decode=False) bytes/path to mono float32 at 16 kHz."""
    try:
        if isinstance(audio_field, dict):
            raw_bytes = audio_field.get("bytes")
            path = audio_field.get("path")
            if raw_bytes is not None:
                y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            elif path is not None:
                y, sr = sf.read(path, dtype="float32")
            else:
                return None
        elif isinstance(audio_field, str):
            y, sr = sf.read(audio_field, dtype="float32")
        else:
            return None
    except Exception:
        return None

    if y is None or len(y) == 0:
        return None
    if y.ndim > 1:
        y = y.mean(axis=-1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)


def _parse_notes(item: dict) -> dict:
    """The SpeechAntiSpoofingBenchmarks datasets store metadata as a JSON string in `notes`."""
    raw = item.get("notes")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _extract_meta(item: dict, idx: int) -> Dict[str, str]:
    n = _parse_notes(item)
    utt_id = n.get("utterance_id") or item.get("utt_id") or item.get("id") or item.get("path") or f"idx_{idx:07d}"
    speaker = n.get("speaker_id") or n.get("speaker") or item.get("speaker_id") or item.get("speaker") or "unknown"
    emotion = n.get("emotion") or item.get("emotion") or item.get("emo") or "unknown"
    attack = (n.get("attack_id") or n.get("method") or item.get("attack") or item.get("system_id")
              or item.get("system") or item.get("method") or "unknown")
    return {"utt_id": str(utt_id), "emotion": str(emotion), "attack": str(attack), "speaker": str(speaker)}


def iter_dataset_shard(
    dataset_key: str,
    cfg: dict,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    local_manifest: Optional[str] = None,
    target_sr: int = 16000,
) -> Iterator[dict]:
    """
    Unified sharded iterator over either:
      1. Hugging Face streaming dataset (fast shard-level skip/take)
      2. Local CSV manifest with columns: path, label [, utt_id, emotion, attack, speaker]
    Yields dicts: {global_idx, wav, label, utt_id, emotion, attack, speaker}
    """
    if local_manifest:
        df = pd.read_csv(local_manifest)
        sub = df.iloc[start_idx:end_idx] if end_idx is not None else df.iloc[start_idx:]
        for pos, row in sub.iterrows():
            wav = _decode_audio_item(str(row["path"]), target_sr=target_sr)
            if wav is None:
                continue
            yield {
                "global_idx": int(pos),
                "wav": wav,
                "label": _parse_label(row["label"]),
                "utt_id": str(row.get("utt_id", f"local_{pos:07d}")),
                "emotion": str(row.get("emotion", "unknown")),
                "attack": str(row.get("attack", "unknown")),
                "speaker": str(row.get("speaker", "unknown")),
            }
        return

    if dataset_key not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Expected one of {list(cfg['datasets'].keys())}")
    dcfg = cfg["datasets"][dataset_key]
    hf_id = dcfg.get("hf_id")
    if not hf_id:
        raise ValueError(f"Dataset '{dataset_key}' requires --local_manifest CSV.")

    ds = load_dataset(hf_id, split=dcfg["split"], streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    if start_idx > 0:
        ds = ds.skip(start_idx)
    if end_idx is not None:
        ds = ds.take(max(0, end_idx - start_idx))

    for offset, item in enumerate(ds):
        g_idx = start_idx + offset
        wav = _decode_audio_item(item.get("audio"), target_sr=target_sr)
        if wav is None:
            continue
        meta = _extract_meta(item, g_idx)
        yield {
            "global_idx": g_idx,
            "wav": wav,
            "label": _parse_label(item["label"]),
            **meta,
        }
