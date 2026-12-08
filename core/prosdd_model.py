import os
import re
from pathlib import Path
from typing import Optional, Tuple

import gdown
import numpy as np
import torch
import torch.nn as nn
import yaml
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2Config, Wav2Vec2Model


def resolve_checkpoint(model_key: str, cfg: dict, ckpt_dir: str = "checkpoints", ckpt_path: Optional[str] = None) -> str:
    """Download (if needed) and return local path to the frozen ProSDD checkpoint."""
    if ckpt_path and os.path.exists(ckpt_path):
        return ckpt_path

    if model_key not in cfg["models"]:
        raise ValueError(f"Unknown model_key '{model_key}'. Expected one of {list(cfg['models'].keys())}")

    mcfg = cfg["models"][model_key]
    os.makedirs(ckpt_dir, exist_ok=True)
    local_path = os.path.join(ckpt_dir, mcfg["filename"])
    if os.path.exists(local_path) and os.path.getsize(local_path) > 100_000_000:
        return local_path

    gdrive_id = mcfg.get("gdrive_id")
    if not gdrive_id and mcfg.get("hf_meta_repo"):
        meta_path = hf_hub_download(repo_id=mcfg["hf_meta_repo"], filename="meta.yaml")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_txt = f.read()
        match = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", meta_txt)
        if not match:
            raise RuntimeError(
                f"Could not auto-resolve Google Drive checkpoint ID from {mcfg['hf_meta_repo']}/meta.yaml. "
                "Please download manually from ProSDD's Drive folder and pass --ckpt_path."
            )
        gdrive_id = match.group(1)

    url = f"https://drive.google.com/uc?id={gdrive_id}"
    print(f"[ProSDD-Loc] Downloading {model_key} checkpoint to {local_path} ...")
    gdown.download(url, local_path, quiet=False)
    if not os.path.exists(local_path) or os.path.getsize(local_path) < 100_000_000:
        raise RuntimeError(f"Checkpoint download failed or incomplete: {local_path}")
    return local_path


class ProSDDLocModel(nn.Module):
    """
    Exact inference-path wrapper for frozen ProSDD (wav2vec2-xls-r-300m + 2-layer head).
    Exposes:
      - Pre-encoder CNN latents X_cnn [B, 200, 1024]
      - Post-encoder frame representations H [B, 200, 1024]
      - Exact Base ProSDD score (mean over all 200 frames)
      - Active-Speech Gated ProSDD score (mean strictly over active-speech frames)
      - Per-frame spoof logits (-head(H)[:, :, 1]) for zero-overhead localization & shortcut auditing
    """

    def __init__(self, ckpt_path: str, backbone_name: str = "facebook/wav2vec2-xls-r-300m"):
        super().__init__()
        cfg = Wav2Vec2Config.from_pretrained(backbone_name)
        self.ssl = Wav2Vec2Model(cfg)
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 2),
        )
        self._load_strict_prosdd(ckpt_path)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_strict_prosdd(self, ckpt_path: str) -> None:
        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        raw_sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}

        ssl_sd, head_candidates = {}, {}
        stage1_drop_prefixes = ("mask_embed", "pros_ln", "final_proj")
        for k, v in raw_sd.items():
            if k.startswith("ssl."):
                ssl_sd[k[4:]] = v
            elif not any(k.startswith(p) for p in stage1_drop_prefixes):
                head_candidates[k] = v

        missing, unexpected = self.ssl.load_state_dict(ssl_sd, strict=False)
        assert set(missing) <= {"masked_spec_embed"}, f"Unexpected missing SSL keys: {missing}"
        assert len(unexpected) == 0, f"Unexpected SSL keys: {unexpected}"

        head_map = {}
        for k, v in head_candidates.items():
            shp = tuple(v.shape)
            if shp == (512, 1024):
                head_map["0.weight"] = v
            elif shp == (512,):
                head_map["0.bias"] = v
            elif shp == (2, 512):
                head_map["2.weight"] = v
            elif shp == (2,):
                head_map["2.bias"] = v
        assert len(head_map) == 4, f"Could not uniquely map 2-layer head from keys: {list(head_candidates.keys())}"
        self.head.load_state_dict(head_map, strict=True)

    @torch.no_grad()
    def extract_cnn_latents(self, wav_batch: torch.Tensor, n_frames: int = 200) -> torch.Tensor:
        """Exact ProSDD front-end: CNN feature extractor -> projection -> zero-pad 199->200."""
        x = self.ssl.feature_extractor(wav_batch).transpose(1, 2)
        x, _ = self.ssl.feature_projection(x)
        if x.size(1) < n_frames:
            pad = torch.zeros(x.size(0), n_frames - x.size(1), x.size(2), device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
        else:
            x = x[:, :n_frames, :]
        return x

    @torch.no_grad()
    def encode_latents(self, x_cnn: torch.Tensor) -> torch.Tensor:
        """Run 24-layer Transformer encoder without attention mask (exact ProSDD behavior)."""
        return self.ssl.encoder(x_cnn).last_hidden_state

    @torch.no_grad()
    def forward_full(
        self,
        wav_batch: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        nonpad_mask: Optional[torch.Tensor] = None,
        return_latents: bool = False,
    ) -> dict:
        """
        Single-pass extraction returning:
          - spoof_base: -logits[:, 1] from blind 200-frame mean pooling (exact ProSDD)
          - spoof_nonpad: -logits[:, 1] excluding zero-padding frames
          - spoof_active: -logits[:, 1] strictly over active-speech frames
          - frame_spoof: [B, 200] per-frame spoof logits (-head(H)[:, :, 1])
        Note: Higher spoof_* score = MORE FAKE (negated bonafide logit).
        """
        x_cnn = self.extract_cnn_latents(wav_batch)
        H = self.encode_latents(x_cnn)

        z_base = H.mean(dim=1)
        spoof_base = -self.head(z_base)[:, 1]
        frame_spoof = -self.head(H)[:, :, 1]

        out = {
            "spoof_base": spoof_base,
            "frame_spoof": frame_spoof,
        }

        if nonpad_mask is not None:
            w = nonpad_mask.float()
            fallback = (w.sum(dim=1, keepdim=True) < 1e-5).float()
            w = w + fallback  # fallback to uniform if clip is silent
            w = w / w.sum(dim=1, keepdim=True)
            z_np = (H * w.unsqueeze(-1)).sum(dim=1)
            out["spoof_nonpad"] = -self.head(z_np)[:, 1]

        if active_mask is not None:
            w = active_mask.float()
            fallback = (w.sum(dim=1, keepdim=True) < 1e-5).float()
            w = w + fallback
            w = w / w.sum(dim=1, keepdim=True)
            z_act = (H * w.unsqueeze(-1)).sum(dim=1)
            out["spoof_active"] = -self.head(z_act)[:, 1]

        if return_latents:
            out["X_cnn"] = x_cnn
            out["H"] = H
        return out

    @torch.no_grad()
    def score_cnn_sequence(self, x_cnn: torch.Tensor) -> torch.Tensor:
        """Score an arbitrary-length CNN latent sequence [B, T, 1024] -> spoof logit [B]."""
        H = self.ssl.encoder(x_cnn).last_hidden_state
        return -self.head(H.mean(dim=1))[:, 1]
