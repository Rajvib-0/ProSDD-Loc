from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class RealProsodyGRU(nn.Module):
    """
    Baseline localizer (Stage-I hypothesis): lightweight causal GRU trained strictly on real prosody.
    Included for principled ablation against ProSDD-native localizers (FrameHead, CNN-Grad, WinProSDD).
    """

    def __init__(self, d_in: int = 6, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.out(y)


def fit_real_prosody_gru(
    real_feats: List[np.ndarray],
    real_actives: List[np.ndarray],
    device: torch.device,
    epochs: int = 80,
    lr: float = 5e-3,
    seed: int = 42,
) -> Tuple[RealProsodyGRU, np.ndarray, np.ndarray]:
    """Train causal real-speech GRU strictly on active-speech frames of bonafide reference clips."""
    torch.manual_seed(seed)
    all_act = np.concatenate([f[m] for f, m in zip(real_feats, real_actives) if m.sum() > 2], axis=0)
    mu = all_act.mean(axis=0).astype(np.float32)
    sd = (all_act.std(axis=0) + 1e-6).astype(np.float32)

    X = torch.tensor(np.stack([(f - mu) / sd for f in real_feats]), dtype=torch.float32, device=device)
    M = torch.tensor(np.stack([m.astype(np.float32) for m in real_actives]), dtype=torch.float32, device=device)

    model = RealProsodyGRU(d_in=X.shape[-1], hidden=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X[:, :-1, :])
        err = ((pred - X[:, 1:, :]) ** 2).mean(dim=-1)
        mask = M[:, :-1] * M[:, 1:]
        loss = (err * mask).sum() / (mask.sum() + 1e-6)
        loss.backward()
        opt.step()

    model.eval()
    return model, mu, sd


@torch.no_grad()
def localize_gru(
    gru: RealProsodyGRU,
    feat: np.ndarray,
    active: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict next-frame 6D prosody residual curve [200] masked to active speech."""
    x = torch.tensor((feat - mu) / sd, dtype=torch.float32, device=device).unsqueeze(0)
    pred = gru(x[:, :-1, :])
    err = ((pred - x[:, 1:, :]) ** 2).mean(dim=-1).squeeze(0).cpu().numpy()
    curve = np.zeros(feat.shape[0], dtype=np.float32)
    curve[1:] = err
    curve = np.convolve(curve, np.ones(7) / 7.0, mode="same") * active.astype(np.float32)
    return curve.astype(np.float32)


@torch.no_grad()
def localize_win_prosdd(
    prosdd_model,
    x_cnn_single: torch.Tensor,
    win_frames: int = 40,
    stride: int = 10,
) -> np.ndarray:
    """
    LOCKED PRIMARY LOCALIZER (WinProSDD):
    Runs ProSDD's frozen 24-layer Transformer on overlapping 0.8s (40-frame) CNN latent windows
    (NO zero padding), then overlap-averages frame spoof logits into a 200-frame curve.
    NOTE: performance numbers are reported only from the saved result files (results/merged), never from this docstring.
    """
    T = x_cnn_single.size(1)
    starts = list(range(0, T - win_frames + 1, stride))
    if starts[-1] != T - win_frames:
        starts.append(T - win_frames)
    segs = torch.cat([x_cnn_single[:, s : s + win_frames, :] for s in starts], dim=0)  # [M, win, 1024]
    H_seg = prosdd_model.ssl.encoder(segs).last_hidden_state
    seg_spoof = (-prosdd_model.head(H_seg.mean(dim=1))[:, 1]).cpu().numpy()

    curve = np.zeros(T, dtype=np.float32)
    cnt = np.zeros(T, dtype=np.float32)
    for s, val in zip(starts, seg_spoof):
        curve[s : s + win_frames] += float(val)
        cnt[s : s + win_frames] += 1.0
    return (curve / np.maximum(cnt, 1.0)).astype(np.float32)


def localize_prosdd_suite(
    prosdd_model,
    wav_4s: np.ndarray,
    active_mask: np.ndarray,
    device: torch.device,
    win_frames: int = 40,
    stride: int = 10,
    compute_grad: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Compute ProSDD-native localization curves for a single 4s clip:
      - frame_head : Zero-overhead per-frame spoof logits (-head(H)[:, :, 1])
      - cnn_grad   : Input-gradient norm on pre-encoder CNN latents (optional)
      - win_prosdd : High-precision overlapping 0.8s sliding-window ProSDD
    """
    wb = torch.tensor(wav_4s, dtype=torch.float32, device=device).unsqueeze(0)
    x_cnn = prosdd_model.extract_cnn_latents(wb)

    out = {}
    if compute_grad:
        x_g = x_cnn.detach().clone().requires_grad_(True)
        H = prosdd_model.ssl.encoder(x_g).last_hidden_state
        act_t = torch.tensor(active_mask.astype(np.float32), dtype=torch.float32, device=device).view(1, -1, 1)
        denom = act_t.sum(dim=1) + 1e-6
        z = (H * act_t).sum(dim=1) / denom if float(act_t.sum()) > 0 else H.mean(dim=1)
        spoof_logit = -prosdd_model.head(z)[0, 1]
        prosdd_model.zero_grad(set_to_none=True)
        spoof_logit.backward()

        with torch.no_grad():
            out["frame_head"] = (-prosdd_model.head(H)[0, :, 1]).cpu().numpy().astype(np.float32)
            grad_norm = x_g.grad[0].norm(dim=-1).cpu().numpy()
            out["cnn_grad"] = np.convolve(grad_norm, np.ones(7) / 7.0, mode="same").astype(np.float32)
    else:
        with torch.no_grad():
            H = prosdd_model.encode_latents(x_cnn)
            out["frame_head"] = (-prosdd_model.head(H)[0, :, 1]).cpu().numpy().astype(np.float32)

    out["win_prosdd"] = localize_win_prosdd(prosdd_model, x_cnn, win_frames=win_frames, stride=stride)
    out["x_cnn"] = x_cnn.detach()
    return out
