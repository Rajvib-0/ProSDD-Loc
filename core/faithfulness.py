from typing import Dict, Optional, Tuple

import numpy as np
import torch

from core.prosody_physics import classify_frames


def create_active_splice(
    real_wav: np.ndarray,
    fake_wav: np.ndarray,
    splice_frames: int = 40,
    fade_samples: int = 320,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Insert a cross-faded active-speech fake segment (default 0.8s = 40 frames)
    into the active-speech interior of a real utterance.
    Returns (spliced_wav, gt_mask_200, start_frame, end_frame) or None if clip is too short.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    _, _, ra = classify_frames(real_wav)
    _, _, fa = classify_frames(fake_wav)
    ra_idx = np.where(ra)[0]
    fa_idx = np.where(fa)[0]
    if len(ra_idx) < splice_frames + 10 or len(fa_idx) < splice_frames:
        return None

    # Pick splice position inside active real speech (not strictly fixed so position varies)
    min_pos = int(ra_idx[0])
    max_pos = min(195 - splice_frames, int(ra_idx[-1]) - splice_frames)
    if max_pos <= min_pos:
        s_r = int(ra_idx[len(ra_idx) // 3])
    else:
        s_r = int(rng.integers(min_pos, max_pos + 1))
    e_r = min(198, s_r + splice_frames)
    L = e_r - s_r
    if L < 20:
        return None

    # Pick active fake source segment
    f_max = min(200 - L, int(fa_idx[-1]) - L + 1)
    s_f = int(fa_idx[0]) if f_max <= int(fa_idx[0]) else int(rng.integers(int(fa_idx[0]), f_max + 1))
    if s_f + L > 200:
        return None

    spliced = real_wav.copy()
    win = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    a0, a1 = s_r * 320, e_r * 320
    b0, b1 = s_f * 320, (s_f + L) * 320

    spliced[a0 : a0 + fade_samples] = (1.0 - win) * real_wav[a0 : a0 + fade_samples] + win * fake_wav[b0 : b0 + fade_samples]
    spliced[a0 + fade_samples : a1 - fade_samples] = fake_wav[b0 + fade_samples : b1 - fade_samples]
    spliced[a1 - fade_samples : a1] = win * real_wav[a1 - fade_samples : a1] + (1.0 - win) * fake_wav[b1 - fade_samples : b1]

    gt = np.zeros(200, dtype=np.int32)
    gt[s_r:e_r] = 1
    return spliced, gt, s_r, e_r


@torch.no_grad()
def matched_contiguous_block_faithfulness(
    prosdd_model,
    x_cnn_single: torch.Tensor,
    curve: np.ndarray,
    active_mask: np.ndarray,
    block_frames: int = 30,
    n_rand_seeds: int = 3,
    rng_seed: int = 42,
) -> Optional[Dict[str, float]]:
    """
    Contiguity-controlled deletion faithfulness:
    Deletes one contiguous `block_frames` (0.6s) window from the pre-encoder CNN latent
    sequence (no OOD zero-fill or synthetic patch noise) and re-scores the remaining speech.
    Compares Top-scoring window vs. Random active window (avg over n_rand_seeds) vs. Bottom window.
    """
    act_idx = np.where(active_mask)[0]
    if len(act_idx) < block_frames + 20:
        return None
    s_min, s_max = int(act_idx[0]), int(act_idx[-1]) - block_frames
    if s_max <= s_min:
        return None

    win_means = np.array([float(curve[s : s + block_frames].mean()) for s in range(s_min, s_max + 1)])
    s_top = s_min + int(np.argmax(win_means))
    s_bot = s_min + int(np.argmin(win_means))

    sp0 = float(prosdd_model.score_cnn_sequence(x_cnn_single)[0].item())

    def drop_score(s: int) -> float:
        x_cut = torch.cat([x_cnn_single[:, :s, :], x_cnn_single[:, s + block_frames :, :]], dim=1)
        return float(prosdd_model.score_cnn_sequence(x_cut)[0].item())

    drop_top = sp0 - drop_score(s_top)
    drop_bot = sp0 - drop_score(s_bot)

    rng = np.random.default_rng(rng_seed)
    rand_drops = []
    for _ in range(n_rand_seeds):
        s_rnd = int(rng.integers(s_min, s_max + 1))
        rand_drops.append(sp0 - drop_score(s_rnd))
    drop_rand = float(np.mean(rand_drops))

    return {
        "base_spoof": sp0,
        "drop_top": float(drop_top),
        "drop_rand": float(drop_rand),
        "drop_bot": float(drop_bot),
        "gap_top_rand": float(drop_top - drop_rand),
        "gap_top_bot": float(drop_top - drop_bot),
        "top_start_frame": s_top,
        "top_end_frame": s_top + block_frames,
    }
