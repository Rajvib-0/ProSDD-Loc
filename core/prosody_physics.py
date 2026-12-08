from typing import Dict, Tuple

import numpy as np
import parselmouth
from scipy.linalg import eigvalsh


def center_pad_crop(y: np.ndarray, target_len: int = 64000) -> np.ndarray:
    """Exact ProSDD data_utils_eval.py preprocessing: 4s centered crop or centered zero-pad, no norm."""
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if n == target_len:
        return y
    if n > target_len:
        start = (n - target_len) // 2
        return y[start : start + target_len]
    pad_total = target_len - n
    left = pad_total // 2
    right = pad_total - left
    return np.pad(y, (left, right), mode="constant")


def classify_frames(
    wav: np.ndarray,
    n_frames: int = 200,
    active_rms_ratio: float = 0.05,
    zero_pad_peak_eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition the 200 frames into (is_pad, is_pause, is_active)."""
    hop = len(wav) // n_frames
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    peak = np.max(np.abs(frames), axis=1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    is_pad = peak < zero_pad_peak_eps
    is_active = (~is_pad) & (rms > active_rms_ratio * (rms.max() + 1e-12))
    is_pause = (~is_pad) & (~is_active)
    return is_pad, is_pause, is_active


def compute_dfa_alpha(sig: np.ndarray) -> float:
    """Detrended Fluctuation Analysis scaling exponent alpha on voiced semitone F0."""
    sig = np.asarray(sig, dtype=np.float64)
    if len(sig) < 20 or np.std(sig) < 1e-6:
        return float("nan")
    y = np.cumsum(sig - np.mean(sig))
    scales = np.unique(np.floor(np.geomspace(4, max(6, len(sig) // 4), num=8)).astype(int))
    flucts, valid_s = [], []
    for s in scales:
        n_seg = len(y) // s
        if n_seg < 2:
            continue
        t = np.arange(s, dtype=np.float64)
        t_mean = t.mean()
        t_var = np.sum((t - t_mean) ** 2) + 1e-12
        rms_list = []
        for i in range(n_seg):
            seg = y[i * s : (i + 1) * s]
            slope = np.sum((t - t_mean) * (seg - seg.mean())) / t_var
            intercept = seg.mean() - slope * t_mean
            rms_list.append(np.mean((seg - (slope * t + intercept)) ** 2))
        f_val = float(np.sqrt(np.mean(rms_list)))
        if f_val > 1e-9:
            flucts.append(f_val)
            valid_s.append(s)
    if len(valid_s) < 3:
        return float("nan")
    return float(np.polyfit(np.log(valid_s), np.log(flucts), 1)[0])


def fisher_rao_cov_dist(cov_a: np.ndarray, cov_b: np.ndarray) -> float:
    """Affine-invariant Riemannian / Fisher-Rao geodesic distance between SPD covariances."""
    vals = np.clip(eigvalsh(cov_a, cov_b), 1e-9, None)
    return float(np.sqrt(np.sum(np.log(vals) ** 2)))


def extract_prosody_physics(
    wav: np.ndarray,
    sr: int = 16000,
    n_frames: int = 200,
    cov_reg: float = 1e-3,
    active_rms_ratio: float = 0.05,
    zero_pad_peak_eps: float = 1e-7,
) -> Dict[str, object]:
    """
    Fast CPU extraction of 6D frame prosody + 5 interpretable physical cues:
      Frame features [200, 6]: [f0_st, df0, log_rms, drms, log_teo, dteo]
      Utterance descriptors:
        1. norm_tv    (mean |df0| over voiced transitions)
        2. norm_qv    (mean df0^2 over voiced transitions)
        3. dfa_alpha  (DFA scaling exponent of voiced semitone F0)
        4. teo_rough  (std of discrete Teager Energy Operator velocity dteo)
        5. cov_u      (6x6 regularized SPD covariance -> Fisher-Rao distance vs real ref)
    """
    hop = len(wav) // n_frames
    is_pad, is_pause, is_active = classify_frames(
        wav, n_frames=n_frames, active_rms_ratio=active_rms_ratio, zero_pad_peak_eps=zero_pad_peak_eps
    )

    # Fast Praat pitch extraction (~5-8 ms/clip)
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=65.0, pitch_ceiling=500.0)
    times = (np.arange(n_frames) + 0.5) * 0.02
    f0 = np.array([pitch.get_value_at_time(float(t)) for t in times], dtype=np.float64)
    f0 = np.nan_to_num(f0, nan=0.0)
    voiced = f0 > 0

    f0_st = np.zeros(n_frames, dtype=np.float64)
    if voiced.sum() >= 3:
        med = float(np.median(f0[voiced]))
        f0_st[voiced] = 12.0 * np.log2(f0[voiced] / med)

    # Vectorized RMS & Exact Discrete Teager Energy Operator: Psi[x[n]] = x[n]^2 - x[n-1]*x[n+1]
    x = wav.astype(np.float64)
    teo = np.zeros_like(x)
    teo[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    abs_teo = np.abs(teo)

    x_frames = x[: n_frames * hop].reshape(n_frames, hop)
    t_frames = abs_teo[: n_frames * hop].reshape(n_frames, hop)
    log_rms = np.log(np.sqrt(np.mean(x_frames ** 2, axis=1)) + 1e-6)
    log_teo = np.log(np.mean(t_frames, axis=1) + 1e-8)

    log_rms = (log_rms - log_rms.mean()) / (log_rms.std() + 1e-6)
    log_teo = (log_teo - log_teo.mean()) / (log_teo.std() + 1e-6)

    # Masked pitch delta (strictly consecutive voiced frames to prevent unvoiced spikes)
    df0 = np.zeros(n_frames, dtype=np.float64)
    v_pair = voiced[1:] & voiced[:-1]
    df0[1:][v_pair] = f0_st[1:][v_pair] - f0_st[:-1][v_pair]
    drms = np.diff(log_rms, prepend=log_rms[0])
    dteo = np.diff(log_teo, prepend=log_teo[0])

    feat = np.stack([f0_st, df0, log_rms, drms, log_teo, dteo], axis=-1).astype(np.float32)

    v_diffs = df0[1:][v_pair]
    norm_tv = float(np.mean(np.abs(v_diffs))) if len(v_diffs) > 0 else 0.0
    norm_qv = float(np.mean(v_diffs ** 2)) if len(v_diffs) > 0 else 0.0
    dfa_alpha = compute_dfa_alpha(f0_st[voiced]) if voiced.sum() >= 20 else float("nan")
    teo_rough = float(np.std(dteo))

    # Active-speech TEO roughness (cleanly excludes zero-pad silence)
    teo_rough_active = float(np.std(dteo[is_active])) if is_active.sum() >= 5 else teo_rough

    cov_u = np.cov(feat.astype(np.float64).T) + cov_reg * np.eye(6)

    return {
        "feat": feat,
        "voiced": voiced,
        "is_pad": is_pad,
        "is_pause": is_pause,
        "is_active": is_active,
        "cov_u": cov_u,
        "norm_tv": norm_tv,
        "norm_qv": norm_qv,
        "dfa_alpha": dfa_alpha,
        "teo_rough": teo_rough,
        "teo_rough_active": teo_rough_active,
        "pad_frac": float(is_pad.mean()),
        "pause_frac": float(is_pause.mean()),
        "active_frac": float(is_active.mean()),
        "voiced_frac": float(voiced.mean()),
    }


def explain_flagged_window(
    feat: np.ndarray,
    start_frame: int,
    end_frame: int,
    ref_cov: np.ndarray,
    ref_teo_std: float,
    ref_tv: float,
    cov_reg: float = 1e-2,
) -> Dict[str, float]:
    """Compute interpretable physical cue attribution specifically inside a localized window."""
    seg = feat[start_frame:end_frame].astype(np.float64)
    if len(seg) < 4:
        return {"win_fisher_rao": float("nan"), "win_teo_ratio": float("nan"), "win_tv_ratio": float("nan")}
    cov_w = np.cov(seg.T) + cov_reg * np.eye(6)
    cov_r = ref_cov + cov_reg * np.eye(6)
    fr = fisher_rao_cov_dist(cov_w, cov_r)
    teo_std = float(np.std(seg[:, 5]))
    tv = float(np.mean(np.abs(seg[:, 1])))
    return {
        "win_fisher_rao": fr,
        "win_teo_ratio": teo_std / (ref_teo_std + 1e-6),
        "win_tv_ratio": tv / (ref_tv + 1e-6),
    }
