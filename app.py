"""
ProSDD-Loc demo: upload audio -> Fake or Real? Which part? Why?

Run from the repo root (same folder that contains core/, configs/, results/):
    pip install gradio librosa soundfile matplotlib praat-parselmouth
    python app.py            # then open the printed local URL
In Colab:  demo.launch(share=True)  (change the last line, or set SHARE=1)

What it shows
  1. Verdict + spoof score from the frozen ProSDD detector (active-speech gated).
  2. WHERE: sliding-window (WinProSDD) and per-frame score curves, flagged segments in seconds.
  3. WHY: the five prosody cues (+ numbers) placed against real/fake reference populations,
          and a window-level explanation for each flagged segment.
This is a research prototype: scores are uncalibrated and cue evidence is modest. It is
supporting evidence, not forensic proof.
"""
import glob
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.prosdd_model import ProSDDLocModel, resolve_checkpoint  # noqa: E402
from core.prosody_physics import (  # noqa: E402
    center_pad_crop, explain_flagged_window, extract_prosody_physics, fisher_rao_cov_dist,
)
from core.localizers import localize_prosdd_suite  # noqa: E402

SR = 16000
CHUNK = 64000          # 4 s, the ProSDD input length
NF = 200               # frames per chunk (20 ms)
MAX_SECONDS = 32       # keep CPU runs reasonable
PHYS_COLS = ["norm_tv", "norm_qv", "dfa_alpha", "fisher_rao", "teo_rough"]
CUE_LABEL = {
    "norm_tv": "Norm-TV (F0 path)", "norm_qv": "Norm-QV (F0 jitter)", "dfa_alpha": "DFA alpha (scaling)",
    "fisher_rao": "Fisher-Rao (manifold)", "teo_rough": "TEO roughness (excitation)",
}
RED, GREEN, GREY, BLUE = "#c8553d", "#4a6b5d", "#9a9a9a", "#3b5b8a"

with open(ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODELS, _POP = {}, {}


# ----------------------------------------------------------------------------- helpers
def get_model(key):
    if key not in _MODELS:
        ckpt = resolve_checkpoint(key, CFG)
        _MODELS[key] = ProSDDLocModel(ckpt, backbone_name=CFG["models"][key]["backbone"]).to(DEVICE).eval()
    return _MODELS[key]


def load_ref(ref_key):
    d = np.load(ROOT / "configs" / f"ref_stats_{ref_key}.npz")
    return {"cov": d["cov_ref"], "teo": float(d["ref_teo_median"]), "tv": float(d["ref_tv_median"])}


def population(model_key, ref_key):
    """Real/fake quartiles of each cue from your saved evaluation (results/merged), if present."""
    k = (model_key, ref_key)
    if k in _POP:
        return _POP[k]
    pop = None
    fp = ROOT / "results" / "merged" / f"{model_key}__{ref_key}.parquet"
    if not fp.exists():
        cand = glob.glob(str(ROOT / "results" / "merged" / f"*__{ref_key}.parquet")) \
            or glob.glob(str(ROOT / "results" / "shards" / f"{model_key}__{ref_key}__*.parquet"))
        fp = Path(cand[0]) if cand else None
    if fp is not None and fp.exists():
        df = pd.read_parquet(fp)
        if "is_ref_clip" in df:
            df = df[~df["is_ref_clip"]]
        pop = {}
        for c in PHYS_COLS:
            if c not in df:
                continue
            r, f_ = df.loc[df.label == 0, c].dropna(), df.loc[df.label == 1, c].dropna()
            if len(r) > 20 and len(f_) > 20:
                pop[c] = {"real": np.percentile(r, [25, 50, 75]), "fake": np.percentile(f_, [25, 50, 75])}
    _POP[k] = pop
    return pop


def split_chunks(y):
    """4 s chunks; a too-short tail (<1.5 s) is dropped; clips <4 s are centered/zero-padded like ProSDD."""
    n = len(y)
    if n <= CHUNK:
        return [(0, y)]
    out = []
    for s in range(0, n, CHUNK):
        seg = y[s:s + CHUNK]
        if len(seg) >= int(1.5 * SR):
            out.append((s, seg))
    return out


@torch.no_grad()
def run_model(model, wav4, phys, ref):
    """All model-dependent work for one 4 s chunk (isolated so it is easy to stub/test)."""
    wb = torch.tensor(wav4, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    act = torch.tensor(phys["is_active"].astype(np.float32), device=DEVICE).unsqueeze(0)
    npd = torch.tensor((~phys["is_pad"]).astype(np.float32), device=DEVICE).unsqueeze(0)
    out = model.forward_full(wb, active_mask=act, nonpad_mask=npd)
    with torch.enable_grad():
        suite = localize_prosdd_suite(model, wav4, phys["is_active"], DEVICE,
                                      win_frames=CFG["win_prosdd_frames"], stride=CFG["win_prosdd_stride"],
                                      compute_grad=False)
    return {
        "base": float(out["spoof_base"][0]), "nonpad": float(out["spoof_nonpad"][0]),
        "active": float(out["spoof_active"][0]),
        "win": np.asarray(suite["win_prosdd"]), "frame": np.asarray(suite["frame_head"]),
    }


def find_segments(v, act, thr, k=0.5, min_frames=10, gap=4, top=3):
    idx = np.where(act)[0]
    if len(idx) < 5:
        return []
    cut = max(thr, v[idx].mean() + k * v[idx].std())
    flag = np.where(act & (v > cut))[0]
    if len(flag) == 0:
        return []
    groups, cur = [], [flag[0]]
    for i in flag[1:]:
        if i - cur[-1] <= gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    segs = [(g[0], g[-1], float(v[g].mean())) for g in groups if len(g) >= min_frames]
    return sorted(segs, key=lambda s: -s[2])[:top]


# ----------------------------------------------------------------------------- main analysis
def analyze(audio_path, model_key, ref_key, thr, band):
    import librosa
    if audio_path is None:
        raise ValueError("Please upload or record an audio file.")
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    y = y[: MAX_SECONDS * SR]
    dur = len(y) / SR
    if dur < 1.0:
        raise ValueError("Audio is shorter than 1 second.")
    model, ref = get_model(model_key), load_ref(ref_key)

    chunks, T, V_win, V_frm, ACT, CID, LK = [], [], [], [], [], [], []
    for ci, (s0, seg) in enumerate(split_chunks(y)):
        wav4 = center_pad_crop(seg, CHUNK)
        left = (CHUNK - len(seg)) // 2 if len(seg) < CHUNK else 0
        phys = extract_prosody_physics(wav4, sr=SR, n_frames=NF, cov_reg=CFG["cov_reg"],
                                       active_rms_ratio=CFG["active_rms_ratio"],
                                       zero_pad_peak_eps=CFG["zero_pad_peak_eps"])
        phys["fisher_rao"] = float(fisher_rao_cov_dist(phys["cov_u"], ref["cov"]))
        res = run_model(model, wav4, phys, ref)
        t = (s0 - left) / SR + (np.arange(NF) + 0.5) * 0.02
        ok = (t >= 0) & (t <= dur) & (~phys["is_pad"])
        chunks.append({"phys": phys, "res": res, "t": t, "ok": ok, "s0": s0})
        T.append(t[ok]); V_win.append(res["win"][ok]); V_frm.append(res["frame"][ok])
        ACT.append(phys["is_active"][ok]); CID.append(np.full(ok.sum(), ci)); LK.append(np.arange(NF)[ok])
    T, V_win, V_frm, ACT = map(np.concatenate, (T, V_win, V_frm, ACT))
    CID, LK = np.concatenate(CID), np.concatenate(LK)

    w = np.array([max(c["phys"]["is_active"].sum(), 1) for c in chunks], float)
    score = {k: float(np.average([c["res"][k] for c in chunks], weights=w)) for k in ("base", "nonpad", "active")}
    s = score["active"]
    if s >= thr + band:
        verdict, color = "LIKELY FAKE", RED
    elif s <= thr - band:
        verdict, color = "LIKELY REAL", GREEN
    else:
        verdict, color = "UNCERTAIN (detector is unreliable here)", "#b08a2e"
    pseudo = 1 / (1 + math.exp(-(s - thr)))

    cues = {c: float(np.nanmean([ch["phys"][c] for ch in chunks])) for c in PHYS_COLS}
    pop = population(model_key, ref_key)

    # ---- segments (where) + window explanation (why)
    segs = find_segments(V_win, ACT, thr)
    seg_rows = []
    for a, b, mean_s in segs:
        pk = a + int(np.argmax(V_win[a:b + 1]))
        ci = CID[pk]
        m = CID[a:b + 1] == ci
        l0, l1 = LK[a:b + 1][m].min(), LK[a:b + 1][m].max() + 1
        ex = explain_flagged_window(chunks[ci]["phys"]["feat"], int(l0), int(l1), ref["cov"], ref["teo"], ref["tv"])
        notes = []
        if ex["win_teo_ratio"] == ex["win_teo_ratio"] and ex["win_teo_ratio"] < 0.9:
            notes.append("smoother excitation than the real reference")
        if ex["win_tv_ratio"] == ex["win_tv_ratio"] and ex["win_tv_ratio"] < 0.9:
            notes.append("flatter pitch movement than the real reference")
        if ex["win_fisher_rao"] == ex["win_fisher_rao"] and ex["win_fisher_rao"] > np.nanmedian(
                [fisher_rao_cov_dist(c["phys"]["cov_u"], ref["cov"]) for c in chunks]) * 1.2:
            notes.append("prosody statistics further from real speech than the rest of the clip")
        seg_rows.append({
            "start_s": round(float(T[a]), 2), "end_s": round(float(T[b]), 2),
            "mean_spoof_score": round(mean_s, 2),
            "Fisher-Rao (window)": round(ex["win_fisher_rao"], 2),
            "TEO ratio vs real": round(ex["win_teo_ratio"], 2),
            "TV ratio vs real": round(ex["win_tv_ratio"], 2),
            "why": "; ".join(notes) if notes else "no clear prosody anomaly (score driven by the neural detector)",
        })

    # ---- figures
    fig1 = fig_timeline(y, dur, chunks, T, V_win, V_frm, segs, thr)
    fig2 = fig_scores(score, thr, band, chunks)
    fig3 = fig_cues(cues, pop)

    # ---- tables
    pad = np.mean([c["phys"]["pad_frac"] for c in chunks]); pau = np.mean([c["phys"]["pause_frac"] for c in chunks])
    act_ = np.mean([c["phys"]["active_frac"] for c in chunks]); voi = np.mean([c["phys"]["voiced_frac"] for c in chunks])
    rows = [("Duration analysed (s)", round(dur, 2)), ("4 s chunks", len(chunks)),
            ("Spoof score, active-gated (higher = more fake)", round(score["active"], 3)),
            ("Spoof score, plain ProSDD", round(score["base"], 3)), ("Spoof score, non-pad", round(score["nonpad"], 3)),
            ("Decision threshold / uncertain band", f"{thr:.2f} / +-{band:.2f}"),
            ("Uncalibrated pseudo-probability fake", round(pseudo, 3)),
            ("Active speech / pause / zero-pad (%)", f"{100*act_:.0f} / {100*pau:.0f} / {100*pad:.0f}"),
            ("Voiced frames (%)", round(100 * voi, 1))]
    for c in PHYS_COLS:
        row = [CUE_LABEL[c], round(cues[c], 3)]
        if pop and c in pop:
            row.append(f"real median {pop[c]['real'][1]:.3f} | fake median {pop[c]['fake'][1]:.3f}")
        rows.append(tuple(row) if len(row) == 3 else (row[0], f"{row[1]}"))
    table = pd.DataFrame([(r[0], r[1] if len(r) == 2 else f"{r[1]}   ({r[2]})") for r in rows], columns=["Quantity", "Value"])
    seg_df = pd.DataFrame(seg_rows) if seg_rows else pd.DataFrame(
        {"info": ["No active segment exceeds the decision threshold, so nothing is flagged."]})

    near = []
    if pop:
        for c in PHYS_COLS:
            if c in pop:
                near.append("fake" if abs(cues[c] - pop[c]["fake"][1]) < abs(cues[c] - pop[c]["real"][1]) else "real")
    cue_txt = ""
    if near:
        cue_txt = (f"\n\n**Prosody cues:** {near.count('fake')} of {len(near)} cues sit closer to the typical *fake* "
                   f"median, {near.count('real')} closer to the *real* median (reference population: `{ref_key}`). "
                   "Real and fake distributions overlap heavily, so treat this as weak supporting evidence.")
    unc_txt = ("\n\n> The detector score is inside the uncertain band. In this case the prosody cues and the "
               "segment view below are the most useful extra evidence." if verdict.startswith("UNCERTAIN") else "")
    analysed = sum(min(len(seg), CHUNK) for _, seg in split_chunks(y)) / SR
    tail_txt = f" Only the first {analysed:.1f} s of {dur:.1f} s were analysed (a tail under 1.5 s is skipped)." if analysed < dur - 0.05 else ""
    md = (f"## <span style='color:{color}'>{verdict}</span>\n"
          f"Spoof score **{s:.2f}** (threshold {thr:.2f}, uncertain band +-{band:.2f}); uncalibrated pseudo-probability "
          f"of fake **{pseudo:.2f}**.{tail_txt}{cue_txt}{unc_txt}\n\n"
          f"*Research prototype. Scores depend on the model/dataset (`{model_key}`), are not calibrated to your audio "
          "domain, and are not forensic proof.*")
    return md, fig1, fig2, fig3, seg_df, table


# ----------------------------------------------------------------------------- figures
def fig_timeline(y, dur, chunks, T, V_win, V_frm, segs, thr):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.4, 1]})
    tw = np.arange(len(y)) / SR
    step = max(1, len(y) // 20000)
    ax[0].plot(tw[::step], y[::step], color="#333", lw=0.5)
    for c in chunks:
        t, p = c["t"], c["phys"]
        for k in range(NF):
            if not (0 <= t[k] <= dur):
                continue
            if p["is_pad"][k]:
                continue
            if not p["is_active"][k]:
                ax[0].axvspan(t[k] - 0.01, t[k] + 0.01, color=GREY, alpha=0.25, lw=0)
    ax[0].set_ylabel("Waveform"); ax[0].set_title("Where is it fake?  (grey = pauses, red = flagged segments)")
    ax[1].plot(T, V_win, color=RED, lw=1.8, label="WinProSDD (0.8 s windows)")
    ax[1].plot(T, V_frm, color=BLUE, lw=0.8, alpha=0.6, label="FrameHead (per frame)")
    ax[1].axhline(thr, color="k", ls="--", lw=1, label="decision threshold")
    ax[1].set_ylabel("Spoof logit"); ax[1].legend(loc="upper right", fontsize=8)
    for a, b, _ in segs:
        for x in ax[:2]:
            x.axvspan(T[a], T[b], color=RED, alpha=0.18, lw=0)
    for c in chunks:
        t, p = c["t"], c["phys"]
        f0 = p["feat"][:, 0].astype(float).copy(); f0[~p["voiced"]] = np.nan
        ok = (t >= 0) & (t <= dur)
        ax[2].plot(t[ok], f0[ok], color=GREEN, lw=1.2)
    for a, b, _ in segs:
        ax[2].axvspan(T[a], T[b], color=RED, alpha=0.18, lw=0)
    ax[2].set_ylabel("F0 (semitones\nvs median)"); ax[2].set_xlabel("Time (s)"); ax[2].set_xlim(0, dur)
    fig.tight_layout()
    return fig


def fig_scores(score, thr, band, chunks):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.2, 1, 1.2]})
    names, vals = ["Plain\nProSDD", "Non-pad", "Active\n(used)"], [score["base"], score["nonpad"], score["active"]]
    ax[0].axhspan(thr - band, thr + band, color="#e6c75a", alpha=0.3, label="uncertain band")
    ax[0].bar(names, vals, color=[GREY, GREY, RED]); ax[0].axhline(thr, color="k", ls="--", lw=1)
    ax[0].set_title("Detector score (higher = more fake)"); ax[0].legend(fontsize=8)
    pad = np.mean([c["phys"]["pad_frac"] for c in chunks]); pau = np.mean([c["phys"]["pause_frac"] for c in chunks])
    act = np.mean([c["phys"]["active_frac"] for c in chunks])
    ax[1].bar(["frames"], [act], color=GREEN, label="active"); ax[1].bar(["frames"], [pau], bottom=[act], color=GREY, label="pause")
    ax[1].bar(["frames"], [pad], bottom=[act + pau], color="#ddd", label="zero-pad"); ax[1].set_ylim(0, 1)
    ax[1].set_title("Frame composition"); ax[1].legend(fontsize=8, loc="center right")
    cs = [c["res"]["active"] for c in chunks]
    ax[2].bar(range(1, len(cs) + 1), cs, color=[RED if v > thr else GREEN for v in cs])
    ax[2].axhline(thr, color="k", ls="--", lw=1); ax[2].set_xlabel("4 s chunk"); ax[2].set_title("Score per chunk")
    fig.tight_layout()
    return fig


def fig_cues(cues, pop):
    fig, ax = plt.subplots(1, len(PHYS_COLS), figsize=(13, 3.2))
    for a, c in zip(ax, PHYS_COLS):
        if pop and c in pop:
            r, f_ = pop[c]["real"], pop[c]["fake"]
            a.barh([1], [r[2] - r[0]], left=r[0], color=GREEN, alpha=0.55, height=0.5, label="real IQR")
            a.barh([0], [f_[2] - f_[0]], left=f_[0], color=RED, alpha=0.55, height=0.5, label="fake IQR")
            a.plot([r[1]] * 2, [0.75, 1.25], color="k", lw=1); a.plot([f_[1]] * 2, [-0.25, 0.25], color="k", lw=1)
        a.axvline(cues[c], color="#1f3fff", lw=2.5, label="this clip")
        a.set_yticks([]); a.set_title(CUE_LABEL[c], fontsize=8.5)
    ax[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Why: prosody cues of this clip vs. real / fake reference populations (boxes = IQR, ticks = median)", fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- UI
def build_ui():
    import gradio as gr
    refs = sorted(Path(p).stem.replace("ref_stats_", "") for p in glob.glob(str(ROOT / "configs" / "ref_stats_*.npz")))
    with gr.Blocks(title="ProSDD-Loc: is it fake, where, and why?") as demo:
        gr.Markdown("# ProSDD-Loc: Is it fake? Where? Why?\nUpload speech (wav/flac/mp3, up to 32 s).")
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(type="filepath", label="Audio", sources=["upload", "microphone"])
                model = gr.Dropdown(list(CFG["models"].keys()), value="prosdd_asv19", label="Frozen detector")
                ref = gr.Dropdown(refs, value="inthewild" if "inthewild" in refs else refs[0],
                                  label="Real-speech reference for Fisher-Rao / population plots")
                thr = gr.Slider(-3, 3, value=0.0, step=0.1, label="Decision threshold (spoof logit)")
                band = gr.Slider(0, 3, value=1.0, step=0.1, label="Uncertain band (+-)")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
        timeline = gr.Plot(label="Where")
        with gr.Row():
            scores = gr.Plot(label="Scores")
        cues = gr.Plot(label="Why")
        seg = gr.Dataframe(label="Flagged segments and window-level explanation", wrap=True)
        tab = gr.Dataframe(label="All numbers", wrap=True)
        btn.click(analyze, [audio, model, ref, thr, band], [verdict, timeline, scores, cues, seg, tab])
    return demo


if __name__ == "__main__":
    build_ui().launch(share=os.environ.get("SHARE", "0") == "1")
