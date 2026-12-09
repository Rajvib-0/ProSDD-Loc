# ProSDD-Loc: Complementary Prosody Evidence and Localization on a Frozen ProSDD Detector

Interpretable forensics on top of a **frozen** speech-deepfake detector. ProSDD-Loc wraps ProSDD (`wav2vec2-xls-r-300m`, Mahapatra et al., 2026) and asks three questions about an utterance, **Is it fake? Which part? Why?**, without retraining a single backbone weight. The central research question is whether interpretable physical prosody descriptors give *complementary* evidence to a neural detector, especially when the detector is unreliable.

We evaluate on **511,532 clip-level decisions** (2 ProSDD checkpoints x 4 benchmarks) with grouped cross-validation, zero-shot transfer, generic-feature controls, and cluster-bootstrap confidence intervals. The honest result: the evidence is **modest, dataset-dependent, and does not transfer zero-shot**, so ProSDD-Loc is a reliability-aware add-on, not a new detector.

<img src="paper_assets/story/fig00_pipeline.png" width="760" alt="ProSDD-Loc pipeline: frozen detector, WinProSDD/FrameHead localization, five physical prosody cues">

## What it does

| Question | Component | How |
| ----- | ----- | ----- |
| **Is it fake?** | Frozen ProSDD + **active-speech gating** | Pool only active-speech frames instead of the whole 4 s crop (zero-padding is excluded). No weights change. |
| **Which part?** | **WinProSDD** (precise) and **FrameHead** (free) | WinProSDD re-scores overlapping 0.8 s windows (0.2 s stride) on pre-encoder CNN latents, with no zero-padding. FrameHead applies the utterance head to every un-pooled frame inside the single forward pass (0 ms overhead). |
| **Why?** | **Five physical prosody cues** + logistic fusion | Praat F0, energy and Teager energy give five length-normalized cues, fused with the active-speech logit by a logistic regression (`C = 0.5`). |

The five cues:

1. **Norm-TV**: mean absolute pitch change over voiced transitions (smoothness).
2. **Norm-QV**: mean squared pitch change over voiced transitions.
3. **DFA alpha**: detrended-fluctuation scaling exponent of voiced semitone F0.
4. **Fisher-Rao distance**: affine-invariant geodesic distance between the utterance's 6x6 prosody covariance and a real-speech reference covariance.
5. **TEO roughness**: standard deviation of the Discrete Teager Energy Operator velocity.

## Results

All numbers come from `results/merged/` (`results_digest.md`, `summary_story.json`). Cross-validation is grouped by **speaker** (by **sentence** for EmoFake). Confidence intervals are 95% cluster bootstrap. EER is in %. "Base" is the published full-length pooling and "Active" is gated pooling.

### 1. The baseline is faithful

| Dataset | Checkpoint | Ours | Published | n |
| ----- | ----- | ----- | ----- | ----- |
| ASVspoof 2019 LA | ASV19 | 0.38 | 0.42 | 70,145 |
| ASVspoof 5 | ASV19 | 16.16 | 16.14 | 138,254 |
| EmoFake | ASV19 | 3.61 | 3.70 | 17,120 |
| ASVspoof 2019 LA | ASV5 | 18.76 | 19.04 | 70,181 |
| ASVspoof 5 | ASV5 | 7.24 | 7.38 | 138,250 |
| EmoFake | ASV5 | 25.15 | 25.06 | 17,120 |

`n` is the number of clips analysed after removing the 300 reference clips and clips with undefined cues. In-the-Wild has no published number to compare against (ASV19: 14.43, ASV5: 5.69).

### 2. Detection: what gating and fusion actually buy

`Fusion` is the in-domain grouped-CV logistic fusion. `LODO` trains the fusion on the *other* datasets and scores the held-out one (zero-shot). Deltas are paired EER differences vs Active (negative is better); **\*** means the 95% CI excludes 0.

| Dataset | Ckpt | Base | Active | Fusion | Fusion vs Active | Zero-shot LODO vs Active |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| ASVspoof 2019 LA | ASV19 | 0.38 | 0.55 | 0.35 | -0.20 [-0.34, +0.02] | +0.50 **\*** (worse) |
| ASVspoof 5 | ASV19 | 16.16 | 16.15 | 15.59 | **-0.56 [-1.15, -0.04] \*** | +0.24 |
| EmoFake | ASV19 | 3.61 | 3.10 | 2.13 | **-0.97 [-1.16, -0.69] \*** | **-0.87 [-1.07, -0.64] \*** |
| In-the-Wild | ASV19 | 14.43 | 13.44 | 13.49 | +0.05 [-0.58, +0.71] | +0.59 |
| ASVspoof 2019 LA | ASV5 | 18.76 | 18.32 | 17.67 | -0.65 [-0.79, +0.60] | +0.86 **\*** (worse) |
| ASVspoof 5 | ASV5 | 7.24 | 7.29 | 7.25 | -0.04 [-0.30, +0.51] | +0.57 **\*** (worse) |
| EmoFake | ASV5 | 25.15 | 24.69 | 21.92 | **-2.77 [-3.51, -2.09] \*** | +1.13 **\*** (worse) |
| In-the-Wild | ASV5 | 5.69 | 5.89 | 5.45 | -0.44 [-1.25, +0.49] | +1.06 **\*** (worse) |

<img src="paper_assets/story/fig07_delta_forest.png" width="520" alt="Paired change in EER with 95% cluster-bootstrap CI for every comparison and pair">

Key findings:

* **Fusion helps in 3 of 8 pairs, hurts in none.** The significant gains are 0.5 to 1 pp EER for the ASV19 checkpoint and 2.8 pp for the ASV5 checkpoint on EmoFake. There is no gain on ASVspoof 2019 LA, which is saturated (AUROC 0.9998).

* **No zero-shot transfer.** Cues fitted on other datasets are better on 1/8 pairs, worse on 5/8 and not significant on 2/8. The fusion gains above are supervised, in-domain gains.

* **Physical cues are not special.** Against size-matched generic-5 features, physical fusion is better on 1/8 pairs and worse on 2/8. Against MFCC-26 it is better on 1/8 and worse on 4/8. On EmoFake, MFCC-26 alone reaches 9.9% EER, and fused with the ASV5 checkpoint it reaches 3.65% vs 21.9% for physical fusion. EmoFake has only 2 speakers and 5 attacks, so easily learned dataset artifacts are a plausible explanation.

* **Active-speech gating is a small, mixed gain.** It is significantly better on 4/8 pairs (0.45 to 1.0 pp EER), worse on 1/8 (ASV19 on LA) and not significant on 3/8. It has no effect on ASVspoof 5.

* **The padding shortcut is checkpoint-specific.** On fake clips the ASV19 checkpoint scores zero-padded frames as more spoof-like than active speech in all four datasets (+0.42 to +1.19 logits). The ASV5 checkpoint flips sign in three of four (-0.55 LA, -0.47 EmoFake, -3.60 In-the-Wild). Internal pauses score like active speech.

* **Padding fraction is itself a dataset confound.** It separates real from fake with AUROC 0.63 on LA (fakes have more padding), 0.53 on ASVspoof 5, 0.47 on EmoFake and 0.41 on In-the-Wild (real clips have more padding).

* **Fusion trades errors, it does not remove them.** On ASVspoof 5 it hurts attacks the detector already handles well (for example A20 3.1% to 7.3% EER). On EmoFake (ASV19 checkpoint) it cuts false alarms on real *Surprise* speech from 10.9% to 3.1%, but raises them on real *Sad* speech from 0.8% to 3.4%.

### 3. When is the detector unreliable?

Among the detector's **own errors** (at each dataset's EER threshold), the cue score separates missed fakes from false alarms above chance in 5/8 pairs in-domain (for example 0.81 AUROC on LA, 0.73 on EmoFake). Zero-shot it is above chance in 4/8 and **below chance** in 2/8 (ASV5 checkpoint on EmoFake and In-the-Wild), so the direction of the evidence flips with the domain.

The "especially when the detector is unsure" claim is only weakly supported. Cue AUROC is roughly flat across confidence bins for most pairs, generic features often match or beat the cues in the least-confident bin, and fusion improves on the detector there mainly because it is trained in-domain. We report it as a finding, not as a headline.

### 4. What the cues look like

Cohen's d (fake minus real) per dataset. A positive d means the cue is larger for fakes.

| Cue | LA | ASVspoof 5 | EmoFake | In-the-Wild |
| ----- | ----- | ----- | ----- | ----- |
| Norm-TV | -0.47 | -0.11 | -0.28 | -0.03 |
| Norm-QV | -0.35 | 0.00 | -0.10 | +0.07 |
| DFA alpha | 0.00 | -0.20 | -0.31 | -0.15 |
| Fisher-Rao | +0.46 | +0.29 | +0.55 | -0.18 |
| TEO roughness | +0.23 | -0.02 | -0.31 | +0.42 |

* **Small to medium effects, and the sign changes by dataset** (TEO roughness is +0.42 on In-the-Wild and -0.31 on EmoFake). Treat cue direction as a dataset-dependent finding, not a universal fake signature.
* **Fisher-Rao is the most consistent cue** (positive in three of four datasets), and **Norm-TV carries most of the EmoFake gain** (dropping it costs +0.38 pp, ASV19 checkpoint).
* **Cues are nearly independent of the detector** (max within-class |Spearman rho| 0.52, median 0.12), but Norm-TV and Norm-QV are strongly correlated (rho of about 0.84 to 0.94).
* **Cues alone are weak detectors**: 35 to 45% EER (best AUROC 0.71, on EmoFake).

### 5. Localization

Synthetic ground truth on EmoFake: a 0.8 s active-speech fake segment is cross-faded into a real utterance (983 splices). The **control** splices a segment from *another real utterance* (976 splices); if localization stays high there, the model is finding boundaries, not fakeness.

| Localizer | AUROC | Hit | IoU | Control AUROC | Control Hit | Control IoU |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Real-prosody GRU (baseline) | 0.531 | 0.453 | 0.180 | 0.543 | 0.465 | 0.192 |
| CNN-Grad | 0.767 | 0.801 | 0.330 | 0.582 | 0.611 | 0.214 |
| FrameHead | 0.890 | **0.926** | 0.448 | 0.591 | 0.742 | 0.252 |
| **WinProSDD** | **0.934** | 0.925 | **0.557** | 0.624 | 0.413 | 0.269 |

* **ProSDD-native localizers beat the prosody-only GRU**, which is near chance.
* **The control passes for WinProSDD**: its hit rate falls to chance level (0.41). FrameHead still "hits" 74% in the control, so use AUROC and IoU rather than hit rate to judge it.
* **Splice length matters**: with a 20-frame (0.4 s) splice and a 40-frame window, WinProSDD's hit rate drops to 0.74 while FrameHead holds at 0.92.

**Faithfulness** (455 fake clips, matched 0.6 s contiguous-block deletion): deleting the block a localizer ranks highest lowers the spoof score more than deleting a random or the lowest-ranked block. Gap (top minus random): WinProSDD 0.46, CNN-Grad 0.44, FrameHead 0.30, GRU 0.20. In absolute terms the effect is small (mean base logit 3.90, top-block deletion lowers it by 0.20), because EmoFake fakes are synthetic end to end and the evidence is spread across the whole utterance. Random deletion raises the score by about 0.25 on average, so it is not a neutral baseline.

### 6. Cost (Tesla T4)

| Component | Time per clip |
| ----- | ----- |
| Frozen ProSDD + active gating + FrameHead | 68.5 ms (GPU) |
| 5 physical cues | 6.6 ms (CPU) |
| WinProSDD localization | 165.2 ms (GPU) |

Frozen backbone: 315,964,546 parameters. The fusion adds six input weights plus an intercept.

## Installation

Results and shards live on the **`runs`** branch.

```
git clone -b runs https://github.com/Rajvib-0/ProSDD-Loc.git
cd ProSDD-Loc
pip install -r requirements.txt
pip install gradio          # only needed for the demo app
```

Notes:

* **GPU** is needed for the detector and localizers (benchmarks ran on a Colab Tesla T4). The cue extraction, fusion analysis, figures and tables run on **CPU**.
* **Checkpoints** (`prosdd_asv19.pt`, `prosdd_asv5.pt`) are downloaded automatically on first use into `checkpoints/` from the official ProSDD release (`gdown` / Hugging Face metadata). If the download fails, fetch them from ProSDD's Drive folder and pass `--ckpt_path`.
* `praat-parselmouth` provides the Praat pitch tracker used by the cues.

## Data

Raw audio and weights are not stored in this repo. Scripts stream the official partitions from the Hugging Face `SpeechAntiSpoofingBenchmarks` organisation.

| `--dataset` | Source | Clips | Domain |
| ----- | ----- | ----- | ----- |
| `emofake` | `SpeechAntiSpoofingBenchmarks/EmoFake_test` | 17,500 | Expressive voice conversion |
| `asv19_la` | `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` | 71,237 | Standard TTS and VC |
| `asv5` | `SpeechAntiSpoofingBenchmarks/ASVspoof5` | 138,688 | Crowdsourced and codec |
| `inthewild` | `SpeechAntiSpoofingBenchmarks/InTheWild` | 31,779 | In-the-wild expressive |
| `emospoof_tts` | Zenodo `15557842` | about 36,000 | Expressive TTS (use `--local_manifest`) |

## Quick start

```
# Interactive demo: upload audio -> verdict, where, why
python app.py                 # SHARE=1 python app.py for a public link (e.g. in Colab)

# Smoke test: score the first 200 EmoFake clips with the ASV19 checkpoint
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset emofake \
    --start_idx 0 --end_idx 200 --resume
```

The shard is written to `results/shards/`. The demo is a research prototype: scores are uncalibrated and cue evidence is modest, so treat it as supporting evidence, not forensic proof.

## Reproducing the results

The full workflow is also available as a Colab notebook: `colab_runner_v2.ipynb`. Every GPU job is resumable (`--resume`) and can push its shard to the `runs` branch (`--git_push`).

```
# Step 0: shared real-speech reference for Fisher-Rao (tiny; already committed in configs/)
python scripts/fit_reference.py --dataset emofake --num_real 300

# Step 1: sharded evaluation, both checkpoints x all four datasets (GPU)
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset asv5 \
    --start_idx 0 --end_idx 20000 --resume --git_push
# ...repeat with disjoint --start_idx/--end_idx ranges, --model prosdd_asv5, and the other datasets

# Step 2: generic-feature controls (CPU): generic-5 and MFCC-26
python scripts/extract_generic_features.py --dataset emofake --start_idx 0 --end_idx 17500

# Step 3: localization experiments (GPU)
python experiments/exp02_splice_gt.py    --model prosdd_asv19 --dataset emofake --num_splices 1000
python experiments/exp02_splice_gt.py    --model prosdd_asv19 --dataset emofake --num_splices 1000 --splice_source real
python experiments/exp03_faithfulness.py --model prosdd_asv19 --dataset emofake --num_fakes 500
python experiments/exp05_latency_profile.py --model prosdd_asv19 --num_clips 100

# Step 4: merge shards, run the main analysis, build figures and tables (CPU)
python scripts/merge_shards.py --input_dir results/shards --out_dir results/merged
python experiments/exp09_attack_and_emotion.py
python experiments/exp12_story_analysis.py --n_boot 200
python experiments/make_story_figures.py
python experiments/make_tables.py
```

Then read `results/merged/results_digest.md` and look at the figures **before** writing any claim. A pair whose CV grouping is reported as `none` has no metadata and gives optimistic numbers.

| Experiment | Script | Output |
| ----- | ----- | ----- |
| Full-dataset evaluation | `experiments/exp01_full_eval.py` | `results/shards/*.parquet` |
| Splice localization (and real-source control, length sweeps) | `experiments/exp02_splice_gt.py` | `results/merged/exp02_*` |
| Matched-block faithfulness | `experiments/exp03_faithfulness.py` | `results/merged/exp03_*` |
| Latency profile | `experiments/exp05_latency_profile.py` | `results/merged/exp05_latency.json` |
| Per-attack and per-emotion breakdown | `experiments/exp09_attack_and_emotion.py` | `summary_exp09_attack_emotion.json` |
| **Main analysis** (grouped CV, LODO, rescue, strata, ablation, controls) | `experiments/exp12_story_analysis.py` | `summary_story.json` |
| Figures and tables | `experiments/make_story_figures.py`, `make_tables.py` | `paper_assets/` |

`exp04`, `exp06`, `exp07`, `exp08` and `exp10` are legacy scripts superseded by `exp12`. Do not quote their random-CV numbers as headline results.

## Default settings

All defaults are in `configs/config.yaml`.

| Setting | Value |
| ----- | ----- |
| Input | 4.0 s centered crop or zero-pad at 16 kHz (exact ProSDD preprocessing), 200 frames of 20 ms |
| Active-speech threshold | frame RMS > 5% of the utterance's peak frame RMS |
| Zero-pad detector | frame peak < `1e-7` |
| WinProSDD | 40-frame window (0.8 s), stride 10 frames (0.2 s) |
| Faithfulness block | 30 frames (0.6 s) |
| Splice length | 40 frames (0.8 s) |
| Covariance regularization | `1e-3` (Fisher-Rao, 6x6 SPD) |
| Fusion | logistic regression, `C = 0.5`, standardized inputs |
| Cross-validation | 5-fold `StratifiedGroupKFold` (speaker or sentence groups) |
| Bootstrap | 200 cluster-bootstrap draws, subsampled to at most 30,000 clips |
| Random seed | `42` |

## Metrics and protocol

* **Detection:** EER and AUROC with paired cluster-bootstrap deltas (95% CI and two-sided p).
* **Transfer:** leave-one-dataset-out (LODO) fusion trained on the other datasets of the same checkpoint, with Fisher-Rao excluded because its reference is dataset-specific.
* **Complementarity:** within-class Spearman correlation between each cue and the detector logit; AUROC of the cues on the detector's own errors; AUROC stratified by detector confidence.
* **Controls:** generic-5 (spectral centroid, flatness, flux, high-frequency ratio, zero-crossing rate) and MFCC-26 (13 means + 13 standard deviations) fused the same way.
* **Localization:** AUROC, hit rate and IoU against ground-truth splice masks, plus matched contiguous-block deletion faithfulness.

## Repository layout

```
ProSDD-Loc/
├── app.py                   # Gradio demo: verdict, where, why
├── colab_runner_v2.ipynb    # full multi-account Colab workflow (v1 notebook also works)
├── RUNBOOK.md               # what to run, in what order, and what each file is
├── PRESENTATION_STORY.md    # slide-by-slide narrative of the analysis
├── configs/                 # config.yaml + frozen real-speech reference stats (ref_stats_*.npz)
├── core/                    # frozen-model wrapper, prosody physics, localizers, faithfulness, fusion, metrics, data loader
├── experiments/             # exp01-exp12 analyses, figure and table scripts
├── scripts/                 # fit_reference, merge_shards, generic features, metadata backfill, git sync
├── results/                 # shards/, merged/ (summaries, digest, scores), generic/ (control features)
└── paper_assets/            # figures (story/), tables (tables/ as CSV and LaTeX)
```

## Limitations

* **Localization is validated on synthetic splices only.** A real partial-spoof set (for example PartialSpoof) and a trained baseline are needed before claiming localization on real data. `FrameHead` applies the utterance head to un-pooled frames; it was not trained for frame-level output.
* **Fusion gains are in-domain and supervised.** They do not transfer zero-shot, and a generic MFCC-26 baseline matches or beats them on several pairs.
* **Thresholds are oracle.** Error and confidence analyses use each dataset's own EER threshold. A held-out calibration set is needed for a deployment claim.
* **EmoFake has only 2 speakers.** ASVspoof 2019 LA has no attack IDs in the Hugging Face metadata, so per-attack LA results require the official protocol file.
* **Window-level "why" is weak on short windows.** `explain_flagged_window` can run on as few as 4 frames; require roughly 15 or more voiced frames and compare against length-matched real windows before claiming it.
* **Bootstrap CIs on the largest datasets are slightly off-center**, because point estimates use all clips while bootstrap draws use a subsample of at most 30,000.
* **Ethics.** The tool is intended as supporting evidence for audio forensics and research, not as proof. Scores are uncalibrated and the cues are dataset-dependent, so it should not be used as the sole basis for accusing anyone of fabricating audio.

## Citation and acknowledgements

Research project at DAU, Gandhinagar.

```
@misc{bujad2026prosddloc,
  title  = {ProSDD-Loc: Complementary Prosody Evidence and Localization on a Frozen ProSDD Detector},
  author = {Rajvi Bujad},
  year   = {2026},
  note   = {Code: https://github.com/Rajvib-0/ProSDD-Loc}
}
```

Built on ProSDD (Mahapatra et al., 2026), `wav2vec2-xls-r-300m`, Praat via `praat-parselmouth`, and the `SpeechAntiSpoofingBenchmarks` collection (EmoFake, ASVspoof 2019 LA, ASVspoof 5, In-the-Wild).
