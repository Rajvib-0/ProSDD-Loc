# ProSDD-Loc: Complementary Physical Prosody Evidence and Localization on top of a Frozen ProSDD Detector

> **v2 note.** The research question is now: *can interpretable physical prosody descriptors provide complementary forensic
> evidence to a frozen neural speech-deepfake detector, particularly when its predictions are unreliable?*
> Start with `RUNBOOK.md` (what to run), `PRESENTATION_STORY.md` (how to present it) and `colab_runner_v2.ipynb`.
> Claims below that mention "improves AUROC" or "validated" were written before grouped-CV / zero-shot / control experiments;
> trust `results/merged/results_digest.md` instead.

**ProSDD-Loc** extends frozen **ProSDD** (`wav2vec2-xls-r-300m`, Mahapatra et al., 2026) from a black-box utterance-level detector into an interpretable, localized speech deepfake forensics framework—answering **"Is it fake?"**, **"What part?"**, and **"Why?"** with **zero backbone retraining**.

## Core Contributions (Locked Design)
1. **Temporal Shortcut Audit & Active-Speech Gating:** Exposes that ProSDD assigns systematically higher spoof logits to zero-padding and internal pauses than active speech; gating pooling strictly to active speech improves AUROC across both cross-domain (`ASVspoof 5`) and expressive (`EmoFake`) benchmarks without changing a single weight.
2. **5-Cue Physical Prosody Calibration ("Why?"):** Combines Active-Speech ProSDD with 5 length- and speaker-normalized signal-processing/geometric cues (**Norm-TV**, **Norm-QV**, **DFA $\alpha$**, **Fisher-Rao SPD Covariance Geodesic Distance**, and **Discrete Teager Energy Operator Roughness**) using just 6 calibrated parameters—capturing the **over-smoothing + manifold decoupling** signature of expressive fakes.
3. **Two-Tier ProSDD-Native Localization ("What part?"):**
   - **Fast Tier (`FrameHead`, 0 ms overhead):** Frame-level head logits inside the single forward pass.
   - **High-Precision Tier (`WinProSDD`):** Overlapping `0.8 s` (`40`-frame) sliding-window inference on pre-encoder CNN latents without zero-padding, validated via **Ground-Truth Active-Speech Splices** and **Matched Contiguous-Block Deletion Faithfulness**.

---

## Multi-Account Colab Workflow (48-Hour Full-Scale Execution)

### Step 0 — Run Once (Account 1): Fit Shared Real-Speech Reference Manifold
Generates the tiny (~2 KB) frozen real-speech SPD covariance reference so every shard across all 5–6 Colab accounts computes exact, leakage-free Fisher-Rao distances:
```bash
python scripts/fit_reference.py --dataset emofake --num_real 300
python scripts/fit_reference.py --dataset asv19_la --num_real 300
python scripts/fit_reference.py --dataset inthewild --num_real 300
python scripts/fit_reference.py --dataset asv5 --num_real 300
```
Commit `configs/ref_stats_*.npz` to your repo before launching parallel accounts.

### Step 1 — Sharded Full-Dataset Evaluation (Accounts 1–5)
Every shard writes a unique `.parquet` file to `results/shards/`, checkpoints every 2,000 clips (`--resume` safe), and pushes cleanly to the `runs` branch with `--git_push`:

```bash
# Account 1: Full EmoFake EN Test (17,500 clips) — both ASV19 & ASV5 (cross-attack) models
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset emofake --start_idx 0 --end_idx 17500 --resume --git_push
python experiments/exp01_full_eval.py --model prosdd_asv5  --dataset emofake --start_idx 0 --end_idx 17500 --resume --git_push

# Account 2: Full In-the-Wild (31,779 clips)
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset inthewild --start_idx 0 --end_idx 31779 --resume --git_push

# Account 3 & 4: Full ASVspoof 2019 LA Eval (71,237 clips, sharded in halves)
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset asv19_la --start_idx 0     --end_idx 36000 --resume --git_push
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset asv19_la --start_idx 36000 --end_idx 71237 --resume --git_push

# Account 5: ASVspoof 5 Cross-Domain Slice (20,000 clips)
python experiments/exp01_full_eval.py --model prosdd_asv19 --dataset asv5 --start_idx 0 --end_idx 20000 --resume --git_push
```

### Step 2 — Localization Proof, Faithfulness & Latency (Account 6)
```bash
python experiments/exp02_splice_gt.py      --model prosdd_asv19 --dataset emofake --num_splices 500 --git_push
python experiments/exp03_faithfulness.py   --model prosdd_asv19 --dataset emofake --num_fakes 500   --git_push
python experiments/exp05_latency_profile.py --model prosdd_asv19 --num_clips 100
```

### Step 3 — Merge Shards, Run Statistical Audit & Build 300 DPI Paper Figures + LaTeX Tables
```bash
python scripts/merge_shards.py --input_dir results/shards --out_dir results/merged
python experiments/exp04_cue_and_calibration.py --merged_dir results/merged
python experiments/make_paper_figures.py --merged_dir results/merged --out_dir paper_assets
```

## Datasets & Pretrained Weights
Raw audio and model weights are not hosted in this repository; scripts stream official partitions directly from `SpeechAntiSpoofingBenchmarks` on Hugging Face (`EmoFake_test`, `ASVspoof2019_LA`, `ASVspoof5`, `InTheWild`) and download ProSDD weights from the official `ProSDD/codes` release. For local corpora such as `EmoSpoof-TTS` (Zenodo `15557842`), pass `--local_manifest path/to/manifest.csv`.
