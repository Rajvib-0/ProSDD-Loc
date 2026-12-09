# RUNBOOK — what to run, in what order, and what each file is

*Status of this package: everything in `core/`, `experiments/exp09,12`, `make_story_figures.py`, `make_tables.py`,
`scripts/extract_generic_features.py` was tested on your OLD shards (with synthetic metadata) on CPU.
Anything that needs the GPU/model or the live datasets (`exp01`, `exp02`, `backfill_metadata.py`, the dataset
streaming in `extract_generic_features.py`, `app.py` with the real checkpoint) could NOT be run in my environment —
run a tiny smoke test first (below).*

## 0. Is your repo OK?  Yes — keep it as the source of truth. Overlay this zip on top of it.

| File | Status | Note |
|---|---|---|
| `core/prosdd_model.py` | OK | frozen ProSDD wrapper. FrameHead = the utterance head applied to un-pooled frames (not trained for frames): say so in the paper |
| `core/prosody_physics.py` | OK, one weakness | `explain_flagged_window` runs on as few as 4 frames; before claiming window-level "why", require ≥ ~15 voiced frames and compare with length-matched real windows |
| `core/localizers.py` | CHANGED | removed stale "Verified 0.949 / 100%" numbers from the docstring (saved results say 0.933 / 92.4%) |
| `core/faithfulness.py`, `core/metrics.py` | OK | random-block deletion *raises* the score on average — it is not a neutral baseline |
| `core/data_loader.py` | **CHANGED (important)** | reads speaker/attack/emotion from the JSON `notes` field; safer label parsing (`"10"` no longer = real) |
| `core/fusion.py` | NEW | grouped CV, LODO, cluster-bootstrap helpers used by exp12 |
| `experiments/exp01_full_eval.py` | OK | unchanged; with the new loader its shards now carry speaker/attack/emotion |
| `experiments/exp02_splice_gt.py` | **CHANGED** | `--splice_source real` (control), `--splice_frames`, `--win_frames` sweeps |
| `experiments/exp03,05` | OK | |
| `experiments/exp04` | OK (legacy) | its "calibrated" numbers use random 5-fold CV: do **not** quote them as headline results |
| `experiments/exp06,07,08,10` | legacy | hard-coded to the original 5 pairs; exp08 CI bug fixed; **superseded by exp12** |
| `experiments/exp09` | **CHANGED** | LOAO now holds out the attack **and** 30% of speakers/sentences; runs on all model×dataset pairs that exist |
| `experiments/exp12_story_analysis.py` | **NEW — the main analysis** | grouped CV, cluster bootstrap, paired deltas, LODO, rescue, confidence strata, ablation, controls |
| `experiments/make_story_figures.py` | NEW | 14 presentation figures (`paper_assets/story/`) |
| `experiments/make_tables.py` | NEW | CSV/LaTeX tables + `results/merged/results_digest.md` (rule-based, cannot drift from data) |
| `scripts/backfill_metadata.py` | NEW | add metadata to old shards without audio/GPU (aborts on label mismatch) |
| `scripts/extract_generic_features.py` | NEW | CPU control: generic-5 / MFCC-26 features |
| `colab_runner_v2.ipynb` | NEW | the full workflow below; `colab_runner.ipynb` (v1) still works |
| `app.py` | NEW | Gradio demo (upload audio → verdict, where, why) |

## 1. Sample size: where you are and where to go

| Pair | Now | Target (publication level) |
|---|---|---|
| ASV19-model × ASVspoof 2019 LA | 71,237 (full) | done |
| ASV19-model × ASVspoof 5 | 20,000 of 138,688 | **full 138,688** |
| ASV19-model × EmoFake | 17,500 (full, only 2 speakers) | done (state the 2-speaker limit) |
| ASV19-model × In-the-Wild | 31,779 (full) | done |
| **ASV5-model** × all four | only EmoFake | **add LA, ASVspoof 5 (in-domain), In-the-Wild** — a second checkpoint is the cheapest "generality" evidence |
| splice experiments | 500 | 1,000 + real-source control + length sweeps |

Tier 1 ≈ 360k new clip evaluations ≈ **~10 GPU-hours on a T4 in total** (estimate: ~68 ms GPU + ~7 ms CPU/clip from your latency profile, plus streaming). Split across accounts as in Cell 3.
Optional Tier 2: EmoSpoof-TTS (used by the ProSDD paper; Zenodo 15557842) via `--local_manifest`.

## 2. Order of work
1. **Smoke test (10 min):** Cell 1 → Cell 3 with `--start_idx 0 --end_idx 200` on one dataset → confirm the shard has real `speaker`/`attack` values.
2. Cell 2 — check/backfill metadata of old shards.
3. Cell 3 — Tier 1 GPU shards. Cell 4 — generic features (CPU). Cell 5 — splice controls.
4. **Cell 6** — merge → `exp12` → figures → tables → read `results_digest.md`.
5. Look at the figures **before** writing anything; write only what the digest supports.

## 3. How to read the outputs
* `results/merged/results_digest.md` — counts like "fusion significantly better on 3/8 pairs". Use these sentences.
* `paper_assets/story/fig*.png|pdf` — see `PRESENTATION_STORY.md` for the order and what to say.
* `paper_assets/tables/*.csv|.tex` — numbers with 95% CIs.
* A pair with CV grouping **`none`** has no metadata → optimistic numbers; fix before quoting.

## 4. Things that are still open (be upfront with your supervisor)
* Localization is validated on **synthetic splices only**. A real partial-spoof set (e.g. PartialSpoof) + a trained baseline is needed for a localization claim.
* Detector thresholds in exp12 use each dataset's **own EER threshold** (an oracle); the demo app uses a fixed slider. Calibrate on a held-out set for a real deployment claim.
* The cues' direction is dataset-dependent (see fig03/fig08): present it as a finding, not a bug.
* EmoFake has only 2 speakers; ASVspoof 2019 LA has no attack IDs in the HF metadata (join the official protocol file if you want per-attack LA).
