# PRESENTATION STORY — how to show your supervisor how the work moved and what you learned

**One-sentence message:** *"A frozen prosody-aware detector (ProSDD) leaves independent, interpretable physical evidence on
the table; that evidence is most useful where the detector is unsure — but it is modest, dataset-dependent and does not
transfer zero-shot, so we report it as a reliability-aware add-on, not a new detector."*

Run `exp12_story_analysis.py` → `make_story_figures.py` → `make_tables.py` first. "So far" numbers below are
**preliminary (earlier, smaller runs)**; replace them with `results/merged/results_digest.md`. If a figure contradicts the
"if it holds" text, use the "if not" text — that *is* the finding.

| # | Slide (question) | Figure | How we came to know it / what we did | If it holds → say | If not → say |
|---|---|---|---|---|---|
| 1 | What are we building? | `fig00_pipeline` | Frozen ProSDD (not ours) + WinProSDD localizer + 5 physical cues | "Three questions: is it fake, where, why — detector stays frozen." | — |
| 2 | Is our baseline faithful? | `fig01_reproduction` | Re-ran frozen ProSDD on full benchmarks; compared with the published table (RawNet2, AASIST, XLSR-SLS shown as hatched context) | "We reproduce the published EERs (so far: 0.41 vs 0.42; 16.07 vs 16.14; 3.69 vs 3.70; 25.18 vs 25.06), so every later change is measured against a faithful base." | investigate preprocessing before anything else |
| 3 | Where does the detector fail? | `fig02_score_distributions`, `fig09` panel A | Score histograms + error rate by confidence bin | "Errors concentrate in the least-confident region." | — |
| 4 | Does it have a padding shortcut? | `fig13_shortcut`, `fig07` rows 1–2 | Per-frame logits on zero-pad / pause / active; padding-only classifier; gated pooling | "Only zero-padding shifts frame logits; gating gives a small gain on some datasets." (so far: mixed — LA worse, ITW/EmoFake better) | "Gating is not a general improvement" |
| 5 | What does fake speech look like physically? | `fig03_cue_effects`, `fig04_cue_distributions`, existing `speech_fig10/9/6/3` | Five cues from Praat F0 + energy + Teager energy; effect sizes with CIs; real-vs-fake spectrogram/F0/TEO example | "Small-to-medium, consistent in direction for some cues (fakes smoother)." | "Direction flips by dataset — cue meaning is domain-dependent" |
| 6 | Is it new information? | `fig05_orthogonality` | Within-class Spearman ρ between each cue and the detector logit | "|ρ| ≤ ~0.3 everywhere: the cues are close to orthogonal to a detector that was itself trained with prosody." | — |
| 7 | **Do cues help when the detector is wrong?** | `fig08_rescue`, `fig10_error_slice` | Among the detector's own errors, can cues separate missed fakes from false alarms? In-domain (grouped CV) and zero-shot (LODO) | "Above chance on most pairs in-domain (so far 0.5–0.75)." | "Zero-shot flips on In-the-Wild (so far 0.37)" |
| 8 | **…and especially when it is unsure?** | **`fig09_confidence_strata`** | Same analysis stratified by detector confidence | "Cue AUROC stays above chance in the least-confident bin and fusion adds most there." | "No stratum effect → drop the 'particularly when unreliable' claim" |
| 9 | Is it just 'any extra features'? | `fig06_detection_ladder`, `fig07_delta_forest`, `fig08` (gold/brown bars) | Generic-5 and MFCC-26 controls fused the same way | "Physical cues beat same-size generic features." | "No better than generic → this is an analysis paper, not a physical-evidence paper" |
| 10 | What does fusion buy, honestly? | `fig06`, `fig07` | EER with 95% cluster-bootstrap CIs; grouped CV vs zero-shot LODO | "Gains of ~0.5–1.5 pp on expressive/in-the-wild data; none on clean LA." | "Not significant after grouped CV" |
| 11 | Which cues/attacks/emotions? | `fig11_ablation`, `fig12_attack_emotion` | Drop-one/add-one; per-attack EER; per-emotion false positives | name the cues that carry the gain; name where it fails (so far ASVspoof 5 LOAO, 'Sad') | — |
| 12 | Where is the suspicious part? | existing `fig3_splice_localization`, `fig4_splice_case_study`, `speech_fig4`, + new exp02 control results | WinProSDD vs FrameHead vs baselines on synthetic splices; **real-into-real control**; length sweeps | "Localization beats baselines and survives the control." | "Control scores high → it detects boundaries, not fakeness; keep localization as future work" |
| 13 | Demo | `app.py` | upload → verdict / segments / cues | live demo | — |
| 14 | Limits + next steps | `RUNBOOK.md` §4 | — | synthetic splices only; EmoFake 2 speakers; oracle thresholds | — |

## The chronology to narrate ("how I came to know things")
1. Reproduced the frozen detector → trust the baseline (slide 2).
2. Looked at where it fails → errors cluster at low confidence (slide 3).
3. Audited a possible padding shortcut → real but small (slide 4).
4. Measured physical cues → modest, partly dataset-dependent (slide 5).
5. Checked they are not redundant with the detector → orthogonal (slide 6).
6. Asked the sharper question — do they help *where the detector fails*? (slides 7–8).
7. Stress-tested with grouped CV, zero-shot transfer and generic-feature controls (slides 9–10) — this is where the early optimistic fusion numbers shrank; say so.
8. Localization checked with synthetic splices plus a control (slide 12).

Reuse the existing spectrogram / TEO-phase / formula-diagnostic figures (`make_speech_figures.py`, `make_real_vs_fake_story.py`,
`make_nonlinear_quality_figs.py`, `make_formula_diagnostics.py`) for the qualitative "real vs fake" slides.
