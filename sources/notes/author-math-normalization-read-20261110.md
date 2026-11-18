# Normalization expansion: source reading and visual review

- Author: math_lessons; date: 2026-11-10.
- Lesson: normalization; original eight anchors retained: scale, features, calculate, batch-coupling, affine, inference, layernorm, why-it-helps.
- Scope: expand the existing 8-section/5-question/10-frame lesson to 26 sections, 16 explained questions, 18 original-video frames, and 3 calculated diagrams.
- Source BABPWOkSbLE was already marked complete before this expansion. Newly completed video count for this unit: 0.

## Primary lecture, full reading

Official course: https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
Video: https://www.youtube.com/watch?v=BABPWOkSbLE
Title: 類神經網路訓練不起來怎麼辦（五）：批次標準化
Native file: sources/video/BABPWOkSbLE.mp4
ffprobe: 960×720, duration 1855.350 seconds, existing file has a video stream.
No repeat media download or new ASR was run.

Canonical occurrences were read from sources/catalog.json:
- ml2021-spring-block-019, Normalization Chinese lecture.
- ml2021-spring-block-021 contains normalization_v4.pdf.
- ml2022-spring-t01-r006, Sequence to sequence preparation.
- ml2023-spring-t02-r005, HW2 prerequisite video 5.
- ml2023-spring-t02-r008, HW5 Transformer prerequisite.
- genai-ml2025-fall-t01-r009, Training Tip supplement.
These occurrences retain their own course context; the lecture being explained is the 2021 source.

Existing subtitle file: sources/transcripts/BABPWOkSbLE.zh-TW.json.
The catalog records source_type=creator. All 845 cues were read:
- cues 1–280; the truncated first display was followed by a complete reread of cues 201–280;
- cues 281–560, full compact output;
- cues 561–845, full compact output.
First main caption: 70.55 seconds; last main caption: 1826.45 seconds.

The saved boundary transcripts were also read in full:
- sources/transcripts/rechecks/BABPWOkSbLE-000000-000071.json: 31 cues, 0–71.14 seconds.
- sources/transcripts/rechecks/BABPWOkSbLE-001820-001855.json: 13 cues, 1820–1854.44 seconds.
The opening explains the HW3/CNN placement of this lecture; the ending lists further normalization work, asks for questions, and announces a break. The exact final caption endpoint is recorded rather than rounded to the media endpoint.

### Lecture-specific points retained

- Feature scales change the optimization geometry; the lecture contrasts this with per-parameter learning rates.
- Feature standardization is per dimension across samples. The slide draws each sample as a column; the lesson explicitly uses one sample per row.
- Hidden features after a learned W can have new scales even when model input was standardized.
- The example diagram places BN before sigmoid. The lesson preserves that ordering and adds an explicit ReLU-order calculation.
- Means and standard deviations are part of the computation graph. Moving one input changes other outputs through both statistics.
- A full-corpus network is reduced to the current batch for practical computation.
- Gamma/beta begin at one/zero and are trainable from the first optimization step.
- The slide EMA places p on the old statistic; PyTorch momentum places m on the new statistic, so p=1−m.
- The slide discusses mu/sigma; PyTorch running_var saves a variance, whose square root is taken when used.
- The ImageNet curve is read by its equal-accuracy threshold and best score separately. BN×5 reaches 72.2% sooner; BN×30 has a higher maximum in the original paper.
- The final research discussion follows the 2015 ICS motivation and the 2018 smoothing investigation.

## Complete course PDF

- URL: https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/normalization_v4.pdf
- PDF: sources/pdf/ml2021-normalization-v4.pdf, 553203 bytes.
- Text: sources/text/ml2021-normalization-v4.json, SHA256 44d5c207c5e0e252ca61f98b2516ff83500d4a99266bee79b63a020675cb7922.
- All 14 pages were read: title; scales; feature standardization; hidden layers; common mean/scale; batch coupling; affine parameters; inference; ImageNet graph; ICS; smoothing; references; Q&A.
- Existing rendered slides remain at assets/slides/ml2021-normalization-v4/page-001.webp through page-014.webp.
- PDF images are supplemental source materials; the 18 lecture illustrations are extracted video frames.

## Original video frame review

All 22 candidates below were individually displayed and visually inspected at their available full size.
Existing candidates: 20, 60, 170, 300, 510, 615, 745, 885, 1025, 1110, 1200, 1345, 1467, 1647, 1718, 1825, 1845.
New candidates: 360, 460, 670, 817, 1285.
The first bulk image display of the five new candidates was truncated; all five were subsequently displayed again from their saved native-image tool results and individually inspected.

New extraction used the existing scripts/extract_keyframes.py helper.
- Native source is 960×720.
- The helper's 1280-wide output gives 1280×960 for these new frames; this is an upscale, not additional source detail.
- New manifest: sources/frames/BABPWOkSbLE.json (the five new extractions).
- Existing frames have five-digit names without a prefix; new frames use frame-XXXXXX.webp.

Adopted 18 frames and instructional role:

| Seconds | Filename | What was checked |
|---:|---|---|
| 170 | 00170.webp | Narrow ellipses and red descent trajectory; center/steep and shallow directions. |
| 300 | 00300.webp | Different x1/x2 ranges and the w2 perturbation; no claim that later annotations are already visible. |
| 360 | frame-000360.webp | Left narrow ellipses and right rounder contours; same-range annotation. |
| 460 | frame-000460.webp | Samples as columns, green row selecting one feature; full standardization formula. |
| 510 | 00510.webp | Per-feature normalization and mean-zero/variance-one summary, with epsilon convention explained in text. |
| 615 | 00615.webp | Three inputs through shared W1, hidden z, sigmoid and W2. |
| 670 | frame-000670.webp | Hidden-feature ranges after W1 and subsequent optimization. |
| 745 | 00745.webp | Three z values supply common mean and standard deviation; vectors are processed coordinatewise. |
| 817 | frame-000817.webp | Direct paths and common mean/standard-deviation paths feeding normalized outputs. |
| 885 | 00885.webp | A change in one z affects common statistics and other outputs. |
| 1025 | 01025.webp | Large red network box and consideration of a batch. |
| 1110 | 01110.webp | Gamma/beta after standardization; initialization ones/zeros. |
| 1285 | frame-001285.webp | Single-input testing diagram asks where the statistics come from. |
| 1345 | 01345.webp | EMA coefficient p weights old statistics, 1−p weights new; this differs in symbol placement from PyTorch. |
| 1467 | 01467.webp | Original ImageNet curves/legend, x5/x30, sigmoid, diamonds near 72.2%. |
| 1647 | 01647.webp | A→A′/B→B′/a→a′ internal-distribution illustration and research question. |
| 1718 | 01718.webp | Smoothing/error-surface conclusion. |
| 1825 | 01825.webp | Bibliography of normalization variants. |

Base directory: assets/frames/BABPWOkSbLE/.
Not adopted: opening title frames 20/60, the near-duplicate affine frame 1200, and Q&A title 1845. They remain reviewed candidates.

## Primary supplemental reading

1. Batch Normalization (2015), https://arxiv.org/html/1502.03167v3.
   Read the abstract through Section 4.2, approximately HTML lines 31–254: Algorithm 1, chain-rule derivatives, inference and variance adjustment, convolutional axes, affine folding, positive scaling, Section 4.2 training-step and accuracy comparison, and changed training settings. Appendix proof coverage is not claimed.
   Source Section 4.2 comparison: Inception 31.0M steps/72.2%; BN baseline 13.3M/72.7%; BN×5 2.1M/73.0%; BN×30 2.7M/74.8%; BN×5 sigmoid does not reach 72.2%, maximum 69.8%.

2. How Does Batch Normalization Help Optimization? (2018), https://arxiv.org/html/1805.11604v5.
   Read approximately lines 39–184, including Sections 2–3 and Section 4 setup/Theorems 4.1–4.2 discussion. Inspected noise injection, gradient changes, local loss/smoothness experiments, and the stated model conditions. Appendix proofs were not read.

3. Layer Normalization (2016), https://arxiv.org/html/1607.06450v1.
   Read approximately lines 38–103, abstract/background/Section 3: within-example hidden statistics, per-feature gain/bias, recurrent time-step setting and equal train/eval computation.

4. PyTorch 2.15 official API pages:
   - https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html : API formula, biased forward/unbiased running variance, momentum/CMA, track_running_stats and shapes.
   - https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html : trailing dimensions, per-element affine, biased variance and both modes.
   - https://docs.pytorch.org/docs/2.15/generated/torch.nn.GroupNorm.html : groups, channel divisibility, channel affine and G=1/G=C examples.

5. Installed PyTorch 2.15.0+cpu source: sources/code/math-normalization-torch-reference.py.
   SHA256 778b6652cf2534c3deafe41aa3758a28c111d083f6be65494ca677950bb28b0f.
   All 157 lines read: reset_running_stats, reset_parameters, _BatchNorm.forward, _verify_batch_size, F.batch_norm, LayerNorm.forward, GroupNorm.forward.
   This installed version explicitly rejects eps≤0 in training batch_norm. Ideal epsilon-zero examples therefore use explicit algebra, and actual training BN calls use positive epsilon. Eval folding with epsilon zero is accepted.

## Executed numerical work

- experiments/math_normalization_examples.py, 454 lines.
- Script SHA256: 7224bf1fe0fe1f1ad84f8ed236843ba3e4a25fb04d8733987c5c89ae805e958d.
- Result: experiments/output/math-normalization/results.json, 2684 formatted lines.
- Result SHA256: ebf130200c94f81ddd6b69551d401bed1775d282e0a220ac9a30bd2d4d4f6c5b.
- CPU float64, two Torch threads, seed 113.
- 18 groups, 80 checks passed; original process baa5239e18e6447e9634f4731e6a5b0c exited 0 and its output was drained.
- All groups, including the 101 raw-GD states and all 80 checks, were read in the complete compact result output.
- Includes independent manual BN forward/backward, PyTorch native BN, finite differences, complete Jacobian, CNN statistics, singleton cases, weighted microbatches/fixed-stat control, buffers, CMA, mode choices, eval folding and full state restoration, LN/GN, positive-scale SGD geometry and original-paper metric arithmetic.
- The full numerical experiment was run once.

## Calculated figures

Script: experiments/math_normalization_figures.py.
Final plot-only SHA256: 00fd35640acefddb54d60c47576386373149d3ed991ed7605069039efd565cda.
Reads saved results; it does not rerun the numerical experiment.

All three figures were individually displayed and inspected:
- assets/diagrams/math-normalization/bn-ln-axes.svg (+ PNG): exact raw/BN/LN matrices and axes; final LN cell text changed to white for contrast and the final PNG was reinspected.
- assets/diagrams/math-normalization/bn-jacobian.svg (+ PNG): complete versus fixed-stat Jacobian, with row=output and column=input, common color range and numeric labels.
- assets/diagrams/math-normalization/bn-microbatch.svg (+ PNG): outputs/targets, MSE and gamma gradient, with correct half weights for the two batches.

## Article validation and remaining integration

Three Python snippets were extracted from the article and actually executed.
368 formulas were passed through the vendored KaTeX renderer after HTML parsing.
58 local/source references were checked, including all 21 article images.
Original eight anchors and varied answer positions were checked.
Report: sources/notes/author-math-normalization-render-check.json.
Draft at validation: SHA cf98f1c8017d9bd4a3f30e758e9b89de5debe1457ff53381ef98d04655081d93.
Root completed independent text/code/result and scoped image review. Peer record: sources/notes/root-normalization-peer-20261110.md (SHA256 e0856a5f0f3291e0c3a679c715d9edb1e0dbab6660ce1c10c424f323d3c2fc2e). Root inspected all 26 sections/16 questions, the complete numerical code and 18 result groups/80 checks, the three calculated PNGs and original frames at 817/1345/1467 seconds, and primary-source Section 4.2 plus the 2018 explanation. Shared site/browser integration remains with root.

Root independently read all 26 sections, 16 questions, the complete numerical code and all 18 result groups/80 checks. Mathematical content passed. Root's primary-source check requested replacing version-dependent table numbering with the Section 4.2 training-step and accuracy comparison; the label was updated in the article and source records.

## Formal delivery

Formal lesson is ready: content/lessons/normalization.json, SHA256 e178e29596b5691b143e0c7cf498e66cb5e7ff40278ef3d9600d569091310e41. The formal render report matches this SHA and again passes 368 formulas, 58 references and all three executable article snippets. Main numerical results were reused without rerunning the 18-group experiment.
