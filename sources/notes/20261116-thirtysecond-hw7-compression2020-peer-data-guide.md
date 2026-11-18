# HW7 compression 2020: numerical peer entry points

Lesson: `network-compression-hw7-2020`. Author base: `20261116-thirtysecond-hw7-compression2020`.

## Runtime and data

- Primary model/training: `experiments/hw7_compression2020.py`
- Matched Q4 and narrow CE/KD: `experiments/hw7_compression2020_followup.py`
- Optimizer/BN and numerical mechanisms: `experiments/hw7_compression2020_mechanisms.py`
- Real serialization and reload: `experiments/hw7_compression2020_codec.py`
- Python: `.qa/torch-env/Scripts/python.exe`, Torch 2.15.0+cpu, float32, one Torch thread per process.
- Output root: `experiments/output/hw7-compression-2020/`
- `protocol.json` contains all image names, split selections and preprocessing. `data.npz` contains train/validation labels and dev/test indices.
- Inputs: `sources/data/ml2020-hw7/experiment-inputs/train-uint8.npy` (550×3×256×256), `validation-uint8.npy` (3430×3×256×256). Convert selected uint8 arrays to float32 and divide by 255.
- 550 balanced training examples, 220 balanced dev, 550 other balanced held-out examples. Original raw archive: saved 2022 course Food-11, clearly attributed in protocol. It has 9866/3430/3347 files; 2020 original archive is unavailable.
- Crop coordinates are the fully read torchvision v0.6.0 center_crop definition, implemented using PIL. No random augmentation in this short paired experiment.
- The original supplied student is `sources/data/ml2020-hw7/student-original.bin` (1047430 bytes). `original-state.npz` is the same saved state as NumPy arrays.
- `original-validation.npz/.json`: full validation logits, 2789/3430 correct, 81.311953%. `original-gamma.json`: all eight gamma vectors strictly positive.

## Actual model and physical transfer

`StudentNet` exactly matches original Architecture Colab cell 4. The original and new implementations have forward difference 0. The explicit transfer matches the original `network_slimming` state dictionary at widths 1/.95/.5/.1/.05/.02, difference 0; see `original-code-equivalence.json`.

Bandwidth starts [16,32,64,128,256,256,256,256]. Only indices 3 through 6 are truncated after multiplying width. Final output 256 is fixed. Conv biases are enabled. Blocks use DW → BN → ReLU6 → PW, no BN/activation after PW. Max pooling follows blocks 0–3 only.

Pruning sorts signed gamma from BN blocks 1–7. The original selected_idx[0] is unused. Block0 output channels follow index1; each subsequent depthwise/BN follows its own index; PW rows follow the next index and columns the current one. Last PW outputs and classifier stay intact. A full-width hidden-channel permutation has maximum float32 logit difference about 5.01e-6; labels match.

## Training runs (currently being produced once)

Six progressive paths: seeds 17/29/43 × retention .95/.90, five physical stages each, two epochs each. 30 stage models ×36 AdamW updates =1080. Each stage starts from the preceding stage's FINAL epoch, as the original Colab does. A new optimizer is created at every stage. Pairing uses the same permutations for the two retention rates.

Paths:
`pruning/rate-0.95-seed-17/stage-1/` and corresponding rates/seeds/stages.
Per-seed progress/result files: `pruning-results-seed17.json`, etc.

Follow-up: each seed has compact-ce, compact-kd, q4-ordinary, q4-depthwise, q4-group; four epochs/72 updates each, 15 fits/1080 updates.
`followup/{route}-seed-{seed}/`, `followup-results-seed{seed}.json`, `followup-protocol.json`.
Q4 parameter counts: ordinary17329, depthwise17449, group17407. Group=2, all grouped layers have input/output channels divisible by2. Complete operator → BN → ReLU6 → MaxPool2d; DW/PW has no middle activation. First stem is ordinary in every model.
Compact CE/KD share the same original-student width=.1 transplant (17412 params). The new teacher is the supplied 256779-parameter student, not either unavailable original ResNet18. `teacher-training-logits.npz` stores its 550 fixed train logits.

All fits: batch32 (last batch6); AdamW lr=.001, betas(.9,.999), eps1e-8, decay.01, foreach=False. No gradient clipping. Q4 uses the Torch default initialization at the recorded seed. Same seed's five follow-up fits use identical four data orders.
KD: .5 CE + .5×20²×batchmean KL(teacher probability || student probability). Teacher is fixed eval; target logits precomputed. No augmentation.

## What is stored per fit

- `epoch-00.npz` through last epoch: complete model state including BN buffers.
- `dev-00.npz` etc: full dev logits, labels, indices.
- `first-update.npz`: `before::name`, `postforward::name`, `gradient::name`, `after::name`, `adam_m::name`, `adam_v::name`, batch_indices, logits, loss_components=[total,hardCE,T²KL], gradient_norm. These fully audit the first forward/backward/AdamW step. postforward separates BN buffer updates from parameter updates.
- `training.npz`: exact epoch permutations and every step's [zero-based epoch,batch offset,batch count,total loss,hard CE,T²KL,raw gradient L2].
- `final-adam.npz`: final m/v.
- `selected.npz`, `final.npz`: full state.
- `heldout.npz`: selected/final logits, labels and indices.
- `result.json`: history, selection and exact parameter/MAC counts.
Selection includes epoch0, strictly highest dev accuracy, earliest tie. Held-out data never chooses checkpoints.
Intermediate per-step full gradients are not separately stored; saved scopes above describe the actual arrays. No new training is needed for checkpoint/first-step/selection verification.

## Completed mechanisms

`mechanisms/stale-optimizer.json/.npz`: same 8 original training images repeated four times; stale optimizer, BN-only forward and correctly rebound optimizer. All initial/final states, all probe logits, first/final full gradients and per-step norms are saved.
The stale optimizer has zero shared parameter tensors with new net; parameters unchanged, gradients exactly 4× first, BN state changes. Stale and BN-only predictions match exactly. Rebound optimizer has48 matching tensors and updates them.

`mechanisms/small-mechanisms.json/.npz`: KD analytic gradient at T1/5/20, group connectivity before/after channel shuffle, signed/absolute gamma toy, gamma0/beta2 example, full-width permutation and exact parameter-count formula.

## Codec work

Each encoded artifact is a real `deployment/{model}/{format}/model.bin` with manifest and reloaded predictions. Formats: new torch32 file; original-style fp16 pickle; per-tensor min/max uint8; 7-bit levels in uint8; packed two 4-bit codes per byte. Pickle protocol4, scalar BN counters retained. Constant arrays arise in the narrowest real models and have zero codes/constant reconstruction.
All reconstructed weights are loaded into float32 StudentNet; counters stay int64. Actual bytes, payload and metadata are reported separately. Version markers are 20000 and300000 bytes, without an inferred revision order.

## Original durable processes

Main seeds17/29/43: ec2c5b80195b4d0c8e04249cc211bc73 / 923b048ffb914d66b57f66e0acf2d175 / 1a1beb35ef374009a888c0e4a6eb4caf.
Follow-up seeds17/29/43: 437efeec3c3c411893e12156abfabbc9 / da879975d9f042aeb94f1daf2a22a760 / 6d1563bc936f4d89bfd4da3c44acc39b.
Observe these processes or the per-seed progress JSON; do not rerun them.


## Q1 fresh-KD follow-up
experiments/hw7_compression2020_q1.py adds three independently initialized StudentNet(width=.1) models (seeds17/29/43). Same cached original teacher, same550images/four orders/AdamW/.5CE+.5T²KL/T20/72updates/220dev selection as compact-kd. Output experiments/output/hw7-compression-2020/q1-fresh-kd/seed-N/ and q1-fresh-kd-results.json; identical per-fit saved format. This is the direct Q1 comparison with compact-ce teacher-weight transfer. Adds216updates; total48main/follow-up fits2376updates180epoch checkpoints, before Notebook fresh models. Original45fits unchanged.
