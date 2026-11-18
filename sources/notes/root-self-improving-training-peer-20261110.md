# Self-improving training — root review

Reviewed: 2026-11-10
Result: passed

## Reviewed artifacts

- Formal lesson: content/lessons/self-improving-training.json
- Formal SHA256: 07d71f14fbe34a8f402e8622c4e2a66c98273f58cc2ab0e6351b62aa79dbec3c
- Read all 23 sections and all 14 questions, including every answer and explanation.
- Read all 274 lines of experiments/self_improving_training_examples.py (a04775ef49f91d45a4cd5801e75487606f29cd6bac92e5c3e94552f962b703cf).
- Read all semantic groups of the 1,206-line results.json (54f59b9afc122d0e6eae23974bb19a71459c3fa774fd7c0065ac0b18d72864c4), including 26 distribution states and all 38 checks.
- Original experiment process c6a8ef8e235f4e9a99bfdf9a4a7bfcac exited 0; output drained through cursor 172.
- Read the final author reading log, 35-frame review log, acquisition and production handoff.

## Mathematical and experimental review

The five Python candidate programs are actually executed. Their fixed categorical policy is independent of the input; exact MLE updates use q_j = p_j r_j / sum(p_k r_k). Inputs are exhaustively enumerated and disjoint across the 40 train, 81 development and 243 final-test sequences. Checkpoint selection uses the development scores. The finite-support scope is stated in the lesson.

At 12 updates, weak verification reaches 99.999712% acceptance but 39.623561% final ordered-output correctness; exact-order verification reaches 72.501050% correctness. The unfiltered zero-gradient claim is explicitly an expectation with fixed targets.

All 256 four-step door-action sequences are enumerated. The finite-horizon potential example uses gamma=1 and zero initial/terminal potential, so the telescoping equality holds for every sequence. The reward-weight tie convention is stated.

The Absolute Zero finite-sample expectation is (1-p)-(1-p)^n. The maximizing probability 1-n^(-1/(n-1)) is correctly distinguished from the observed k/n. The n=4,8,16 results agree with the helper and plotted peaks. R-Zero pseudo-label rewards are evaluated separately from the specified external answer.

The PostTrainBench update-count example explicitly fixes batch size 8 on both sides; the real lecture trace retains its original 203,178/2 epochs/batch4 to 20,000/1 epoch/batch8 settings. PGR states its denominator condition and the scoring API's role in method selection.

## Primary sources independently checked

- Absolute Zero 2505.03335v1, Section 3.1 proposer reward and program roles.
- R-Zero 2508.05004v1, Sections 3.2–3.4, 4.1.3 and 5.2/Table 4: uncertainty, 10-answer filtering, 200 questions per round and GPT-4o reference answers.
- URLVR 2603.08660v1, Section 4.1/Figures 2–3: Qwen3-1.7B-Base, DAPO-17k, AIME/AMC and avg@32.
- PostTrainBench 2603.08640v1, Figure 3 execution trace.
- SPICE 2510.24684v1, Sections 2.1–2.3: document access differs by role.
- R-Few 2512.02472v1, Section 3: 0–5 anchors and mixed curriculum.
- Anthropic Automated Weak-to-Strong Researcher: environment, PGR, repeated evaluation API and transfer setting.

## Visual inspection

Root actually viewed both experiment plots (filtered-program-policy and proposer-difficulty), and original frames 2930, 2990 and 3290. The 2990 curve shows 42.58 to 49.07 to 46.52 for Qwen3-4B; the 3290 trace displays the stated data, epoch and batch changes. Author individually viewed all 35 candidates and retained 30 across the training and entropy lessons.

## Corrections verified

1. R-Zero Table 4 is in Section 5.2.
2. The pictured matrix has question datasets in rows and Solver versions in columns.
3. The 79/69/63 values are in the rightmost column.
4. Final differences after complete reading were limited to those source/table/caption corrections and ready status.

Author's final scoped validation: 105 formulas, 23 images, 74 local references; no issues. Browser integration is recorded separately in .qa/browser-review-phase10-20261110.json.
