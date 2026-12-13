# Test-time entropy numerical peer review

Reviewer: math_lessons
Date: 2026-11-10
Result: PASS for the reviewed code, results, mathematical derivations, and source comparisons.

## Material actually read

- experiments/test_time_entropy_examples.py: all 236 lines.
- Original calculation/code SHA256: 8a83ac5e2dbaac3c5d010c7b388e9432dfa0bc68eca06f6ac95b90316b4dec77.
- Current code SHA256: 93271c1e0fb7248e1d079df2fadf1a1c7b5b81553baf2e0fa9477b7d402d06cc.
- A full-file line diff confirms that the sole change is line 225, moving a plot legend from above the axes to the lower right. Numerical code is unchanged.
- experiments/output/test-time-entropy/results.json: all 860 lines, read as lines 1–430 and 431–860.
- Result SHA256: 86ea9a5c905720e90e29ef0106edd8ad03c305295adcbc1d4e9eb8fdd40876b2.
- Source paper text: sources/papers/self-improving-2605.08186v1-text.json, pages 2–7 and 11.
- Paper source: https://arxiv.org/abs/2605.08186v1.
- Read Sections 3.1–3.5, Eq. (8)–(16), method definitions in Section 4.2, WER Tables 2–4, Figure 2/3 captions and corresponding ablation/beam discussion, and Appendix 10.1.
- This record covers numerical/source-text peer review. Root is reviewing the article and adopted lecture illustrations.

## Independent calculation

Independent JavaScript calculations used the closed-form binary chain entropy, not the author's Python functions.

Let a=sigmoid(u), b=sigmoid(v), c=sigmoid(w), and h(q)=−q log(q)−(1−q)log(1−q).
For the four-answer tree,

H = h(a) + a h(b) + (1−a) h(c).

Direct differentiation gives:
- dH/du = a(1−a)[−u+h(b)−h(c)]
- dH/dv = −a b(1−b)v
- dH/dw = −(1−a)c(1−c)w.

At theta=(0,log 9,0), this reproduces:
- probabilities (.45,.05,.25,.25);
- entropy 1.2022622575356423 nats per sequence;
- local gradient (0,−0.09887510598012995,0);
- sampling-distribution term (−0.09201605179212421,0,0);
- full gradient (−0.09201605179212421,−0.09887510598012995,0).

Central differences of this independent closed-form chain entropy match the full gradient within 2e−10. The sequence-NLL score estimator also matches by the identity E[score]=0; the author's same-model frozen-sample NLL direct gradient has expectation zero, as recorded.

## Leave-one-out baseline

The independent enumeration used the pair-difference identity

(1/G) sum_i (h_i − mean_{j≠i} h_j) s_i
= [1/(G(G−1))] sum_{i<j}(h_i−h_j)(s_i−s_j).

This is algebraically separate from the per-item baseline implementation in the author's code. Every joint batch was enumerated for G=2 and G=3 (16 and 64 batches). Means, variances, and total probability agree with the saved results.

The raw estimator variance was independently calculated from E[(h s)^2] and its mean, then divided by G. A baseline containing the current sample yields the expected (G−1)/G attenuation of the selection term, exactly as shown in the results. The baseline values used in a gradient surrogate are detached.

## Adaptation trajectory

All 13 recorded states (steps 0–12) were recomputed for both full and local-only updates using the closed-form derivatives.

Full update at learning rate .5:
- step 1 entropy 1.1928075935554754, A mass .5114999780084443;
- step 12 entropy .8872104051370072, A mass .7564146541281667;
- if the two B answers are designated valid, their mass is .48850002199155573 after step 1 and .24358534587183334 after step 12.

Local-only updates retain root u=0 and A mass .5, while reducing the A-child conditional entropy. These are exact toy-tree updates and the success labels are explicitly chosen in the example.

## Variable length, beam, and CTC

EOS tree:
- path probabilities (.2,.4,.4), EOS-inclusive lengths (1,2,3);
- sequence entropy and expected token-entropy sum 1.0549201679861442;
- expected length 2.2;
- ratio of expectations .4795091672664291;
- expected per-response ratio .4979303527403487;
- expected two-response batch ratio .49003258272522976.

All nine two-response combinations were independently enumerated for the last value.

Source/objective convention sent to the author:
- Eq. (13)'s denominator is the realized sum of response lengths.
- With common fixed T, division by GT gives a gradient in units of H/T; the displayed main toy gradient uses H per sequence.
- With variable T, the realized denominator weights the sample and baseline terms together. A sampled token-normalized surrogate should be distinguished from an asserted gradient of E[sum h / sum length], whose distribution and baseline-weighting terms require their own derivation.
- The author has already planned to state the random-length normalization separately.

The top-two candidate example picks A0 and B0 (stable tie order). Its equal-weight, no-baseline surrogate gives
(−.09201605179212419,−.047963598282560214,.34657359027997264).
It is accurately labeled as a custom candidate-selection illustration. The paper's practical EM-tok-b includes the stated leave-one-out construction.

The two-frame CTC example was checked through the entropy identity:
- alignment entropy log 4 = 1.3862943611198906;
- collapsed transcript probabilities empty=.25, a=.75;
- conditional alignment entropy given transcript = .75 log 3;
- transcript entropy = log 4 − .75 log 3 = .5623351446188083.
Appendix 10.1 explicitly states the frame-path setting before discussing CTC collapse.

## Paper comparisons

The source definitions confirm:
- EM-tok and EM-tok-b both use the complete token objective; b denotes beam candidates.
- PG-tok / ENT-tok / full ablations are in Figure 2; Figure 3 studies beam variants.
- Each utterance's adaptation is reset before the next sample; the paper updates Whisper LayerNorm parameters.
- WER tables are source/Greedy-EM/EM-tok/EM-tok-b:
  - Corrupted LibriSpeech: 22.53 / 21.91 / 20.77 / 19.15.
  - L2-Arctic: 19.35 / 18.77 / 17.05 / 16.21.
  - MLS: 24.58 / 24.08 / 24.07 / 22.63.
- EM-tok to beam improvements are 1.62, .84, and 1.44 percentage points.
- Source-to-beam relative WER reductions are 15.002219%, 16.227390%, and 7.933279%.

## Evidence and outcome

Independent evidence: .qa/math-entropy-independent-review.json.
133 independent numeric comparisons passed.
No model training or author experiment rerun was performed.
No blocking implementation or numerical issue was found. The fixed-length scaling and variable-denominator wording above was passed to the author for the article.
