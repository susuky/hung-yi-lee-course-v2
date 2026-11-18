# Root peer review — reinforcement-basics

Date: 2026-11-10
Decision: content passed; formalization may change draft status to ready.
Reviewed draft: .qa/math-reinforcement-basics-draft.json
Draft SHA-256: 7fc632a5145aaf31303bbcd26763bf5d13aedb389a157bfa36b0ea33fdc3a02d

## Full manuscript

Read all 31 sections and all 18 exercises, including explanations, source declarations, links, and retained anchors. The narrative follows one fully specified two-step environment, then explicitly defines separate examples when the assumptions change. The first action changes the reachable second state; all three complete trajectories, their probabilities, returns, scores, and weighted gradients are shown.

Checked the worked softmax update, the two-logit exact gradient, immediate reward failure, episode boundaries, reward-to-go identity, relative and absolute discounting, constant and state-dependent baselines, scalar score-weighted baseline, same-batch baseline bias, episode versus transition denominators, importance ratios, PPO clipping for both signs, entropy derivatives, TD termination, and detached actor advantages. All exercise keys and explanations agree with the manuscript and saved calculations.

The importance sampling section explicitly uses the same environment and positive behavior probabilities on the listed target trajectories. The full-trajectory ratio and PPO single-step surrogate are described with their separate sampling procedures. PPO's current-policy classification follows its per-iteration fresh rollout procedure. The two training arms use the same per-episode objective, seed, update count, and episode count; their actual transition counts may differ because preparing creates another step.

## Code and numerical evidence

Read all 413 lines of experiments/math_reinforcement_examples.py.
Code SHA-256: 734523c1127c0f477e41c780e914ae15d8f4d2d912dd2b777539aafc794fdcdb

Parsed the complete 1,799-line results file and read all 18 semantic groups, all 53 checks, and both complete 22-row checkpoint histories.
Results SHA-256: e9b318edbab1beef8b7073d5ea96f7a034634189e50dc282eb3ff395c6445d9f

Checked central differences and autograd against the analytic two-step gradient (0.48, 0.48); discounted target gradient (0.408, 0.432); immediate reward first component -0.24; scalar bandit baseline variances 1.0164, 0.5376, 0; same-batch two-sample baseline expected gradient 0.42 versus 0.84 without self-inclusion; importance-weighted gradient (0.72, 0.48); positive and negative PPO branches; and detached versus undetached actor gradients.

Both sampled runs use seed 731, 400 updates, 64 fresh episodes per update, SGD 0.08, and gamma 1. Final exact expected returns are 4.929109463776494 (return-to-go) and 1.1391361441230903 (immediate). The plot uses the exact J of the saved policy parameters, while results also preserve sampled batch return.

No training was repeated during root review.

## Images actually viewed

Viewed the full-size PNG counterparts of all three embedded SVG figures:
- future-credit-training
- gradient-variance
- ppo-surrogate

Viewed six selected original video frames at full returned size:
- 0oucZNfBXlI, 1048 s: left/right/fire probabilities 0.7/0.2/0.1.
- jbN0oYLtXps, 565 s: right has immediate reward 0; fire has +5.
- jbN0oYLtXps, 725 s: nested future-reward ranges.
- jbN0oYLtXps, 1246 s: discounted return minus baseline.
- jbN0oYLtXps, 1905 s: original lecture's off-policy/PPO introduction.
- jbN0oYLtXps, 2059 s: exploration and entropy.

Captions accurately describe the visible original frames. Root image sampling complements the author's declared full candidate-frame review.

## Primary-source checks

Opened and read the policy-gradient derivation, expected-score identity, reward-to-go, and baseline sections of:
https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html

Opened and read the on-policy classification, key equations, clipping branches, KL stopping description, and pseudocode of:
https://spinningup.openai.com/en/latest/algorithms/ppo.html

Opened arXiv:1707.06347v2 and checked pages 1–5, especially Section 3's clipped surrogate and Figure 1, Section 5, and Algorithm 1's fresh sampling followed by K minibatch epochs:
https://arxiv.org/pdf/1707.06347

The author's full creator-transcript and 64-page lecture-PDF reading remains the source-coverage record; root checked the entire resulting manuscript and selected source images. Browser and source integration checks are tracked separately.
