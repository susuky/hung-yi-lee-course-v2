# Sparse reward shaping — independent review
Date: 2026-11-10
Reviewer: root
Status: PASS; ready for author publication and shared-source integration.

## Reviewed inputs
- Draft: `.qa/math-sparse-reward-shaping-draft.json`, SHA-256 `9962ae61ada772b36743d0374e0f9e77e580e0fb626c0b8913fee926d649c2d7`.
- Read all 29 sections, source declarations, 18 exercises and explanations. The final draft differs from the first reviewed draft only in the positive description of the 800-step ICM figure.
- Read all 330 lines of `experiments/math_reward_shaping_examples.py`, current SHA-256 `f2bc9916bab8c674d1c29dcb6852cd91a5437583ea37777f9c654943c0db6e91`.
- Read the complete semantic contents of `experiments/output/sparse-reward-shaping/results.json`: 2450 lines, 19 groups, all 43 checks, all saved histories, Q tables, trajectory-equality outcome and ICM parameters. SHA-256 `1a2e243448e8f05b06f61797288f4c28af5afa83271266d39e804cea7ad545b8`.
- Numerical execution used script SHA `b68a101a7d417e8f6f571c6fccda9cb6d76e02cc79f274e44a387adaf110a76d`. The later edit changes only a diagram label offset from yy-.23 to yy-.34; existing numerical results remain applicable.
- Viewed original-video frames at 535, 650, 771, 805, 932 and 951 seconds individually, and all three computed figures at full size.

## Numerical and source findings
1. Rare-event probabilities, seven VizDoom reward contributions, living-cost crossing and the five-state counterexample agree with the saved calculations. The original slide at 535 seconds explicitly measures the motion bonus per unit distance.
2. Potential telescoping keeps the finite-terminal boundary visible. The episodic result uses zero potential at actual terminals; continuing time limits keep bootstrap. Infinite discounted trajectories use bounded potential. The loop example gives 0.57 per first discounted circuit and 3 for its repeated discounted sum.
3. Root read Ng, Harada and Russell PDF pages 1–4 as native page images, including Theorem 1 and its exact discounted potential expression. Local review renders are `.qa/root-reward-ng1999-page-001.png` through `004.png`.
4. Root read all four pages of Wiewiora (2003), https://arxiv.org/pdf/1106.5267. Identical experiences, learning rates and matched initial tables preserve Q increments. Advantage-based action choice with coupled random draws and tie rules yields the matching trajectories used here.
5. Corridor results explicitly compare 600 collected episodes and disclose actual environment steps: raw-zero 0/600 goals in 28,800 steps; shaping and raw-Phi initialization both 600/600 in 8,788 steps. Their first success uses 39 steps, greedy evaluation needs 12, and the maximum Q-shift error is 4.440892098500626e-16. The negative-distance potential produces 0 goals in the same finite episode budget; the explanation keeps optimal-return ordering and early learning dynamics distinct through their equations.
6. Root read ICM paper pages 2–4 and 6–7: inverse/forward losses, intrinsic reward scale, the policy-to-forward gradient boundary, the noise experiment and three transfer settings. The raw frames confirm the 22% instantaneous Mario position versus the source demo's over-30% description, the underground fine-tuning setting, the maze and feature/pixel-noise comparison.
7. The 16-transition ICM experiment is identified as a trained module. Its 800 updates keep action-relevant position information and reduce the independent-noise coefficient; all 13 saved checkpoints and final forward/inverse values were read.
8. Root read Reverse Curriculum pages 2–5, including reset access, a supplied goal, communicating/reversible reachability, good-start filtering and the original evaluation start distribution. The lecture's start-state example states those usable conditions.
9. The three Python teaching snippets passed the author's execution gate; the reported 218 KaTeX expressions and 65 references were checked by the author's scoped renderer. Full app rendering and native interaction remain the integration stage.

The current article, figures, source scope and numerical explanations are suitable for publication.
