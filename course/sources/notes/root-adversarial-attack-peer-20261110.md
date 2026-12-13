# HW10 adversarial attack workshop independent review

Reviewer: root. Date: 2026-11-10. Result: passed.

## Reviewed artifacts

- All 25 sections and all 12 questions in .qa/adversarial-attack-workshop-draft.json.
- Final reviewed draft SHA256: ef75c89e24035606cae6303582f6ccbb5b0d45f2c90443bc99e80b4c72a92753.
- Full 466-line executable: experiments/adversarial_attack_workshop.py.
- Executable SHA256: 4329d71d8e1e589e25862df052a01853d51585ce635e90b6e92e59e50e2e9d53.
- Complete saved result groups, prediction arrays, and all six 20-step histories: experiments/output/adversarial-attack-workshop/checks.json.
- Result SHA256: 54fed2b28d0197dc27047e4b07bf4a31fff8e562daf0bb8a17e6c661bf03a112.
- Three-model acquisition manifest, strict state loading, exact model roles and parameter counts.

## Mathematical and implementation checks

1. The three epsilon/alpha units agree with the official normalization. PixelModel keeps the normalization inside the input-gradient graph, and the first eight actual images agree with normalized-coordinate FGSM within 5.96e-8.
2. Non-targeted input ascent, targeted sign change, model eval mode, frozen parameters, and autograd.grad usage match the prose.
3. Iterative attacks project into the intersection of the fixed original-image epsilon box and [0,1]. The moving-center counterexample reaches 16 pixels while the fixed box remains 8.
4. Mean CE, CE of mean logits, and negative log mean probability produce the stated three different gradients. The article explicitly gives the actual ensemble objective.
5. Export uses CHW->HWC, clip, round, uint8, PNG write/reload, and int16 differences. Complete-200 and subset-20 outputs all retain the integer budget of 8.
6. The raw full-200 FGSM tensor has 13,754 out-of-domain components; clipping changes CE but not this run's 59% accuracy. The constructed clip/quantization counterexamples are identified separately.
7. Full-200 clean and attacked scores, ASR denominators, originally-wrong-now-correct counts, and file order were checked. Counts are internally consistent.
8. The fixed subset is selected before attack. ResNet-110/20 are proxies; ResNet-56 is used only for scoring. The PNG-round-trip matrix is 18/17/17 clean, 11/10/10 FGSM, 0/7/7 I-FGSM, and 2/0/5 ensemble correct out of 20.
9. All per-model state and gradient checks remain unchanged/empty after the run. Archive generation preserves the exact expected file set.
10. The article's twelve questions and explanations agree with code and numerical examples.

## Corrections resolved

- The optional full-200 extension used a relative output folder while archive_pngs reports a path relative to the absolute project root. The final snippet calls Path(...).resolve(). The author then executed a one-image writer/archive check with the actual airplane1 PNG and reported exit 0, exact pixel round-trip, and a valid relative archive path. The main model experiment was not rerun.
- Two tables had minimum widths 720/730px. The final draft uses 700px for the 712px desktop text column.
- Read the exact final diff: only these two table widths and the extension folder changed.

## Primary references independently checked

- https://arxiv.org/html/1611.02770v3, Section 5 equation (6): weighted softmax probabilities, targeted negative-log objective, and distance term.
- https://arxiv.org/html/2007.00806v2, Sections 3–4.2 and results discussion: earlier checkpoint plus higher validation loss definition, epsilon .05, alpha .005, 20 steps, and reported transfer setting.

## Images actually displayed and inspected by root

- assets/experiments/adversarial-attack-workshop/transfer-matrix.png
- assets/experiments/adversarial-attack-workshop/real-image-attacks.png
- assets/frames/xWHpPEvkDiE/frame-001067.webp
- assets/frames/xWHpPEvkDiE/frame-002114.webp
- assets/frames/xWHpPEvkDiE/frame-000548.webp

Checked epsilon conversion, original 99.33% airplane / 99.84% bird probabilities, historical .350 baseline, actual matrix values, true-label versus predicted-label headings, and the delta display scale. The author's 33-candidate full visual review supplies the coverage record for all 26 adopted original frames.

## Integration

Content can move to ready. Retain the official PDF/video baseline version difference, the separately reported 200/20 image scopes, and the local nature of the new experiment. Root will integrate the lesson into foundations/training routes, source progress, strict build, and desktop/mobile checks.
