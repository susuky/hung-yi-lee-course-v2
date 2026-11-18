# Stationary Points 2018 — author handoff

Status: peer-passed. Draft: sources/notes/20261114-twentyfirst-stationary-points2018-lesson.json

## Deliverable
72 sections: 64 explanatory sections plus 8 worked-question groups. 48 open questions and 24 interactive questions.
74 adopted images: 51 original video frames, 7 official/TA pages, 16 computed figures.
449 KaTeX expressions: zero errors and warnings. Local links valid; all image dimensions and alt text present.
Notebook: 43 cells, 22 executed code cells, 16 native-reviewed PNG outputs.

## Source reading
4,648.574-second original, complete 167-cue ASR.
Optimization v6: 74 PDF pages, 74 PowerPoint slides, 18 actual speaker notes.
HW1-2: 22 PDF pages and 22 PowerPoint slides.
Linear Algebra eigen deck: 19 pages.
Deep Learning chapters 4 and 8: 18 and 55 embedded pages.
Rong Ge article read in full; relevant SciPy and Jupyter official documentation checked.

## Experiment
100 seeds; 10-parameter tanh network; 41 points with target sin(pi*x), average MSE.
700 Adam updates per seed, followed by at most 4,000 least_squares gradient-residual evaluations.
All runs retain solver stop reasons. 65 meet norm <= 1e-6, all 100 meet 1e-5.
Five candidates have a negative eigenvalue under the declared relative tolerance, all outside the 1e-6 gradient screen.
Every one of the 1,228,800 random directional perturbations increases loss.
Direct negative-eigenvector probes locate the narrow decrease; seed 43 drops about 3.48e-10 near s=-0.0036.

Notebook retrains all 100 runs. Replayed theta, gradient, Hessian, Adam loss and trajectory arrays match the original with maximum absolute difference 0.
Only figure cells 37 and 39 were subsequently re-executed to fix signed-axis visibility and tick spacing; training data retained.

## Files to review
- 20261114-twentyfirst-stationary-points2018-reading.json
- 20261114-twentyfirst-stationary-points2018-native-review.json
- 20261114-twentyfirst-stationary-points2018-selected-assets.json
- 20261114-twentyfirst-stationary-points2018-author-qa.json
- 20261114-twentyfirst-stationary-points2018-notebook-run.json
- experiments/stationary_points2018.py
- experiments/stationary_points2018_mechanisms.py
- experiments/output/stationary-points-2018/run-000.npz through run-099.npz
- experiments/output/stationary-points-2018/results.json, mechanisms.json, mechanisms.npz, perturbations.npz

The JSON handoff lists precise source corrections and numerical checks. Draft is fixed; further substantive edits should be synchronized with its part file. No formal lesson or shared app/catalog file was changed.

## Full peer passed

Complete source/text/native/numerical review: 20261114-twentyfirst-stationary-points2018-peer-review.json. 5,962 independent groups and 7,671,193 values passed; Notebook replay adds 10,154,100 identical values. Body 74, Notebook 16, primary 10 images inspected. Updated math/captions are synchronized with all parts and exercises.
