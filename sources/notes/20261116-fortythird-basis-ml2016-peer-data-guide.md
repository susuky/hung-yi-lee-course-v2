# Basis in Machine Learning 2016 — fixed numerical entry

BASE: 20261116-fortythird-basis-ml2016
Lesson: basis-machine-learning-2016
Main: experiments/basis_ml2016.py
Mechanisms: experiments/basis_ml2016_mechanisms.py
OUT: experiments/output/basis-machine-learning-2016/

Main unique process df634ac1ec554d69ab4d82a190465271: observed actual exit 0, 38.265 seconds inside main.
Mechanism process 1b1de5085b294503bc5a08edbd81d2fa: actual exit 0.
9 NMF fits × 300 alternating iterations = 2,700 alternating updates (each updates C then D).
PCA is one centered full SVD with three truncations; no gradient training.
No retraining is needed for peer.

## Data
data.npz preserves area_weights (16×28), original uint8 raw28, float64 images16/x, original indices, and labels for all splits.
2,000 train + 500 dev are disjoint, balanced samples from original Keras MNIST train.
1,000 test is balanced from original MNIST test. Data seed 2016.
28→16 is separable exact area averaging; uint8 divided by255; no binary threshold.
Source: sources/data/keras-mnist-2017/mnist.npz and source.json.
The lecture's 16×16 illustration and our conversion from original 28×28 are explicitly distinct.

## Fixed protocol and test ordering
protocol.json was written before models. Ranks 8/16/32; NMF seeds 17/29/43.
Per method choose maximal dev coordinate-Euclidean 1-NN correct count, then smaller k, then smaller seed.
selection.json was written before the first test predictions.
Selected PCA k32 (464/500 dev); NMF k32 seed43 (451/500 dev).
All grid train/dev metrics remain in results.json. Only selected models have test predictions.
Pixel baseline test 920/1000; PCA 927/1000; NMF coordinate 898/1000, Gram/reconstruction 918/1000.

## PCA arrays
pca-full.npz: training mean, U, singular_values, Vt, maximal-loading sign anchors.
pca-k*/evaluation.npz: train/dev codes, D, mean, dev nearest indices/predictions/distances.
D is row-major components (k,256), codes (N,k). Reconstruction mean + C@D.
Train explained variance uses singular-value squares. No clipping for MSE.

## NMF arrays and actual saved scope
nmf-k*-s*/initial.npz and final.npz contain C,D.
trajectory.npz contains complete scalar loss (301), and C/D at step0 and every25 steps (13 snapshots).
first-three-updates.npz contains full before/after C/D, numerators, denominators and normalization for the first3 updates.
Mid-trajectory updates are not individually stored; compare checkpoint reconstruction/constraints and objective endpoints without claiming a full stepwise replay.
The exact row convention is X≈C D; full-batch squared-error MU, denominator maximum with1e-12, not additive epsilon.
First C uses current D, then D uses updated C; normalize each D row to L2=1 and compensate C.
evaluation.npz uses a fresh fixed-D encoding from ones,200 C-only iterations, for both train and dev.
The final trained C loss and re-encoded train C loss differ; fields fitted_train_mse vs train_mse label these two operations.
The inference curves are code fitting with a fixed dictionary, not additional dictionary training.
evaluation stores Gram D D^T, Euclidean and reconstruction/Gram nearest indices and distances.

## Selected test / scaling
pca-selected-test.npz and nmf-selected-test.npz contain all1,000 codes/reconstructions/nearest/predictions/distances.
rescaling.npz uses fixed geomspace(.25,4,k), D'=S D and C'=C S^-1.
All train/test transformed codes, dictionaries, Gram matrices, nearest results, and20 explicit paired distances are saved.
Max reconstruction difference2.22e-16; coordinate predictions change230/1000, neighbours705/1000; scaled coordinate correct770/1000.
Gram predictions and neighbours unchanged; nearest distance max difference2.84e-14.
No scaling values were selected using test results.

## Mechanisms
mechanisms/examples.npz has52 arrays /3295 values; results.json gives precise scalar references.
PCA4×3 example: rawrank3,centeredrank2, squared singular values40/8, rank1 SSE8,MSE2/3.
W columns (1,0),(1,1),(0,1): rank2; target(0,1) uniquely nonnegative(0,0,1), target(1,1) family(1-t,t,1-t).
Deleting column3 preserves linear span, changes nonnegative attainable set to0≤y≤x.
99.0099% variance one-axis example loses a low-variance class direction:2/4 vs4/4 nearest correct.
NMF4×3 toy: 14 finite-difference coordinates, error1.12e-10, MSE.8934167→.2310408→.03998236.
Basis metric example coefficient distance²2, physical distance²1.

## Executed Notebook seed73

Notebook notebooks/20261116-basis-ml2016.ipynb: 39 cells / 19 code / 16 PNG, original unique process e881ed0a723641538eb075f3d131a53d completed exit 0. Output experiments/output/basis-machine-learning-2016/notebook-seed73/: 600 train / 200 dev / 300 test; PCA k8/16 share one SVD; NMF k8/16 seed73 each 200 alternating updates, 400 total. Each iteration updates C then D, followed by scale compensation. Selected k16 for both methods using coordinate 1-NN dev correct. Test raw pixels 259/300, PCA 256/300, NMF coordinate 235/300 and Gram 234/300. Rescaling changes 95 predictions, Gram changes 0. notebook-examples.npz contains 39 arrays / 28,761 values, including one toy alternating update, 50-step fixed-D coefficient inference, scaling, custom input and 14-coordinate finite differences. The main 9 NMF models retain 2,700 updates; main+Notebook 11 NMF models have 3,100 updates, plus 1 toy Notebook update. Display refresh executes only setup cell1 and cone cell11, 0 training updates.
