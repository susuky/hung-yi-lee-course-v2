# HW9 numerical peer entry

BASE: 20261116-thirtyseventh-unsupervised-hw9-2020
Lesson: unsupervised-hw9-2020

## Fixed main experiments
Program: experiments/unsupervised_hw9_2020.py
Output: experiments/output/unsupervised-hw9-2020/
Data: sources/data/ml2020-hw9/{trainX,valX,valY}.npy
All four original training processes have observed actual exit 0. No retries/restarts.

Routes:
- ta_lr1e5: width64, learning rate1e-5, 1,909,251 parameters; selected epoch12, val366/500.
- ta_lr1e4: width64, learning rate1e-4; selected epoch11, val391/500.
- small_lr1e4: width16, learning rate1e-4, 130,179 parameters; selected epoch10, val349/500.
- small_denoise: same small initialization, Gaussian input noise std0.1/clipped[-1,1], clean targets; selected epoch8, val354/500.

Each route: 12 epochs ×133 batches =1596 updates, total6384. All8500 train, all500 validation.
Seed17 initial weights; identical initialization within width, identical orders across all routes.
Full-width processes use4 CPU threads; small routes use2. Torch2.15.0+cpu/float32.
Adam beta(.9,.999), eps1e-8, coupled weight_decay1e-5; no clipping.
Input (uint8/255)*2-1 and NHWC→NCHW.

## Exact retained scope
protocol.json and inputs.npz retain configuration, all12 orders, all1596 noise seeds.
Per route:
- initial.npz, epoch-000..012.npz, selected.npz, final.npz: raw state_dict keys.
- evaluation-000..012.npz: train_mse_per_image8500, val_mse_per_image500,
  latent_val, kpca, embedding, prediction; KPCA eigenvalues/eigenvectors/train means;
  KMeans centers/counts; six report_indices [1,2,3,6,7,9] and their latent/reconstruction.
- audit-epoch001.npz, audit-epoch012.npz: first batch only, complete input/target/indices,
  latent/reconstruction/loss, before::/after::/gradient::parameter,
  m_before::/m_after::/v_before::/v_after::parameter, step/noise_seed.
- training.npz: all1596 online MSE/raw_gradient_norm/parameter_norm_after/batch_size,
  final Adam m::/v:: tensors.
- history.json/result.json: all13 full clean evaluation checkpoints, earliest best val accuracy.

Raw gradient excludes coupled L2; Adam adds1e-5*parameter before m/v.
Norm uses per-tensor float64 squared sum then Python scalar sum/sqrt.
Clean MSE computes float32 subtraction then double square/mean.
Intermediate complete gradients/weights are not saved; the two full update audits and
13 checkpoints are the retained exact replay scope.

## Clustering/evaluation
Original-style pipeline fits each split separately:
RBF KernelPCA200, gamma=1/latent_dimension, dense eigensolver;
TSNE2, perplexity30, early_exaggeration12, learning_rate200, random init seed0,
1000 maximum iterations, Barnes-Hut angle.5;
MiniBatchKMeans2, batch100, n_init3, seed0.
Labels enter only permutation accuracy max(mean(y==pred),1-mean(y==pred)),
checkpoint selection and plot colouring. This is validation selection, not a held-out test score.

## Follow-ups
Program: experiments/unsupervised_hw9_2020_followup.py
readout-followup/ is currently running, without neural updates:
fixed selected features, t-SNE seeds0..9 with KMeans seed fixed0;
original KPCA200→TSNE2 vs PCA50→TSNE2, plus PCA50→KMeans;
separate train-fit PCA50→KMeans mapping transforms/predicts validation.
Full8,500-image original transductive CSV will follow at full-transductive/.
Notebook/mechanisms will be provided after their unique execution.
