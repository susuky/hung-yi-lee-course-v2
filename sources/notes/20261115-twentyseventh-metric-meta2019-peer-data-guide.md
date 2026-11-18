# Metric-based learning 2019 — numerical peer data guide

Base: 20261115-twentyseventh-metric-meta2019
Lesson id: metric-meta-learning-2019
All paths relative to C:/Users/hpisj/learn_cs/李弘毅class.

## Fixed nine main models

Author programs: experiments/metric_meta2019.py and experiments/metric_meta2019_data.py.
Output root: experiments/output/metric-meta-learning-2019/.
Main process b459d48521974dc2993311828d496d1d completed exit 0. Do not rerun main training.
Methods siamese, prototype, relation; seeds 17, 29, 43; 1,200 Adam updates each, total 10,800.
protocol.json and each METHOD-seed-N.json record actual names/shapes/offsets and metrics.

Data archive sources/data/ml2021-hw15/Omniglot.tar.gz contains 1,623 classes, 20 original 28x28 grayscale images each. Ignore Apple ._ entries. The archive already supplies 28x28 images; there is no resize in our preparation. data.npz contains images_uint8, class_paths, image_paths, train/dev/test_class_ids and the background permutation. Original background 964 classes were split with seed 2701 into 800 training and 164 development classes; original evaluation 659 are the test classes. Whole classes stay together. No rotated class augmentation is used. Input is 1 - uint8 / 255, float32.

Each update has two 5-way, 5-shot episodes and 5 queries/class. Per-seed common training-episodes-seed-N.npz stores classes (1200,2,5), support and query (1200,2,5,5). The tape RNG is seed+27000.
evaluation-banks.npz stores fixed dev/test classes, support and query. Dev seed27002:100 episodes; test seed27003:500 episodes. Each bank starts from 20 classes and 5 support/5 query per class. Five-way takes the first five classes; one-shot takes the first support. Query images are paired across conditions.

Encoder: Conv3 stride2 pad1 1->8->8->8, ReLU each, 128 flattened -> Linear32. 5,376 encoder parameters; no BN/dropout/augmentation/embedding normalization. NumPy seeded fan-in uniform initialization, zero bias, shared encoder initialization across methods for each seed. CPU float32, one thread.
Adam lr .001, betas (.9,.999), eps1e-8, no weight decay/clipping; foreach=False, fused=False.

Siamese: shared encoder, Linear32->1 on absolute embedding differences, initial weights -1/sqrt32 and zero bias. Balanced pair loss is .5 mean positive BCE + .5 mean negative BCE. Native class score averages the K sigmoid pair scores. 5,409 total parameters.
Prototype: mean support embedding/class; negative squared Euclidean logits; mean cross-entropy over queries.
Relation: SUM support embeddings/class; concat(sum_support, query); Linear64->32/ReLU/Linear32->1/sigmoid. MSE averaged across queries and all five class scores. 7,489 total parameters. Original paper uses summed class feature maps; our compact MLP architecture is explicitly our experiment, not its convolutional relation module.
For Siamese/Relation, saved diagnostic NLL uses positive class scores normalized by their row sum; this has the same argmax but is not the training objective. Prototype NLL uses its actual softmax.

## Saved numerical evidence

METHOD-seed-N.npz:
weights (1201,P), gradients (1200,P), step_loss, norms, final Adam m/v, checkpoint_steps, selected_step, selected_parameters, final_parameters.
METHOD-seed-N-first-step.npz: initial/after vectors, gradient, support/query embeddings, class scores or pair logits/targets.
METHOD-seed-N-validation.npz: every 100 steps including zero, two shot conditions, all score/logp/prediction/episode-accuracy/NLL arrays.
METHOD-seed-N-selected-embeddings.npz and -final-embeddings.npz: embeddings for all 1623*20 images.
METHOD-seed-N-selected-way5/20-shot1/5.npz and final versions: raw_scores, log_probabilities, predictions, labels, episode accuracy/NLL.
METHOD-seed-N-readout-prototype/cosine/matching_l2.npz: alternate fixed-embedding readouts. Relation also has relation_mean.
Per-run JSON contains parameter layout and all checkpoint/selection/result definitions; inspect actual NPZ keys before using the explanatory names above.

Selection: highest fixed dev 5-way 5-shot accuracy; earliest exact tie. All 1,200 training updates were completed even if the selected checkpoint was zero. Test data never chooses a checkpoint.

Selected 5way1 / 5way5 / 20way1 / 20way5 accuracies:
siamese17 .70232 / .77992 / .40944 / .50648 (step1200)
siamese29 .62640 / .71176 / .31036 / .39682 (step1100)
siamese43 .62384 / .70944 / .31314 / .39684 (step1100)
prototype17 .72768 / .86008 / .48920 / .68310 (step1100)
prototype29 .72744 / .86432 / .48662 / .68498 (step1000)
prototype43 .72632 / .86104 / .48766 / .68852 (step1200)
relation17 .20216 / .19688 / .05210 / .04968 (step0)
relation29 .20000 / .20000 / .04992 / .05000 (step100)
relation43 .20280 / .20016 / .04998 / .05038 (step0)

## Relation negative outcome

initial-diagnostics.json is a read-only analysis of the saved nine models.
All three final Relation 5way5shot accuracies are exactly .2. Within every one of the 500 episodes, all 25 queries choose a single common class (the chosen class may differ between episodes). Positive and negative average scores are near .2; final score MSEs are .1600023363/.1600020166/.1600021401. The constant-output optimum for one positive out of five is r=.2 and MSE=.16. Embedding coordinate SD is much smaller than in the prototype models. Gradients remain finite and nonzero. Please independently check this result, its denominator, and both encoder and head.

## Follow-up in progress; don't mix into main nine

relative-followup is an explicitly separate follow-up, 3 seeds x1200. The fresh author script adds method relative without changing the three original formulas. It changes support aggregation to MEAN and comparison inputs to concat(abs(mean_support-query), mean_support*query), keeping encoder/head parameter shapes, initialization, episode tape, Adam, loss reduction and update count. Because both aggregation and pair representation change, this is a combined design comparison, not a one-factor causal ablation. It is currently running exactly once; follow-up output paths will be confirmed after exit 0.

Mechanism calculations, final read-only analysis/figures and fresh-seed Notebook are not yet ready. They will be handed off separately.
