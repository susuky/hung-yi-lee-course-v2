# Compression 2019 — independent numerical review entry

Base: 20261116-twentyninth-compression2019
Lesson: network-compression-2019
Main: experiments/network_compression2019.py
Follow-up: experiments/network_compression2019_followups.py
Output: experiments/output/network-compression-2019/
Runtime: .qa/torch-env/Scripts/python.exe, Torch 2.15.0+cpu, NumPy 2.5.4, one thread.

## Fixed main models
All 18 base models completed, each 16 epochs × 94 batches = 1,504 Adam updates.
Seeds 17/29/43; standard and depthwise at widths 4/8/16.
base-seed17.json / 29 / 43 list the six runs per seed.
Each NAME.json contains parameter layout, epoch metrics, selection and all split final metrics.
Each NAME.npz contains the stored numerical evidence.
inputs.npz contains uint8 images, labels and original source IDs. protocol.json fixes all decisions.

Data: fixed stratified 12,000 train / 2,000 val from original MNIST train; original 10,000 test.
Normalize uint8 / float32(255), NCHW float32. No augmentation.
Per epoch order = NumPy default_rng(seed+10000).permutation(12000), independently resampled each epoch.
Six architecture conditions share the exact same order tape within a seed.
Batch size 128, final batch 96. Loss is mean CE within each batch.
Adam lr .001, beta .9/.999, epsilon 1e-8, no weight decay/momentum variant/gradient clipping.
Initialization uses NumPy default_rng(seed): conv Normal(0,sqrt(2/fan_in)); final linear sqrt(1/fan_in); zero biases.
ParameterDict determines the flat iteration order: use each JSON layout, not assumed insertion order.

Architecture:
- standard: Conv3x3 1→c pad1, ReLU, AvgPool2; Conv3x3 c→2c pad1, ReLU, AvgPool2; Conv3x3 2c→4c pad1, ReLU, AvgPool2; flatten 4c×3×3; linear 10.
- depthwise: same first stage; stage2/3 use DW3x3 pad1 groups=in_channels, ReLU, PW1x1, ReLU, AvgPool2.
- no BN. These are small teaching models, not full MobileNet v1.
- Parameters: standard 90c²+376c+10; depthwise 10c²+406c+10.
- MACs count convolution and final linear only, actual pre-pool 28/14/7 feature sizes; biases/ReLU/pools excluded.
- Checkpoint selection: minimum validation CE among epochs 0..16; strict < selects earliest exact tie.

Preserved NPZ arrays:
- initial; epoch_weights (17,P); orders (16,12000).
- step_loss / step_hard_ce / step_soft_ce / step_gradient_norm.
- audit_*: first minibatch of each epoch. audit_step holds absolute zero-based update index.
- audit_before / after / gradient; m_before/v_before/m_after/v_after; full batch indices and before/after logits, loss.
- first_trace_*: all intermediate activations on FIRST 8 examples of first audit batch (all before update).
- selected / final; final_adam_m / final_adam_v.
- selected_{train,val,test}_logits and final_{train,val,test}_logits.

Full weights/gradients were NOT saved at every intermediate update. Scope can independently cover all 16 complete audits, every epoch checkpoint, every saved prediction, exact order/selection, and stored loss/norm arrays. Do not claim a complete 1,504-step replay from absent intermediate gradients.

## Follow-ups (currently running, wait for per-seed completed status)
folder followups/
Seven runs per seed, all 16 new epochs / 1,504 updates:
1 structured-half: teacher standard16 selected, independent per-layer output-filter L1 ranking retains half; physically slice all affected input channels/classifier columns. Same architecture as scratch standard8. channel-pruning-sSEED.npz saves selected indices and complete masked-teacher versus compact logits before fine-tuning.
2–5 global one-shot 80% weight pruning (conv + final weight matrices); every bias retained; same fixed mask:
 inherited selected teacher weights; reset original dense initialization; reset new random seed+100000; reset original with new minibatch seed+60000.
 These remain dense tensors with zeros, same shapes. Gradient masked and weights remasked after every Adam step. All Adam moments freshly zero.
6–7 depthwise4 distillation T=1/4: same initialization and batches as its hard-label base model. Fixed standard16 teacher uses selected train logits. Loss = .5 CE_hard + .5 T² CE_soft, teacher q=softmax(logits/T). Target is never detached accidentally from a trainable teacher: teacher logits are saved constants.
Each follow-up has same complete saving format as base plus mask/teacher_train_logits where used.
The original large-model pretraining budget is counted separately from each fine-tuning/reset run.
The lottery-ticket experiment is deliberately one-shot; no claim of reproducing IMP.

## Sources / native
primary-acquired.json lists original PDF/text files. Root separately reads MobileNet, ShuffleNet, Xception, SqueezeNet. Remaining original papers go to Transfer.
New Optimal Brain Damage PDF/text is being added because the first video explicitly cites it.
Native frames, paper pages and final draft will be supplied when fixed.
