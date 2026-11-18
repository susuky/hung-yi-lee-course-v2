# Train+Test as RNN numerical review guide

Base: 20261115-twentyeighth-train-test-rnn2019  
Lesson: train-test-rnn-meta-2019  
Code: experiments/train_test_rnn2019.py and train_test_rnn2019_mechanisms.py  
Output: experiments/output/train-test-rnn-meta-2019/

## Fixed inputs

The 32-dimensional image embedding is reused from metric-meta-learning-2019, prototype seed17 selected at validation step1100. No encoder retraining. data.npz stores the original float32 embedding cast to float64, its L2 norm, normalized embedding, frozen encoder vector, and all800/164/659 class IDs. The original image data and exact encoder specification are in the Metric output paths recorded in data.json.

Each episode picks5 distinct classes,6 distinct images per class. FirstK images are support; the sixth is the single query of a uniformly sampled local target. A permutation of25 class-major slots is filtered by slot%5<K. Local labels are the class-list positions0..4. Query label vector is all zero. Input is37D, sequence length5K+1.

evaluation-tapes.npz contains500dev and1000test episodes shared by every model. 1shot and5shot use identical class/query images; support subset and filtered order are nested. Training tapes are common to four architectures within each seed. Shot count is uniform1..5 per32-episode batch.

## Models and updates

12 models: lstm/tc/attention/snail times seed17/29/43,1200updates each. Float64 CPU,1thread.

- LSTM: input37,hidden32, i/f/g/o order; one combined bias,forget bias1; zero h/c every episode.
- TC: five DenseTC blocks, dilation1,2,4,8,16; kernel2 causal left padding;4new channels per block, tanh filter times sigmoid gate, then concatenate.
- Attention: two causal attention blocks,key8/value8. Diagonal is included; keys/queries/values each have bias. Concatenate read with input.
- Compact SNAIL: Attention,TC stack,Attention. This is the small teaching architecture; source SNAIL uses3attention/2TC and trains the visual embedding jointly.
- A final linear map predicts5 labels at each time; mean CE uses only the final query.

Adam lr.002,beta(.9,.999),eps1e-8,no decay,foreach=False,fused=False. gradients stores RAW gradients. Each update multiplies them by min(1,5/(global_norm+1e-6)), then passes the scaled gradient to Adam.

weights shape=(1201,P), gradients=(1200,P), loss/norm/clip/training_accuracy=(1200,). NPZ also saves final Adam m/v, all13 checkpoint dev logits, selected/final parameters, and selected/final dev/test logits for1/5shot.

The selected checkpoint maximizes mean dev1shot/dev5shot accuracy; on exact tie the earliest checkpoint remains. Epoch0 is eligible. Test never selects a checkpoint. Parameter specs and all history/aggregate metrics are in each run JSON. Parameters differ by architecture: LSTM9125,TC3930,attention2286,compactSNAIL7146.

## Mechanisms

mechanisms.npz/json: three-token attention (including query diagonal), support-only weighted-label comparison, three-slot/one-head LRUA read/erase/write/usage, causal reachability from dilation1 versus2, delayed-label input, original paper tables, query-only loss gradient into earlier support inputs, three coordinate central differences, and fixed-weight future-token causality.

Main source caveats in reading-progress: SNAIL p4 printed dilation begins2; actual data1623classes but p6 prints1632; MANN second/fifth occurrences differ from SNAIL table's shot labels. These stay in source interpretation, not changes to saved experiment outputs.

Notebook and diagnostic analysis will be added after the12 main runs finish. Do not restart main training.
