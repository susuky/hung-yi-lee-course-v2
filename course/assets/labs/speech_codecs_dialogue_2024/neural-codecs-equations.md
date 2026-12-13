# Neural Codecs — eight exact teaching examples

Inputs: `neural-codecs-config-default.json` and `neural-codecs-config-custom.json`.
Calculator: `neural_codecs_calculations.py`. Outputs preserve every input and every intermediate used in the lesson. These are explicitly specified small models, together with separately labeled arithmetic from the original papers.

## N01 — synchronized predictive residual coding

Vectors have two coordinates. Start both ends from `initial_reconstruction`. At frame t, predict p=A c̄_(t−1)+b; form r=c_t−p; select the residual codeword with the smallest squared Euclidean distance (first index on an exact tie); reconstruct c̄_t=p+q(r). The receiver repeats p from its own reconstructed previous frame and receives only the selected codeword index. Store every distance and both end states.

The counterexample is a separate run: sender predicts from **original** c_(t−1), receiver predicts from its reconstructed previous frame, and both add the same transmitted residual. It records the resulting state gap. Default mean squared error averages both coordinates and all four frames.

## N02 — separate scalar/vector thresholds and the original bitrate table

QL is selected when the scalar absolute value or vector L1 norm is **greater than or equal to** its own threshold; smaller values use the configured small mode. These two decisions are independent. For each rate case, R=p f sum(H_large)+(1−p) f sum(H_small)+R_pitch. Fixed codebook bits imply 2^b centers. The source table's scalar large book has 8 bits, hence 256 centers. The low-rate arithmetic from the printed numbers is 942.5 bps; the source's 932 and nominal0.93 are retained as source labels in the lesson, not substituted into this calculation. Middle and high rates are1470.7 and2875 bps. H=−sum p_i log2(p_i) for the explicitly given counts; this is the ideal entropy calculation, without bitstream framing overhead.

## N03 — complete one-unit GRU and 11-parameter BPTT

Parameter order: w_r,u_r,b_r,w_z,u_z,b_z,w_n,u_n,b_n,w_o,b_o.

r_t=sigmoid(w_r x_t+u_r h_(t−1)+b_r)

z_t=sigmoid(w_z x_t+u_z h_(t−1)+b_z)

n_t=tanh(w_n x_t+u_n r_t h_(t−1)+b_n)

h_t=(1−z_t)n_t+z_t h_(t−1)

ŷ_t=tanh(w_o h_t+b_o), L=sum_t(ŷ_t−y_t)^2/(2N).

The supplied x_t are fixed reconstructed-input examples; no gradient passes through the separate N01 quantizer. Recurrent hidden-state derivatives pass through all four time steps. Write dŷ=e/N and da_o=dŷ(1−ŷ²). Add the future hidden derivative to da_o w_o. Then dn=dh(1−z), dz=dh(h_previous−n), da_n=dn(1−n²), dr=da_n u_n h_previous, da_r=dr r(1−r), da_z=dz z(1−z). The carried derivative is dh z+da_n u_n r+da_r u_r+da_z u_z. All 11 gradients sum over time. Ordinary full-batch GD uses the configured rate for24 default /32 custom updates; all before/after parameters and losses are stored. The original paper uses384/128 hidden units and18-dimensional outputs; this example exposes the same gated and tanh-output operations at a readable size.

## N04 — original LaDiff sampling equation and two-branch midway infilling

The six-step teaching schedule is supplied, with ᾱ_t=product_(i=1..t)(1−β_i). The epsilon predictor is a z+b h+k sqrt(ᾱ_t), with shared scalar a,b,k applied coordinatewise. Follow the **LaDiff paper's printed** G:

G(z,t,h)=[z−β_t epsilon(z,t,h)/sqrt(1−ᾱ_t)]/sqrt(1−β_t)+sqrt(β_t)η_t.

The noise standard deviation here is sqrt(β_t). Each branch has its own explicitly supplied draws indexed by t starting at1. The t=1 draws are specified as zero. Start s_tau=h and x_tau=(1−γ)draw+γh. Each iteration computes G(s_t), G(x_t), then x_(t−1)=(1−γ)G(x_t)+γG(s_t). The infilling branch retains its own G output. Compare the configured midway run, the same tau with gamma0, and all six steps with gamma0. The target-distance numbers compare these fixed draws and coefficients only; they are not a quality claim about a trained speech codec. The published setup is T1000,tau100,gamma.3.

## N05 — continuous latent size versus transmitted payload

At16kHz, discrete stride product320 yields50 positions/s. With three books of1024 centers, fixed indices cost10 bits each, so default payload is1500bit/s. Internal continuous representations use each supplied stride product and channel count: number of scalar elements=sample_rate*seconds/stride*channels. Float storage is elements*4 bytes. The same transmitted code is used for all five internal representations. The `[1]` row is an illustrative no-downsampling storage count; in the original paper's PESQ table `[1]` denotes waveform diffusion, so the lesson keeps those two uses explicit. MUSHRA arithmetic preserves the source's matched bitrate rows and the DAC public-checkpoint condition.

## N06 — Siamese similarity, full shared-encoder gradient, and nearest-centroid routing

Use a small shared affine encoder e=Wx+b (two-dimensional output). For each pair, logit=e_left·e_right, p=sigmoid(logit), binary cross-entropy=log(1+exp(logit))−target*logit. Average the three pairs. Derivative of each logit is(p−target)/3; pass it through **both** sides of the shared encoder, sum all six W/b parameter gradients, and take one ordinary GD step. This exposes the paper's dot/sigmoid objective with a compact affine encoder; the source uses two32-unit GRUs.

For routing, independently supplied utterance embeddings are averaged per speaker. Choose nearest centroid by squared distance, first minimum on exact ties. A softmax of negative distance/temperature is also listed to connect the slide's softmax diagram to nearest-centroid decisions. It is an explicitly constructed comparison, not a claim that the original implementation uses a softmax. Default third speaker is tied between centers0 and1.

## N07 — active model, full bank, overhead, validation averaging and time

Published parameter counts are1,234,000 and784,000. Reduction=(large−small)/large. Float32 storage counts4 bytes/parameter; full bank has C independent small experts. Single-talker group ID costs ceil(log2 C) bits once. Packet payload is R times packet duration; illustrative header cost=8*header_bytes/duration, independent of codec payload. Each redundant packet carries its own header, so repeated-packet rate is copies*(payload+header rate). Independent packet-copy failure probability is p^copies. Copy-loss independence is an explicit toy assumption. Weighted validation=sum(count*groupvalue)/sum(count); equal-group mean is listed separately. Algorithmic delay sums the supplied60+10+5ms. Published generation time ratio is5.65/3.2.

## N08 — psychoacoustic weighting, dB versus power, and greedy bit assignment

All config powers are positive linear powers. e=predicted magnitude−target magnitude; noise=e². SMR_dB=10log10(signal/mask), SNR_dB=10log10(signal/noise), NMR_dB=10log10(noise/mask)=SMR−SNR.

w=log10(1+signal/mask); L_priority=sum w e²; gradient with respect to predictions=2w e.

L_noise=max_f max(noise_f/mask_f−1,0). If positive, select first maximal band and give its derivative2e_f/mask_f (one valid subgradient at ties); other coordinates zero. Separately, a fixed quantization toy uses N_f(m)=base_noise_f/4^m. Repeatedly allocate one bit to the largest current NMR, first maximum on ties, and record all allocations. The source is NSAC survey PDF15–16; Eq23's +1 is **outside** the signal/mask fraction and inside log10.
