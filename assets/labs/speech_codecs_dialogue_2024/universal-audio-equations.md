# Universal Audio：八組可重算範例

輸入為同目錄的 `universal-audio-config-default.json`、`universal-audio-config-custom.json`。兩組使用完全相同的方程。索引由 0 起算；相同最短距離選索引最小的碼字；L1 在差值 0 處取次梯度 0。所有向量視為 column vectors，JSON 以 list 儲存。

## U01　幀、碼字與固定索引 bit

每本 K 個碼字，需要 ceil(log2 K) bit。每秒碼字數為 f × 碼本數，固定索引碼率為 f × Σ ceil(log2 K)。秒數乘每秒碼字數得到展平序列長度。`16384` 是精確指定的教學輸入；原投影片的 `16k+` 保留在正文。

encoder hop = encoder_strides 的乘積。名義幀率 f = sample_rate/hop；多尺度每層名義 token rate = f/vq_stride。

有限片段的 padding 規則來自官方 `codec/MSCodec.py` 的 `preprocess`：

pad_multiple = hop × lcm(vq_strides[0], attention_window)

input_samples = round(sample_rate × finite_clip_seconds)

padded_samples = ceil(input_samples/pad_multiple) × pad_multiple

right_padding = padded_samples − input_samples

本題指定 padded_latent_frames = padded_samples/hop，且給定的長度可被所有 VQ stride 整除。每層碼字數 = padded_latent_frames/vq_stride。此計算用來區分名義 rate、論文回報值，以及明列 padding 規則後的有限片段計數。

## U02　三層多尺度 RVQ

輸入 E 為 T×d。初始 residual R=E，reconstruction=0。每層 stride=k；本題明訂以每 k 列的算術平均降採樣，再以重複 k 次升採樣。

L_i = mean(R[ik:(i+1)k], axis=time)

d_ij = Σ_a (L_ia − C_ja)²；id_i = argmin_j d_ij。

q_i = C[id_i]；up_q 為每個 q_i 重複 k 次。

R_new = R_old − up_q；reconstruction += up_q。

記錄每層所有距離、選中索引、升降採樣、殘差與累積重建。最後 SSE=Σ(E−reconstruction)²；MSE=SSE/(T×d)。block mean/repeat 是本題明訂的插值。U02 的十進位輸入、平均、殘差、距離與 argmin 全程以精確有理數求解，最後才轉成輸出小數，確保相同距離依指定規則選最小索引。

## U03　固定詞向量與可學投影

E 有 J 列固定的 3 維詞向量；W 是 2×3，b 是 2 維。投影詞向量 q_j = W E_j + b。四個 audio features x_i 依初始投影最近鄰選 j_i。接下來的全部 GD 輪次固定這批 j_i。

y_i = W E[j_i] + b，e_i=y_i−x_i。

L = (1/(2M)) Σ_i ||e_i||²。

每個樣本對 W 的梯度 = e_i E[j_i]^T/M；對 b 的梯度=e_i/M。全部樣本相加後，以 W←W−η gradW、b←b−η gradb 更新。E 不更新。

default 更新24次，custom28次，編號0開始。每次保存更新前參數、梯度、更新後參數、前後loss。最後重算所有詞向量到所有 x 的距離與最近鄰，但最後最近鄰只用於觀察，不回頭改動本題的訓練索引。

## U04　兩個 L1 loss

semantic_low 有 M×d 列；每列重複 semantic_repeat 次後，沿時間取平均 μ。text_target 為 g。

L_s = (1/d) Σ_a |μ_a−g_a|。

對每個 semantic_low[i,a] 的梯度 = sign(μ_a−g_a)/(M d)。

Whisper 原始幀按 acoustic_low 列數平均分組，對每組取算術平均 target。L_c=mean(abs(acoustic_low−target))，對每元素梯度=sign(diff)/(所有元素數)。

總 loss = semantic_weight×L_s + consistency_weight×L_c；各分支梯度乘相應權重。Whisper 與 text target 都固定。U04 的分組平均與差以輸入十進位的精確有理數求得，再轉成輸出小數；因此 custom 中 (.4+.8)/2=.6 與預測 .6 相減恰為0，該點取次梯度0。

## U05　有全域／局部條件的小型因果模型

這是明訂的線性加 softmax 教學模型。三幀，每幀三本；每本有三個固定2維 embedding。codes 是教師強制時使用的已知標籤。condition 與 BOS embedding 固定。

context_t = condition + Σ_(s<t) Σ_k embedding[k, codes[s,k]]。

h_t = A context_t + bg。

prev_(t,k) = BOS（k=0），或 embedding[k−1,codes[t,k−1]]（k>0）。

u_(t,k) = h_t + prev_(t,k)；logits = W u + b；p=softmax(logits)。

L = −Σ_(t,k) log p[codes[t,k]]/M，M=9。

對每個預測，dlogits=(p−one_hot(target))/M；du=W^T dlogits。

gradA=du context_t^T；gradbg=du；gradW=dlogits u^T；gradb=dlogits。

每個預測都回傳這15個參數的貢獻，將9個貢獻加總。參數順序：

`A00,A01,A10,A11,bg0,bg1,W00,W01,W10,W11,W20,W21,b0,b1,b2`

以普通全批次 GD 更新24次（custom28次）。每輪固定同樣的 codes/embedding/condition，重新前傳後更新全部參數。列出每個預測的條件、logits、p、CE、導數；每輪列參數、梯度、前後loss。全序列的條件機率為所有9個 target probabilities 的乘積；sequence_log_probability 為9個 log probability 的和。

## U06　五種 token 排列

將第t幀第k本寫為 z[t,k]，t=0..T−1，k=0..N−1。

Flatten 每輪一個，依 t 再 k 排序。Parallel 每個t一輪，該幀各k同輪。Delay 第s輪輸出所有 t+k=s 的 token。Coarse first 先依t產生所有第0本，再依k=1..N−1逐層一次產生所有t。

目標 (t,k) 可見：flatten/hierarchical 條件集合是所有 t'<t 或 t'=t 且 k'<k；parallel 是 t'<t；delay 是 t'+k'<t+k；coarse-first 在k>0時可見全部k'<k，在k=0時僅較早t'的第0本。

Hierarchical 將先前幀透過 h_t 傳給局部模型，正文討論這個壓縮假設。

Dense attention entries：flatten=(TN)²；global=T²；所有local合計=T N²。總階層式=T²+T N²。Causal三角形entries則用 tri(a)=a(a+1)/2：flatten=tri(TN)；階層式=tri(T)+T tri(N)。這些是注意力矩陣格數，不當作整個網路的精確記憶體或運行時間。

## U07　few-shot prompt budget

每一示範有 words_per_demo 個詞，其中 two_piece_words_per_demo 個詞各變成2個subword，其餘各1個。再加 label_tokens_per_demo。

distinct=N_way×K_shot；copies=extra_copies+1；demo_occurrences=distinct×copies。

每示範tokens=words_per_demo+two_piece_words_per_demo+label_tokens_per_demo。

總tokens=demo_occurrences×每示範tokens+instruction_tokens+query_words+query_two_piece_words+reserved_output_tokens。

remaining=context_limit−總tokens。隨機等機率猜N類，單題正確率p=1/N；test_trials題平均正確率的標準差=sqrt(p(1−p)/test_trials)。

extra_copies 是本題明訂的「額外拷貝份數」。與N-way、K-shot分開記錄，重複同一示範不增加獨立示範數。

## U08　原始表格的差與比

delta=after−before。higher-better 的directional improvement=delta，lower-better=-delta。relative improvement percent=100×directional improvement/before。speed ratio=before_seconds/after_seconds。MOS的差只描述平均值的數值差，不從此計算顯著性。

default來源：

- `sources/papers/20261123-speech-codecs-dialogue-full-uniaudio-icml.pdf`第9頁Table6：N=3 naive flatten→CodecFormer，memory36.7→19.4 GB；time1.63→.73 s/iter；MCD6.56→6.52；MOS3.80→3.77。原評測為相近參數量、LibriTTS、20秒音訊、100次平均。
- 同一PDF第8頁Table5：music only→music+sound+speech，FAD5.24→3.65；KL1.80→1.90。
- `sources/papers/20261123-speech-codecs-dialogue-full-llm-codec-neurips.pdf`第10頁Table6：frozen→updating codebooks，PESQ2.55→2.63；2-way1-shot sound event accuracy60→55（百分率）。
- custom是明標的教學替代數值：上述before乘1.1、after乘.95，speed pair改為1.8→.9。custom不冒充論文量測結果。
