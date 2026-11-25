# 從單元到聲音：10 組計算的定義

兩套完整輸入為 `inputs-generation-{default,custom}.json`，結果為同名 `results-` 檔。索引由 0 起算；ln 為自然對數，bit 使用 log2。最近鄰或 argmax 平手取較小索引。

## G01：去重與長度

逐一合併連續重複的 unit，保留每個 run 的 unit、起迄 frame 與 frame 數。原時長 `T/frame_rate`。每 unit 固定長度 `ceil(log2 K)` bits；unit-only 格式只記去重後的索引；另設一個簡單可還原格式，每個 run 再以 `ceil(log2(max_run+1))` bits 存其正整數長度。這是本題明定的打包方法，不計容器標頭。完整重建的 unit 序列也輸出。entropy 由原逐幀 unit 的經驗頻率計算，並列而不冒充本題固定長度的實際碼率。

## G02：temperature 與抽樣

每個溫度用 `p=softmax(logits/T)`。第一步 logits 取 BOS，其後取上一個 token 對應的 transition_logits 列。每步使用題內相同 uniform u，以最小 `CDF_i>u` 的 i 選 token。列每一步 logits、p、CDF、選取值、負 log 機率，再乘成整段機率。BOS entropy 用 bits。四條序列會因前一步不同而走不同 transition 列。

## G03：三條資訊流的可聽懂小模型

這個人工合成器把 content 簡化為每 frame 振幅，把 pitch 明列為每 frame Hz，把 speaker 簡化為諧波係數。每 frame 重複 samples_per_frame 個樣本，時間 t=n/sample_rate。相位 `phase_n=2π*sum_{i<n} f_i/sample_rate`，波形 `x_n=amplitude_n*sum_k harmonic_k*sin((k+1)*phase_n)`。分別只乘 pitch_scale、只換 other_speaker_harmonics；初始相位均為 0、跨 frame 連續。輸出每個樣本的頻率、相位、每條諧波與合成波形，以及兩種改動相對原波形的 MSE。神經 vocoder 的實際機制在原論文段落說明。

## G04：每條資訊的 bits

PCM=`sample_rate*pcm_bits*channels`。content=`content_rate*ceil(log2 K)`，pitch=`pitch_rate*ceil(log2 pitch_vocabulary)`；speaker vector 每段傳一次，bits=`speaker_dimensions*speaker_component_bits`，除時長後列攤提碼率。每個 K 列 content、pitch、兩者合計、有 speaker 時合計、壓縮倍率與整段 bits。預設的 content/pitch 設定對照 Polyak 2021 的理想定長打包；原文標示 365/415/465 bps 的數字另外保留，不加入未定義的 2.5 bits overhead。

## G05：unit mBART 的訓練列

給原 target、明列半開遮蔽區間。每段被遮區間換成一個 `<mask>`；兩段仍分成兩個 mask。decoder teacher-forcing 輸入為 BOS 加上 target 去掉最後一項。題內直接給各步 decoder_features h，計算 `s=hW+b`、沿 vocabulary 的 softmax，對完整五個 target 做平均 CE。列每步 loss，以及 `dW=h.T ds`、`db=sum(ds)`、`dh=ds W.T` 和一次 GD。

## G06：UnitY 的連續隱層橋接

明定的小網路：

```
H = tanh(X W_hidden + b_hidden)       # 兩個文字步
text_logits = H W_text + b_text
Z = H bridge
C = unit_alignment Z               # 三個單元步；alignment 固定
unit_logits = C W_unit + b_unit
L = text_weight * mean(text CE) + mean(unit CE)
```

固定 alignment 是題內 3×2 的加權混合，讓三個單元步讀到兩個連續文字隱狀態。它把原 UnitY 的 T2U/attention 縮成可逐格算的橋接，不聲稱這組小矩陣就是原模型權重。

先由兩個 CE 各自取得 mean-scaled `g_text`、`g_unit`。`dC=g_unit W_unit.T`、`dZ=alignment.T dC`、`dH_unit=dZ bridge.T`；另一邊 `dH_text=text_weight*g_text W_text.T`。兩者相加後乘 `1-H²`，再求 hidden W/b 的梯度。bridge/W_unit/b_unit 由 unit loss 得到；W_text/b_text 由 text loss 得到。完整列所有參數梯度、更新值，以及兩個 loss 各對 W_hidden 的貢獻。unit loss 對不共享的文字讀出 W_text 梯度為零，但對 H 與 W_hidden 有梯度。

## G07：Residual VQ

初始 residual r=z、reconstruction=0。每一層對目前 r 計算到該碼本每個向量的平方距離，選最近索引 i；reconstruction 加 c_i，r 減 c_i。每個 frame、每層的完整距離、索引、碼向量、累積重建、剩餘誤差皆保留。碼本中有零向量，因此本題每層最佳選擇的平方誤差不會上升。各碼本都列於輸入，沒有訓練或隱含隨機數。

## G08：AudioLM 的數量與展平順序

原語音配置的 semantic25Hz、acoustic50Hz、12×1024碼本、前4粗碼本，做時長與碼率算術。semantic 數量標為去重前名目數；實際去重後依序列而變。新 token positions 是總時長扣 prompt 時長後的格數，另外保留整段的所有 coarse/fine token 數量。fine 按 3 秒分塊列出邊界。

tiny_codes 的列是時間、欄是碼本。先把粗碼本依 `(time0,q0),(time0,q1),...,(time1,q0)...` 展平，再對細碼本做同樣順序。索引 offset=`q*tiny_codebook_size+code`，讓不同碼本的同號碼字保持不同身分。這對應 AudioLM v1 pp4–5 的明示展平定義。

## G09：VALL-E 的 AR 與 NAR 兩種順序

本題縮成三個碼本，每碼本三類，三個新時間步。第一碼本：上一索引取 prompt 最後一 frame 的第一碼本；每步 `scores=ar_transition[previous]+ar_phone_logits[t]`，softmax 後按固定 uniform 抽樣。所有條件 logits 都在輸入明列。

後兩碼本共用 embedding 表 E；提示條件 `prompt_embedding=mean(E[prompt_codes])`，平均跨提示所有時間與所有碼本。第 q 輪的每時間 context=`sum_{j<q} E[codes[t,j]]+prompt_embedding+phone_features[t]`。再用該輪題內 W/b 做 softmax，以 argmax 決定整欄。該欄所有時間可同時計算；下一碼本等此欄完成。完整列各輪 context、scores、機率與選取 token，並算這一組選取在上述因子分解下的 joint probability。原 VALL-E 是八碼本、第一欄 AR 後再七輪 NAR。

## G10：EnCodec gradient balancer

每個 loss 的 waveform 梯度 g_i 已由題目給定。更新 `EMA_i=beta*previous_i+(1-beta)*||g_i||`；分配 `a_i=R*weight_i/sum(weight)`；調整 `gtilde_i=a_i*g_i/EMA_i`，最後相加。分列目標幅度、EMA、實際縮放幅度與合成向量長度。EMA 使用過去資料、梯度向量也可能相消，因此 combined_norm 依實際相加計算。對題內 waveform 做一次普通 GD；不含 encoder commitment loss。

```bash
python calculations.py --config inputs-generation-default.json --output results-generation-default.json
python calculations.py --config inputs-generation-custom.json --output results-generation-custom.json
```
