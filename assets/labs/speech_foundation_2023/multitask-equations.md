# Whisper 與 USM：六組逐步計算

完整輸入為 `inputs-multitask-{default,custom}.json`。log 是自然對數；所有 token 是本題的可讀標籤，不冒充 Whisper 真實 tokenizer 的數字 ID。default/custom 都已用 `calculations.py` 執行，結果保留原輸入與完整中間表。

## U01：WER 對齊

每句已在輸入明列 reference/hypothesis 的單字陣列，無額外小寫化、去標點等前處理。Levenshtein 的 match成本0、substitution/deletion/insertion各1；DP 首列/首欄為連續插入/刪除數。回溯平手優先 diagonal，再 deletion，再 insertion；這固定其中一條最佳對齊。列整張 DP、逐字對齊和 S/D/I/C。

每句 WER=(S+D+I)/reference_words。corpus WER 先跨句加錯誤與 reference 數，再相除；另列各句 WER 的等權平均。default 的一字 reference 搭配三個重複字產生2次 insertion，WER=2。custom 的重排也按一般單字 edit distance 計算，不加入 transposition 操作。

## U02：任務 token 與損失遮罩

input 的9列 target_tokens 依序列出兩個既有 prompt token，以及本題要預測的 language、task、開始時間、兩個文字片段、結束時間、EOT。SOT 是已給的條件界線，未另列成 target。第一、二列 loss_mask=0；後7列為1。這個小詞表每列12個 logits，全部初值已展開。

每列 softmax，取目標的負 ln；總 loss 只對7列平均。其餘列的梯度0，納入的列 `(p-onehot)/7`。default 示範中文轉錄「這本書」；custom 改成 X→English 的「This book」，並將 task 換成 translate。原任務格式四種 examples 另列，不用這個小詞表聲稱執行了真實 ASR。

## U03：視窗移動與時間格

所有數值先按十進位字串轉成 Fraction。每段從 start 開始，讀到 min(start+30,duration)；採用該段最後 timestamp 的 ticks，下一個 start=min(start+ticks*0.02,duration)。題內三個採用值固定，用來逐項算 sample 起迄、重疊秒數；不另外假裝執行聲音解碼器。

時間量化取最近0.02秒，恰半格向上，再限制0–30秒。可用值含兩端共1501。完整30秒=480000個16kHz samples，以160sample hop給3000 mel positions，第二層Conv stride2後為1500 encoder positions；此數量採 Whisper 固定補齊30秒的前處理。與 R01 無 padding短段卷積的邊界計算各依題目設定。

## U04：百分比的分母

data fractions=各項hours/總hours。default 取原文三項438218/117113/125739；custom 是讀者可改的教學資料配比。每個比較列報 before−after 百分點與 `(before−after)/before` 相對錯誤下降。另算相對下降的等權平均，以及先平均 error 再相除，兩者各自保留。

segment exposures=updates×batch；音訊hours seen=exposures×segment_seconds/3600。default 對照 Whisper原版與LargeV2的次數；adapter參數=base_parameters×adapter_fraction，default用USM表3腳註2.3%與2B。

## U05：MOST 的三路梯度

這個小網路把原模型的序列對齊先給定，再用逐位置 CE 算出每條梯度路。原 USM 的 RNN-T 與 Conformer 在正文另畫完整流程。以下矩陣、mask、target、權重都列在輸入。

共享 encoder 為 `H = S F Q`：S 是固定3×3 context mix，F 是該支路的三個輸入向量，Q 是可訓練2×2矩陣。因此被遮位置可從相鄰位置取得資訊。BEST-RQ 用獨立 head Wr/br；兩條文字任務共用 Wt/bt。

文字起點為兩列 embedding E，duration 展開成 M E，再做文字投影 B：`T=M E B`。三路如下。

1. 純語音 X：把指定位置設零成 Xmask，經共享 encoder 與 RQ head，只在 speech_masked_positions 算平均 CE。
2. 成對語音 A：直接經共享 encoder 與 text head，三位置算平均 CE。
3. 純文字 T：把指定位置設零成 Tmask，經共享 encoder 與 text head，對三個原 target 算平均 CE。

另外 matching loss=`0.5*sum((T-stop_gradient(A))²)/3`。乘 matching_weight 後，對 T 的梯度是 `matching_weight*(T-A)/3`，對 A 的此項梯度為0。

總 loss 為三個分支各乘 rq_weight/paired_weight/text_weight，再加 matching。每個分支先取得 mean-scaled `g_scores`；`dW=H.T g_scores`，`dH=g_scores W.T`，`dQ=(S F).T dH`，`dF=S.T dH Q.T`。純文字的 dF 在輸入被設零的位置歸零後，加 matching 梯度成 dT；`dB=(M E).T dT`，`dE=M.T dT B.T`。Q/Wt/bt 的共同參數梯度由對應支路加總。回傳各分支完整表、全部七組參數的梯度與一次 GD 更新。

## U06：attention 與卷積能看到哪一格

建立三個0/1依賴矩陣，列為輸出位置、欄為可見輸入。local attention 在 `abs(i-j)<=radius` 時為1；chunk attention 在兩位置同屬 `floor(i/chunk_frames)` 時為1；卷積在 `abs(i-j)<=convolution_radius` 時為1。

單層 block 若先attention後卷積，依賴矩陣為 `conv @ chunk > 0`。每堆一層，左乘該block再把正值轉成1；從identity開始，保存每一層的完整matrix、各位置可見索引及數量。這顯示純chunk attention視野固定，加入跨邊界卷積後會改變。

另列 USM 原文的 attention-only 算術例：每層左右128格、32層，含中心共8193格；若每格40ms，覆蓋327.72秒的格區間。其用途是說明原文「超過327秒」的訓練/推論視野差距，不把它寫成含卷積的最終精確 receptive field。

```bash
python calculations.py --config inputs-multitask-default.json --output results-multitask-default.json
python calculations.py --config inputs-multitask-custom.json --output results-multitask-custom.json
```
