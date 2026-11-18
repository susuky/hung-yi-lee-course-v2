# 推論、架構與模型調整：來源閱讀紀錄

更新：2026-11-10

## 已完成的講義

attention-basics、transformer-generation、kv-cache、flash-attention、position-encoding、long-context、latent-attention、cache-strategies、pretrain-alignment、finetuning-forgetting、reasoning-scaling、reasoning-training。

## 完整閱讀的投影片

| 素材 ID | 頁數 | 用途 |
|---|---:|---|
| ml2021-self-v7 | 43 | Q、K、V、縮放點積、多頭注意力 |
| ml2021-seq2seq-v9 | 60 | Decoder、因果遮罩、teacher forcing、cross-attention、解碼 |
| ml2026-inference | 55 | FlashAttention、KV Cache、GQA、MLA、cache 壓縮與淘汰 |
| ml2026-pos | 64 | Sinusoidal、ALiBi、T5、RoPE、NoPE、長文本延伸 |
| ml2025-pretrain | 62 | 預訓練目標、資料分布、蒸餾、算力分配、對齊 |
| ml2025-post-training | 61 | 微調、遺忘、參數約束、replay、自生成回答、loss mask |
| ml2025-reasoning | 61 | 推理時計算、搜尋、verifier、推理訓練 |
| ml2025-reason-eval | 15 | 推理評估背景 |
| ml2025-reason-shorter | 18 | 推理長度、過度思考與成本控制 |

PDF 檔案在 sources/pdf；逐頁文字在 sources/text；原頁 WebP 在 assets/slides。

## 完整閱讀的公開作者字幕

| 影片 ID | 字幕段數 | 時長 | 對應講義 |
|---|---:|---|---|
| vXb2QYOUzl4 | 1,389 | 49:39 | FlashAttention |
| fDQaadKysSA | 1,124 | 38:33 | KV Cache、MLA、cache 策略 |
| Ll-wk8x3G_g | 2,418 | 89:43 | 位置編碼、長文本 |
| Ozos6M1JtIE | 2,199 | 79:55 | 預訓練與對齊 |
| Z6b5-77EfGk | 1,834 | 75:32 | 微調與遺忘 |
| bJFtcwLSNxI | 2,266 | 78:29 | 推理時計算、推理訓練 |

字幕在 sources/transcripts。Attention 與 Transformer 兩篇依完整投影片整理，sources.read 也記錄這個範圍。

## 實際檢視的圖頁

- self-v7：10、17、18、25、28。
- seq2seq-v9：19、29、40、46、53。
- inference：5、9、17、23、27、30、33、37、38、40、42、43、44、46、47、48、49。
- pos：6、11、24、29、32、37、39、46、48、54、60。
- pretrain：2、13、33、40、52、54。
- post-training：15、19、29、39、46、48。
- reasoning：6、15、17、20、26、27、38、43、47、48。

每篇的原圖連結和來源頁碼保留在 figure 與 figcaption。實際用圖以講義 JSON 為準。

## 已執行的數值驗證

experiments/attention_lab.py 以 Python 標準函式庫計算，執行結果存入 data/experiments.json。

- Attention：q=[1,0]，K=[[1,0],[0,1],[1,1]]，V=[[2,0],[0,2],[1,1]]，除以 sqrt(2)。權重約 [0.4011120927,0.1977758146,0.4011120927]；輸出約 [1.2033362780,0.7966637220]。
- Streaming softmax：分塊大小 1、2、4 都與全量計算一致，最大浮點誤差約 2.22e-16；另測試包含 1000、999、-1000、998 的 logits。
- RoPE：固定旋轉前 Q、K 與頻率，位置 3/8 同移至 103/108，點積差約 2.11e-15。
- KV Cache：batch=1、layers=32、KV heads=8、head dim=128、token=8192、每元素 2 bytes，結果為 1,073,741,824 bytes（1 GiB）。

## 編寫時採用的條件

- RoPE 的相對位置推導固定旋轉前的 Q、K 及頻率；完整網路輸出另受上下文與遮罩影響。
- ALiBi 的距離懲罰在線性項上單調；注意力權重還要加上內容分數再經 softmax。
- MLA 範例先推導線性投影可移動的位置，再說明實際架構需要另外計入位置資訊等 cache。
- Streaming softmax 與原始 attention 在實數運算下等價；實作驗證採合理浮點容差。
- 推理候選成功率公式 1-(1-p)^N 使用固定 p、獨立抽樣假設。講義另外要求實測候選涵蓋率與選出答案的正確率。
- 微調的一參數例子使用明確的二次損失；圖表數值由公式計算。
- 原投影片中的模型成績、研究結論與算力價格附上原始研究或年份脈絡。
