# 推論、模型編輯與模型合併：全文閱讀及交叉覆核

日期：2026-11-10

## 閱讀範圍

本次逐段重讀以下四支影片的全部作者繁中字幕，連同本地原始投影片及對應程式核對。候選畫面以接觸表逐張挑選；公式、數字和程式另開原圖確認。正文圖片連結本地原幀，圖說保留對應影片時間。

| 影片 | 全文字幕 | 閱讀範圍 | 候選幀 | 正文原幀 |
|---|---:|---|---:|---:|
| vXb2QYOUzl4 | 1389/1389 cues | 00:00–49:39 | 28 | 13 |
| fDQaadKysSA | 1124/1124 cues | 00:00–38:33 | 29 | 20 |
| 9HPsz7F0mJg | 1045/1045 cues | 00:00–44:56 | 22 | 12 |
| jFUwoCkdqAo | 818/818 cues | 00:00–34:20 | 20 | 13 |

## 本次補足的推導與操作

### FlashAttention

沿 HBM／SRAM 資料流串起 score、softmax、value 加權，逐步推出線上 softmax 的 m、l、u 更新和舊累積重新縮放。讀完原始課堂 notebook 16 個 cells，發現 attention 微測試使用 CPU float32 張量、計時卻使用 CUDA events；原檔保留，新增明示 device/dtype 的測速程式。CPU profiler 實測兩條核心分別為 math 與 flash_attention_for_cpu；修正版在 L=32/64/128 的數值誤差核對通過。整個模型的 max_new_tokens=1 圖另連回 prefill／首 token 時間。

### KV Cache 與 MLA

補 prefill→保存 K/V→新 token query→延長 cache 的四個原片狀態。計算 32 層、8 個 KV heads、head 128、FP16 的 8192-token cache 為 1 GiB。來源 Gemma2 27B 圖把 query heads 當 KV heads 的容量估計已對照 16 KV heads 重算。MLA 的共用 latent=512 可以大於單 head=128，壓縮比較對象是全部 heads 的 K/V，公式也寫出 qW_K 與 value 加權的形狀及計算交換。

### Cache 策略

從 token 窗口、attention sink、歷史修剪到 prefix reuse，把可丟棄哪些 token 的條件接回實際任務；補深層感受野 L(W−1)、log perplexity，以及相同尾文字在分歧前綴後仍要重算的例子。

### Model Editing

由因果追蹤的 clean/corrupt/restore 找位置，接到 value 最適化、key 平均與 rank-one 權重更新。明列 C=KKᵀ 的條件，補原最小平方殘差的交叉項為零之推導。MEND 從單樣本梯度 δxᵀ 接到跨位置加總，並用有限差分核對。

### Model Merging

串起 task vector、Chat 分支、reward／coding 與跨模態組合、方向相減、DARE、TIES。用具體向量展示 DARE 保期望值與 TIES trim／elect sign／disjoint merge；依原論文流程核對。

## 覆核與可重跑證據

- 根據 official_catalog 的圖文對照，修正 Flash 倉庫圖左右位置、MQA／GQA 圖中 heads 的對應，以及 MLA 共用 latent 與單 head 維度的比較。
- 根據 learning_methods 的全文覆核，將 Model Editing 的可逆條件明寫為 keys 跨滿 Rᵈ、rank K=d；MEND 因子轉換與實際 PDF 頁面對應一併修正。
- `experiments/inference_and_editing_examples.py`：標準函式庫與有理數核對 KV 容量、MLA 矩陣交換、ROME 加權更新、最小平方交叉項、MEND 梯度、DARE 與 TIES；執行 exit 0。
- `experiments/output/inference-and-editing/results.json`：保存上述數值，MEND 有限差分最大誤差約 1.12e−9。
- `experiments/flash_lecture_device_check.py` 與 `experiments/output/fast-inference-workshop/flash-lecture-device-check.json`：原課堂 attention 函式的 CPU profiler 實測。
- `experiments/flash_attention_benchmark_corrected.py` 與 `experiments/output/fast-inference-workshop/flash-benchmark-corrected.json`：明示裝置的修正版；CPU 三組小測試已通過。CUDA 分支留作對應裝置上重跑。
- `sources/notes/catalog-review-inference-refresh.md`：協作者完整 16-cell 程式閱讀與推論四篇覆核。

## 正文採用畫面

### vXb2QYOUzl4

- 9:40 — `assets/frames/vXb2QYOUzl4/frame-000580.webp`
- 12:10 — `assets/frames/vXb2QYOUzl4/frame-000730.webp`
- 13:04 — `assets/frames/vXb2QYOUzl4/frame-000784.webp`
- 17:30 — `assets/frames/vXb2QYOUzl4/frame-001050.webp`
- 20:25 — `assets/frames/vXb2QYOUzl4/frame-001225.webp`
- 14:10 — `assets/frames/vXb2QYOUzl4/frame-000850.webp`
- 23:40 — `assets/frames/vXb2QYOUzl4/frame-001420.webp`
- 26:45 — `assets/frames/vXb2QYOUzl4/frame-001605.webp`
- 38:30 — `assets/frames/vXb2QYOUzl4/frame-002310.webp`
- 41:40 — `assets/frames/vXb2QYOUzl4/frame-002500.webp`
- 43:10 — `assets/frames/vXb2QYOUzl4/frame-002590.webp`
- 45:00 — `assets/frames/vXb2QYOUzl4/frame-002700.webp`
- 48:44 — `assets/frames/vXb2QYOUzl4/frame-002924.webp`

### fDQaadKysSA

- 2:05 — `assets/frames/fDQaadKysSA/frame-000125.webp`
- 2:20 — `assets/frames/fDQaadKysSA/frame-000140.webp`
- 3:35 — `assets/frames/fDQaadKysSA/frame-000215.webp`
- 3:56 — `assets/frames/fDQaadKysSA/frame-000236.webp`
- 6:50 — `assets/frames/fDQaadKysSA/frame-000410.webp`
- 8:22 — `assets/frames/fDQaadKysSA/frame-000502.webp`
- 9:30 — `assets/frames/fDQaadKysSA/frame-000570.webp`
- 27:40 — `assets/frames/fDQaadKysSA/frame-001660.webp`
- 32:20 — `assets/frames/fDQaadKysSA/frame-001940.webp`
- 10:55 — `assets/frames/fDQaadKysSA/frame-000655.webp`
- 12:28 — `assets/frames/fDQaadKysSA/frame-000748.webp`
- 13:25 — `assets/frames/fDQaadKysSA/frame-000805.webp`
- 14:20 — `assets/frames/fDQaadKysSA/frame-000860.webp`
- 16:20 — `assets/frames/fDQaadKysSA/frame-000980.webp`
- 17:20 — `assets/frames/fDQaadKysSA/frame-001040.webp`
- 18:25 — `assets/frames/fDQaadKysSA/frame-001105.webp`
- 21:50 — `assets/frames/fDQaadKysSA/frame-001310.webp`
- 24:30 — `assets/frames/fDQaadKysSA/frame-001470.webp`
- 25:40 — `assets/frames/fDQaadKysSA/frame-001540.webp`
- 37:30 — `assets/frames/fDQaadKysSA/frame-002250.webp`

### 9HPsz7F0mJg

- 5:30 — `assets/frames/9HPsz7F0mJg/frame-000330.webp`
- 9:10 — `assets/frames/9HPsz7F0mJg/frame-000550.webp`
- 14:05 — `assets/frames/9HPsz7F0mJg/frame-000845.webp`
- 15:30 — `assets/frames/9HPsz7F0mJg/frame-000930.webp`
- 17:15 — `assets/frames/9HPsz7F0mJg/frame-001035.webp`
- 19:20 — `assets/frames/9HPsz7F0mJg/frame-001160.webp`
- 21:00 — `assets/frames/9HPsz7F0mJg/frame-001260.webp`
- 29:00 — `assets/frames/9HPsz7F0mJg/frame-001740.webp`
- 34:10 — `assets/frames/9HPsz7F0mJg/frame-002050.webp`
- 36:30 — `assets/frames/9HPsz7F0mJg/frame-002190.webp`
- 40:20 — `assets/frames/9HPsz7F0mJg/frame-002420.webp`
- 43:30 — `assets/frames/9HPsz7F0mJg/frame-002610.webp`

### jFUwoCkdqAo

- 4:30 — `assets/frames/jFUwoCkdqAo/frame-000270.webp`
- 7:45 — `assets/frames/jFUwoCkdqAo/frame-000465.webp`
- 9:20 — `assets/frames/jFUwoCkdqAo/frame-000560.webp`
- 11:50 — `assets/frames/jFUwoCkdqAo/frame-000710.webp`
- 13:35 — `assets/frames/jFUwoCkdqAo/frame-000815.webp`
- 26:50 — `assets/frames/jFUwoCkdqAo/frame-001610.webp`
- 28:45 — `assets/frames/jFUwoCkdqAo/frame-001725.webp`
- 14:35 — `assets/frames/jFUwoCkdqAo/frame-000875.webp`
- 23:10 — `assets/frames/jFUwoCkdqAo/frame-001390.webp`
- 24:50 — `assets/frames/jFUwoCkdqAo/frame-001490.webp`
- 30:10 — `assets/frames/jFUwoCkdqAo/frame-001810.webp`
- 31:40 — `assets/frames/jFUwoCkdqAo/frame-001900.webp`
- 32:50 — `assets/frames/jFUwoCkdqAo/frame-001970.webp`

