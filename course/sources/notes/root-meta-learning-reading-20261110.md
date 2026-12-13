# Meta-learning 來源閱讀與教學整理

日期：2026-11-10  
作者：root

## 來源範圍

- xoastiYx9JU：46:20，完整閱讀 97/97 段本機 ASR。第一段起 00:00 附近，最後字幕 2779.73 秒。全文對照 meta_v3.pdf 第 1–31 頁，以及 31 個原片候選畫面。
- Q68Eh-wm1Ts：31:37，完整閱讀 68/68 段本機 ASR，最後字幕 1896.63 秒。對照 meta_v3.pdf 第 32–57 頁；21 個粗選候選，加抽 75、1140、1220、1255 秒的完整中間狀態。
- QNfymMRUg3M：31:12，完整閱讀 65/65 段本機 ASR，最後字幕 1871.38 秒。全文對照 More Meta (v6).pdf 32 頁，含片尾研究活動公告；21 個候選畫面。
- 三支影片的公開字幕清單均為空，取得影片、音訊後使用本機 Whisper small 做 ASR，完整記錄各 acquisition JSON。ASR 並非作者字幕。
- 兩份官方 PDF 共 89 頁全文已讀。

## ASR 更正與複核

xoastiYx9JU 第 68 段附近（1956.37–1985.97）重複辨識「failure」。重跑 1950–2020 秒，停用前段文字條件與 batch，結果存於 sources/transcripts/rechecks/xoastiYx9JU-001950-002020.json，29 個短句全文已讀。內容為新任務也先由 support 產生 classifier，再以 query 評分；2010 秒的原片圖明確畫出 across-task testing。這段按重辨識、投影片與原圖共同核對。

其他轉錄常把 MAML 辨識為 memo、把 phi/theta 辨識為中文字或 setup，或把 Omniglot、Reptile、BERT、BART、DARTS、NAS、cross-entropy 辨識錯字。講義名詞以官方投影片與原片標示為準。C 全文未發現第一支同類的重複長段。

## 主篇整理

- F 的輸入為資料集、輸出為任務模型；phi 代表可學的流程元件。
- 每個訓練任務內分 support/query；外層另分 training/development/test tasks。
- Query 的預測機率、cross-entropy、任務 loss、跨任務加總逐層拆開。
- 每個 MAML 任務都從共同 phi 適應；inner alpha 與 outer beta 分開。
- 原片點到 MAML / first-order / ANIL，講義另依 MAML 論文式 (1)–(3) 補完整一步推導、PyTorch 計算圖與自製二次函數實驗。
- 依原片完整涵蓋 learned optimizer、RL/evolution/DARTS 架構搜尋、augmentation、sample reweighting、直接產生參數、metric-based 與 few-shot/Omniglot 抽樣。
- 保留 MAML++ 三 seed 圖及外層 overfitting/development-task 討論。
- 主篇使用 26 張原片圖；全部看過全尺寸原圖與接觸表。1200 秒部分元素消失的過渡畫面和 1110 秒第二任務尚未展開完成的畫面未採用。

## 應用篇整理

- 預訓練提供 meta-training 的起點；課堂 TOPv2 圖正確模型名稱為 BART＋Reptile。SPIS 是 samples per intent and slot，指標依原論文為 exact match accuracy。
- TOPv2 原論文 §5.4、Figure 3 與 metric 定義已閱讀；記錄 10/25/50/100 SPIS 的 8 個實際數值與 best-validation-over-five-runs 選模方式。
- SciTail 原片保留三方法名稱與座標，不把圖上的近似讀值寫成精確測量。
- 教師與學生 accuracy 表按原片逐列閱讀；learn-to-teach 圖先用蒸餾資料，再以另一批 query 評分學生。
- MetaDistil Figure 1、§3、Algorithm 1 已對讀：副本試學→quiz 更新教師→丟棄副本→新教師教原學生。本文用一般可微 KD loss 表示。
- 教師梯度經過學生更新的混合導數；固定原學生起點時不存在直接的教師 identity 路徑。
- 教師教學例為自製的一維回歸：學生初始 0、步長 .5、一次更新，psi=2 使學生剛好達到 query 目標 1。
- DG 的 pseudo-target 來自已知來源領域；最終未知 target 留到測試。跨語言 MGL 圖使用 EN/FR/DE 訓練任務、JA 最後測試。
- 持續學習的外層目標同時評分新舊 query；再呈現整批任務分布改變與 meta-learner 本身的遺忘。
- 應用篇使用 14 張原片圖，全部逐張看過全尺寸。

## 數值與同儕檢查

experiments/meta_learning_examples.py 已在 Windows 專案的 PyTorch CPU float64 實跑，exit 0。結果：meta optimum .8，loss 1.024；pooled optimum 3.2，適應後 loss 3.328；六組完整梯度均與閉式及有限差分相符，16 次外層更新到 .7997743112074036。另包含兩步更新、未正規化獨立 sample weight、teacher 0/1/2 及 episode IDs 的檢查。

數學同儕記錄：sources/notes/math-cross-meta-learning-20261110.md。MetaDistil 獨立讀文記錄：sources/notes/learning-methods-metadistil-review-20261110.md。最終講義另做全文同儕覆讀與頁面呈現檢查。
