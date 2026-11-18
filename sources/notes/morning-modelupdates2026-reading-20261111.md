# 模型合併與模型編輯：本輪來源閱讀

日期：2026-11-11  
作者：phoneme_workshop  
候選稿：.qa/morning-modelupdates2026-model-merging-draft-20261111.json、.qa/morning-modelupdates2026-model-editing-draft-20261111.json

## 影片與課表

| 講義 | 原片 | 官方課表項目 | 本輪閱讀 |
|---|---|---|---|
| model-merging | jFUwoCkdqAo | ml2025-spring-t01-r014，5/16 模型融合 | 作者繁中字幕 818 段全文；25 頁 PDF 全文及頁面；40 張原片幀 |
| model-editing | 9HPsz7F0mJg | ml2025-spring-t01-r012，5/2 模型編輯 | 作者繁中字幕 1045 段全文；34 頁 PDF 全文及頁面；49 張原片幀 |

官方頁：https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php

兩支影片的逐字資料是 creator zh-TW 字幕。合併讀到 2058.599 秒，編輯讀到 2696.269 秒。影片、字幕與 PDF 沿用專案已有檔案；新原生幀集中在 assets/frames/morning-modelupdates2026/。

編輯 PDF 封面標 2025/05/04，春季課表列 5/2。秋季 genai-ml2025-fall-t01-r013 另從 23:04 引用同片，完整講義保留從開頭到片尾的內容。影片提及的作業是 2025 HW8／HW9；既有 2026 作業篇提供另外一年的實作規則與工具流程。

## 各來源在正文中的位置

合併篇前半由共同基底、參數座標與更新相加，接到實際訓練的兩個三權重專家。資料 C 明確使用 x=t(1,2,0)、y=5t；理想權重 (3,1,2) 同時滿足三域，因此可以直接追出共享座標被重複扣一次的錯誤。

TIES 依原論文第 3 節、4.1–4.2 節及 Algorithm 1 整理。手算使用三份四座標更新，先修剪、再選符號、最後取同號非零平均。主實驗保留 1／2／3 個座標，呈現過度修剪的失敗。

DARE 依第 3.1 節完整定義與線性期望推導，以及第 4.6–4.7 節對照。程式同時保存 32 seeds 與全部 16 個有效遮罩的加權期望；正文將期望權重、該權重的 MSE、隨機模型 MSE 的期望分開。ReLU 與 DARE 後再 TIES 的例子顯示非線性造成的差異。

Chat Vector、reward transfer、負向 task vector、語音合成到真實資料的類比，都接回原片。1490 秒的 Weather 橘柱比黃柱高，正文保留這項退步；WER 使用詞錯誤率與詞數定義。1860 秒的研究圖保留 2／8 專家與 1／8／24／64B 的條件。

編輯篇由 Reliability／Generalization／Locality、IKE 與 causal tracing，走到 MLP 的 key/value。ROME 第 3.1 節與附錄 A 用來對照 v* 的最佳化、未中心化 C、平方誤差與常態方程。正文先導出一次更新，再用同一組二維數字算舊輸出成本、ridge、相近 key、兩次編輯的交叉因子與聯合硬條件。

MEND 依第 3.1–3.2 節、Algorithm 1/2 與附錄 D。正文保留逐位置外積、因子轉換後加總、形狀共享、每層步長、固定 θ／學習 φ，以及原分布到新分布的 locality KL。課堂提出的可學步長，另外做成實際兩參數訓練，讓閉式解與測試失敗都能完整追算。

## 原始資料連結

- https://www.youtube.com/watch?v=jFUwoCkdqAo
- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/merging.pdf
- https://www.youtube.com/watch?v=9HPsz7F0mJg
- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2025-course-data/edit.pdf
- https://arxiv.org/html/2306.01708v2
- https://arxiv.org/html/2311.03099v3
- https://arxiv.org/html/2202.05262v5
- https://arxiv.org/html/2110.11309v2

## 既有內容與本輪實跑

已完整讀原兩篇、model-merging-workshop 的 34 節／36 題、model-editing-workshop 的 27 節／20 題，以及 experiments/inference_and_editing_examples.py。新稿保留原 19 個 section IDs、原 10 題與兩個互動掛點，並連回作業篇的完整模型與 CLI 操作。

新程式：experiments/morning-modelupdates2026-examples.py  
結果：experiments/output/morning-modelupdates2026/results.json  
資料：experiments/output/morning-modelupdates2026/data-and-models.npz

實跑 CPU、float64、2 執行緒；兩個專家各訓練 500 步，兩參數編輯器訓練 500 步。訓練集、開發集與測試集分開產生。根代理已獨立閱讀完整程式、主要數值與 10 張實驗圖；其餘逐題與正文審閱記於 root-modelupdates2026-peer-review-20261111.json。

本輪保留的失敗包括：共享更新被重複累加、TIES 修剪過多、DARE 的種子差異、隱藏單元換序後直接平均失效、第二次編輯推走第一項、兩參數編輯器換 key 方向後失準。

## 圖像閱讀

16 張原片 contact sheets 覆蓋 89 張關鍵幀，11 張 PDF contact sheets 覆蓋 59 頁；每個格子均實看。另放大原片 merging 1490／1690／1780／1860 秒與 editing 1035／1740／2610 秒，核對柱高、公式與圖軸。

10 張實驗圖均實看；coefficient-grid 圖例移到圖外、TIES 色條改成 ±1 後，再實看最終版本。原生圖檔、contact sheet、全部 PDF 頁圖與正文使用位置的完整路徑，列於 visual-review JSON。
