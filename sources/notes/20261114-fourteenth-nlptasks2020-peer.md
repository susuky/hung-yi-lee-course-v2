# NLP Tasks 完整互審

狀態：**通過，可交正式整合**。互審者：/root/fifth_vocoder_resume。

## 閱讀與圖文範圍

完整核讀 88:46.974 原片的 189 段 ASR、44 頁官方 PDF、44 張 PPTX 及 16 頁非空 notes；ASR 以文字與官方頁、原尺寸畫面交叉核對。72 節正文、72 題的全部選項／正解／題解，以及 45 格 Notebook 的程式、文字和保存輸出已逐段讀完。

八篇原論文共 109 頁完整讀完：GLUE 3 頁、RumourEval 8 頁、SNLI 11 頁、SQuAD 10 頁、CrossWOZ 14 頁、Parallel Iterative Edit 11 頁、SuperGLUE 29 頁、DecaNLP 23 頁。另讀 Google 2019 搜尋文章全文；SemEval STS 針對 PDF 第 2、5 頁確認 0–5 分範圍及 Pearson 指標。28 個本機 PDF 頁碼連結的內容與定位皆相符。

57 張採用原幀已全部以 960×720 原尺寸看過，10 張實算圖也全部原尺寸核對。完整路徑與圖說在 -peer-reading.json；最後圖 10 的完整改口／部分欄位兩組結果與保存數值一致。

## 獨立數值結果

-peer-numerics.json：**884 項檢查、1,785,119 個數值、591,727 個精確值，0 失敗**。最大絕對差為 3.05504×10⁻⁶。以 NumPy float64 自行重建雙向 GRU gates、mask、attention、字袋 pooling 及輸出 heads，讀六份保存權重，未 import 作者實驗模組，也未重訓。

涵蓋六份 checkpoint 各 1,248 句主資料、兩個最終模型各 96 句追加測試、全部保存機率與逐句預測；另獨立建立資料、BIO span 解析與各項評分，核算合法 QA span、copy mixture、MRR、STS、cross-entropy 梯度和四輪對話狀態。

本次模型為 1,667 參數 BOW 與 13,307 參數 BiGRU，各固定 600 次更新。主測試／新句式的 GRU 結果均完美；追加完整改口 48 句則有 12 句 change→cancel，intent 36/48、joint 34/48。兩個多圈「否」的 ROOM span 與 UNK 輸入關係已保留，另一組部分欄位 48 句全對。正文與題解如實呈現追加測試結果。

## 已完成的精確修正

所有修正已同步 final draft、對應 part／author helper；涉及 Notebook 與題目者也同步其 Markdown／builder／題庫 helper，保留全部訓練與原輸出。

- 90 秒原幀是語音／文字到語音／文字／類別的六種介面；225 秒是左側 text→class 與右側整段／逐位置分類；405 秒只出現兩個 encoder。三個 alt／caption 已對齊動畫階段。
- 1669 秒文法例改為畫面上的 I are good／I am good。
- 3645 秒狀態欄位改成入住與退房日期；4005 秒 NLU 說明也以這兩個日期為準。
- 手算梯度明列直接更新四個 logits 的條件。
- BIO 解碼明列孤立 I 標籤在該實作會開始新 span，並記錄 illegal_i_starts。
- 第 68 題解直接綁定 20.83% joint、87.50% intent、93.73% token，避免選項打散後的順序歧義。
- 5265 秒介面圖改「單段、多段」，符合畫面。

具體替換紀錄在 -peer-fixes.json 與 -peer-fixes-2.json；全部已 fresh-read 驗收。

## 格式與可執行性

-peer-format.json：72 節／72 題、67 張圖、84 個 unique 本機引用（104 次引用）、28 個 PDF 定位、14 個具 caption／鍵盤容器的表格、2 個可鍵盤捲動的程式區塊均通過。11 個 KaTeX 公式 0 errors，HTML 解析前後公式一致；圖尺寸與實檔相符，首圖 eager，站內路由同頁開啟。題庫 helper、parts 與最終稿一致。

Notebook 保存 45 格、22 個已執行 code cells，execution count 1–22，0 errors，10 張嵌入圖。互審未改模型或數值。

目前沒有待修項目。正式整合與桌面／手機介面檢查由 ROOT 接續。
