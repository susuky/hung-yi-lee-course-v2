# Why Deep 2016 互審

**結果：通過。** 74 節正文、74 題與題解、59 張採用圖，以及已執行 Notebook 的 49 格都已完整審閱。獨立 NumPy 重算共 **847 項，全部通過**。目前沒有未解決的內容問題。

## 實際閱讀範圍

| 來源 | 完整閱讀量 |
|---|---:|
| XsC9byQkUH8 創作者繁中字幕 | 1,224 段，0–3,464.72 秒 |
| 2016 Why Deep v2 官稿 | 34 頁 |
| 2017 Why Deep 官稿 | 34 頁 |
| 2017 PPTX | 34 張投影片、21 份非空講者備註 |
| Seide 2011 | 4 頁 |
| Vu 2014 | 5 頁 |
| Mohamed 2012 | 4 頁 |
| Povey 2010 | 4 頁 |
| Ba 與 Caruana 2014 | 9 頁 |
| Zeiler 與 Fergus 2014 | 11 頁 |
| Cybenko 1989 | 12 頁 |
| 講義正文與題目 | 74 節、74 題及全部解釋 |
| Notebook | 49 格，其中 24 個程式格，所有文字與 HTML 表格 |
| 實驗程式 | why_deep2016.py、why_deep2016_representations.py、why_deep2016_figures.py |

來源逐份全文閱讀，再把論文中的定義、數字、圖表和條件對回正文。正式 draft 的來源清單、修正的兩節、最後四節與邊界題也已再次讀取。

官方課表另核對到：2016/11/04 Why deep；2017 秋季 2017/10/27 沿用同片；2017 春季 2017/04/06 提供 2017 官稿及 PPTX；2020 課表沿用同片與 2017 官稿。2016 頁面現有課表未列當年作業三，正文作業連結以原字幕 14:51、24:45 的提及及既有實作講義銜接。

## 圖像與 Notebook

59 張講義採用圖已逐張原尺寸觀看：35 張原片、5 張原論文裁圖、19 張實算圖。檢查了圖說、座標、類別與顏色、資料量、曲線及正文引用，全部通過。完整路徑存於同名 peer-review.json。

Notebook 11 張嵌入圖也已逐張原尺寸觀看。24 個程式格有依序執行編號，0 個 error output。兩個 learning rates 的 600 次新增更新，保留相同初始化及前 300 個 batch，每 100 步依驗證 BCE 選 checkpoint。

## 獨立數值重算

- 主實驗 770 項：30 組權重的 train/dev/test/grid 前向、BCE、正確率、609 參數、驗證選模、mimic 標準化與還原、共享梯度、插值、parity、tent、SGMM、logit 平移，以及 MNIST 原資料取樣、表示、PCA 和完整維度 5NN。
- Notebook 新增 77 項：兩個 learning rates 的 selected 與 last 權重、所有可重算指標、選模歷史、0.01 與原主實驗第 200 步權重、仿射層合併的矩陣、bias、秩與輸出。
- 重算使用獨立 NumPy、明寫純量和式與保存資料；未再進行訓練。

| Learning rate | 選中步數 | 測試 BCE | 測試正確率 |
|---|---:|---:|---:|
| 0.003 | 300 | 0.514445055949 | 77.9052734375% |
| 0.01 | 200 | 0.553523892669 | 78.2958984375% |

0.01 的選中權重與原主實驗最佳第 200 步完全一致。BCE 與正確率的排序差異在正文、表格和題目中均有保留。

數值紀錄：

- sources/notes/20261114-eighteenth-why-deep2016-peer-numerics.json
- sources/notes/20261114-eighteenth-why-deep2016-peer-notebook-numerics.json
- .qa/20261114-eighteenth-why-deep2016-peer-numerics.py
- .qa/20261114-eighteenth-why-deep2016-peer-notebook-numerics.py

## 已修正並確認

1. **Vu 論文題名**：正文與來源清單已使用 *Investigating the Learning Effect of Multilingual Bottle-Neck Features for ASR*。
2. **14:25 原幀圖說**：alt 與圖說改為畫面實際出現的 triphone、三個 state 名稱與音內位置。HMM 自迴圈和停留機制保留在正文的模型解釋。
3. **解析構造的分類邊界**：標籤使用 `foldsum > 1`，分類器使用 `logit >= 0`。正文的 100% 對應固定 4,096 個測試點；網格另核 logit 等式。第 74 題已明寫邊界約定。161×161 網格的分類差異全落在精確邊界，非邊界點相符。

另外確認原課與原文的細節：Seide Table 2 的 1×4634 是 22.4%；Vu 的群聚量在 42 維表示計算；Mohamed 圖中顏色標說話者、符號標兩句 SA 語句；Ba 的實驗是 TIMIT 與 CIFAR-10；parity 的指數成本連同 AND/OR 門限制說明；Cybenko 的緊緻定義域與任意精度條件完整；SGMM 平均和權重均由共享參數生成。

## 整合狀態

內容、來源、圖與數值互審通過。作者的 KaTeX 紀錄位於 sources/notes/20261114-eighteenth-why-deep2016-katex-review.json，20 式通過。接續由 root 完成正式課程目錄、桌面與手機畫面整合。
