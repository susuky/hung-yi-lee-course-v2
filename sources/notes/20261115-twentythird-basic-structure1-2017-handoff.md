# 從全連接層走到記憶：RNN、LSTM、GRU

作者稿已完成，等待完整獨立互審。權威草稿：`sources/notes/20261115-twentythird-basic-structure1-2017-lesson.json`。

## 完成內容

80 節、24 道互動題與 48 道附詳解的開放題。正文 100 圖：74 張原片關鍵幀、23 張實算圖與 3 張 HW0 原投影片，全部逐張原尺寸核對。Notebook 為 43 格、21 個程式格、18 張 PNG，所有文字、程式與輸出已讀，18 張圖已原尺寸核對。

## 原來源

完整讀取 88:25 原片的 185 段 ASR，以及 3450–3525 秒三段補轉錄；官方 v8 的 53 頁 PDF、53 張 PPT 與 17 則 notes；HW0 的 11 頁 PDF 與 11 張 PPT。原片內容到 v8 第 36 頁。

Graves 2012 全書 137 頁，本篇完整閱讀 PDF 第 1–55 頁，即前置頁與第 1–5 章。另讀完 Greff v1 18 頁、Greff 後續版 12 頁、Jozefowicz 9 頁、Chung 9 頁與 LAS v2 16 頁。精確路徑與範圍見 reading/handoff JSON。重要原頁另核 21 張，官方重要頁另核 11 張。

## 真實實驗

33 個主模型共 16,320 次更新：六種加總模型乘三個 seeds、五種逐步分類模型乘三個 seeds。Notebook 另跑四個 seed 59 模型，共 224 次更新。全批保留 37 模型與 16,544 次更新。加總題的長序列失準，以及即時作答和延遲作答的差距均保留原結果。

Sequence 代理已完成獨立數值互審：5,081 組、22,431,686 個值，最大差 1.15e−10；包括保存停點、首步 BPTT／clip／Adam、probes 與完整機率 Jacobian。完整文字與來源互審仍在進行。

## 作者 QA

379 組數式 KaTeX 零錯零警告；245 個本機引用檢查通過，115 個不同路徑；8 個表格均可鍵盤聚焦；8 個 parts 與草稿全文一致。Notebook 沒有錯誤輸出。圖例刷新只執行顯示格，新增訓練次數為零。

## 交接

- 草稿：`sources/notes/20261115-twentythird-basic-structure1-2017-lesson.json`
- 閱讀紀錄：`sources/notes/20261115-twentythird-basic-structure1-2017-reading.json`
- 原尺寸核對：`sources/notes/20261115-twentythird-basic-structure1-2017-native-review.json`
- Notebook：`notebooks/20261115-fully-connected-rnn2017.ipynb`
- 作者 QA：`sources/notes/20261115-twentythird-basic-structure1-2017-author-qa.json`
- 數值互審：`sources/notes/20261115-twentythird-basic-structure1-2017-peer-numerical.json`

請直接在目前草稿與對應 parts 上修訂，保留所有實驗輸出。官方 PDF/PPTX 來源已採用 canonical id 與直接檔案 URL。共享課程列與網站整合交給 root。


## Independent peer passed



2640 秒圖說改為已經過 sigmoid 的計算步驟。金字塔段落移除 2100 秒的重複完整圖，保留 1940 秒原幀及相鄰拼接實算圖。24 互動題改用常見實作誤解作干擾選項，正答位置各 6 題；第 15 題改成長度改變後如何用 validation 選 forget bias。首題正答 index 2。

修訂已同步 draft、8 個 parts、互動題檔、selected-assets、native紀錄及 handoff。48 開放題和所有 Notebook 實際輸出保留。


Canonical report: 20261115-twentythird-basic-structure1-2017-peer-review.json.
