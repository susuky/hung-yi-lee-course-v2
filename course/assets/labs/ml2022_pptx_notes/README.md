# 2022 自督導學習：原稿補充與算例

先開 index.html。補充講解含 14 個新章節、4 段講者備註延伸、22 題互動練習與每個選項的解釋。
原投影片讀本收齊 87 頁、35 份實質備註，以及第 30 頁的 58.12 秒 TOEFL 原音。
相關章節讀本收錄本文引用的多語 BERT、ODSQA 及完整 SpeechBERT 內容。

## 四組算例
S01 固定 Q/K/V，只更新輸入轉換 B，列出 attention、梯度、更新與 loss。
S02 兩段原音各兩個 view，四個 anchor 的 NT-Xent 全部候選，以及重建 L1。
S03 同一份排名計算 @1、@10、@100、MRR。
S04 WER 百分點、相對下降與 accuracy 百分點。

notebooks/ 有預設與改參數兩份 Notebook，各 5 個程式格且保留執行結果。
Python 程式使用 NumPy 與 CPU PyTorch；畫圖另用 Matplotlib。
在本資料夾執行：
    python assets/labs/ml2022_pptx_notes/ml2022_pptx_notes.py --input assets/labs/ml2022_pptx_notes/data/input-default.json --output result.json

要改數字，修改 data/input-custom.json，或在 Notebook 載入 config 後修改矩陣與溫度。
S01 是單層二維注意力例子；S02 的 toy 溫度和 L1 平均方式明列於正文及輸入。

## 原始來源
sources/pptx/：兩份課堂原始 PowerPoint。
sources/pdf/：原生 PowerPoint 匯出的完整 PDF。
sources/papers/：新增內容依據的原論文及相關章節所用原文。
sources/text/：全文與講者備註。
sources/notes/：逐頁對照、來源閱讀、數值與呈現紀錄。
assets/slides/：87 張完整原投影片。
點圖可放大，按原始尺寸可看表格小字；音訊可直接播放。
