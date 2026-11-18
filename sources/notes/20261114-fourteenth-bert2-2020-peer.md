# BERT family 2020：完整獨立互審
審查者：/root/fifth_kd_resume
主片：Bywo7m6ySlk
講義：bert-family-2020
草稿：sources/notes/20261114-fourteenth-bert2-2020-lesson.json

## 結果

全文、來源、原圖、實算、題解與已執行 Notebook 通過。60 節、60 題均已逐項讀完；37 張採用原幀及 8 張實算圖已逐張原尺寸檢視。需修項已由作者改回並讀回驗收。

## 獨立數值

另寫 NumPy float64 的 embedding、Q/K/V、attention、GeLU、LayerNorm 與輸出頭，依保存參數重建三路 encoder、generator、MLM、RTD 及全部 frozen probes；共享梯度另以 functional Torch graph 核對。合計 1,642 項、23,513,117 個值通過，最大絕對差 1.2086487e-5。固定權重與原訓練輸出保持原樣。

範圍包括原始 UD 選句、詞表與 3,072／256／256 切分、全部 1,200 步的 batch／mask 計畫、初始與最終 forward、三路 probe 的全部 split logits／CSV／混淆矩陣、MLM 已知詞和 UNK、固定 unigram 與最終 generator 的兩套 RTD、XLNet 24 種機率分解及雙流 Jacobian、SpanBERT 邊界梯度、MASS／BART 目標、五詞 BCE、Quick-Thought 與共享 embedding 梯度。

共享範數使用原 float32 reduction 時為 9.7508478；保存梯度轉 float64 後的範數為 9.7510635。逐元素重建和加總關係相符，差異來源為 reduction 精度，正文已明列原 float32 數值。

## 資料與結果解讀

原始 UD train/test 有一筆相同評論，本次 train reviews-346960-0001 與 test reviews-187163-0003 都被抽中。獨立報告保留實際七詞與 ID，另從保存預測移除 test 該筆，只重新評分。MLM 詞性結果從 2,292／4,095 變成 2,290／4,088，三路排序維持；正文已列完整敏感度表。

MLM 195 個正確目標中的 140 個為 UNK，已知詞為 55／593；固定 RTD 的 82.4908% 整體準確率對應 7／709 換字召回，低於全部猜原字的 82.6862% 準確率。最終 generator 題目另計 686 個真換字、13 個找出，兩組題目的分母與錯誤保留清楚。資料、實際失敗、固定終點和 dev 監看條件均與程式相符。

## 完整來源閱讀

主片 152 段 local ASR 全文已讀，並對 XLNet 2284–2388 秒關鍵段再次核讀；沒有以文字閱讀宣稱直接聆聽。共享 Train(v8) PDF／PPTX 共 80 頁及 relationship-resolved 的 29 份非空 notes 已完整讀取。

19 篇原論文共 295 頁全文已讀：BERT 16、ELMo 11、UniLM 14、ELECTRA 18、SpanBERT 13、XLNet 18、BART 10、MASS 11、RoBERTa 13、CoVe 12、ULMFiT 12、Chinese WWM 8、Baidu ERNIE 8、Quick-Thought 16、Skip-Thought 11、StructBERT 9、清華 ERNIE 11、ALBERT 17、T5 67。T5 本機為 JMLR 21 (2020) 排版、arXiv v4 (2023-09-19)；作者讀取範圍與課堂 T5/C4 介紹及延伸 sentinel 例子已區分。

已核對原論文條件，包括 CoVe 英德翻譯／凍結用法、ELMo 兩方向參數、ULMFiT 三階段、BERT 十份 static mask、SpanBERT 幾何取樣／外側邊界／SBO、XLNet 兩流前一層狀態及 partial prediction、MASS 只重建片段、BART 零長度插入、UniLM 四種模式比例、ELECTRA 抽回原字的 ID 標籤與共享梯度、Skip-Thought 前後句、Quick-Thought 候選 softmax、NSP／SOP／StructBERT 差異、兩篇 ERNIE 的不同資訊路徑，以及 T5 名稱與 sentinel。

## 圖文與格式驗收

原幀與正文已對照，包括 GPT 原圖 query/key 軸、Batman 人類模仿的揭曉、WWM 原圖實際詞例、XLNet 在不同條件集合下預測同一個「學」、MASS 單一 D 的課堂示意、ELECTRA YES 與實作 real 標籤、NSP／SOP 與課尾 Audio BERT。作者已修正圖中未出現內容或動畫位置的描述。

HTML 內三處小於號已透過共用 eq helper escape；獨立解析確認原 TeX 與 DOM 文字逐字一致，再使用專案 KaTeX 檢查 19 式，零錯誤。45 張圖片尺寸與 alt、81 個本機引用、18 張可鍵盤捲動表格、2 個可鍵盤捲動程式區均通過。

Notebook 共 43 格、21 個程式格，execution count 為 1–21，沒有 error output；所有文字、程式與保存輸出均已讀。正文的跟做位置對得上：第 10 程式格預訓練，第 12 程式格 probe；30% 遮罩實驗從第一格設定後由第二格重跑，另設輸出目錄。

## 交付

- 獨立數值：同 prefix -peer-numerics.json
- 跨切分重複句：同 prefix -peer-overlap-sensitivity.json
- 完整閱讀與原幀清單：同 prefix -peer-reading.json
- HTML、KaTeX、圖片與路徑：同 prefix -peer-format.json

本篇來源完成範圍為 Bywo7m6ySlk；同列第一講、2019 補充與作業依各自 claim 整合。
