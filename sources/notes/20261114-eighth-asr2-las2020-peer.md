# ASR 2／Listen, Attend, Spell：獨立互審

結論：通過，可整合。互審對象是 `sources/notes/20261114-eighth-asr2-las2020-lesson.json` 的 44 節正文、44 題，以及來源、程式、保存權重、Notebook、原幀與八張實算圖。作者最後一批修正已重新讀取驗收，沒有待修項目。

## 完整來源與課程範圍

已完整核讀影片 `BdUeBa6NbXA` 的 118 段本機 medium ASR，時間由 0.21 秒延伸至 3440.94 秒；影片全長 3441.13 秒。共用 ASR v12 的 79 頁文字與依 relationships 對應的 27 份非空 PPTX 備註已讀，本課的內容範圍為第 18–49 頁。

六篇論文共 48 頁均已全文閱讀：Chan 16 頁、Chorowski 9 頁、Bahdanau 8 頁、Chiu 5 頁、Peddinti 5 頁、Lu 5 頁。重要的版本與實驗條件已在正文交代：

- Chan 的原模型使用 pyramidal BiLSTM、兩層 LSTM speller 與 content attention；教學模型採 BiGRU、一次相鄰串接後投影、additive attention。兩者的 context 流向均可對上原文。
- Bahdanau v2 的圖 2 列平均或隔框取樣，§5.2 實際採上方兩層 subsampling，時間長度縮減四倍。該版本的實驗為 WSJ 81 小時。
- 官方第 43 頁下方的 Switchboard 38.8% 出自 Lu 2015 的 Table 2：300 小時訓練、29,877 項單字詞彙表、左右各五框拼接、feature step=3、無外部 LM。正文已連到 Lu 原文，來源歸屬正確。
- Chorowski 的 18.7→17.6 是 TIMIT phone error rate；location history、smooth focus 與長序列分析的條件符合原文。
- Chan 的 10.3/12.0 clean/noisy WER 同時使用固定 10% model sampling 和外部 LM rescoring；正文保留完整 Table 1 的對照設定。
- Chiu 的 0.4 GB／7.2 GB 是 first-pass 大小；兩個系統另做 second-pass rescoring，原文另記 80 GB 的第二階段模型。12,500 小時資料、wordpiece、multi-head、sampling、minimum-WER 與 LM 的條件已列明。
- 台語範例保留原投影片的 Accuracy=62.1% 標籤；影片與頁面沒有給出評分公式。四個文字例子與正解逐一對上原幀。經典 LAS 的全句解碼時機也和 Chiu 結論相符。

## 獨立數值與保存權重

數值紀錄：`sources/notes/20261114-eighth-asr2-las2020-peer-numerics.json`。重算程式：`.qa/20261114-eighth-asr2-peer-numerics.py`。

共 128 項檢查、106,967 個數值，全部通過。以保存的 state_dict 寫出 GRU 的 reset、update、candidate 方程，逐時間位置重建雙向 encoder、pair projection、GRUCell decoder、additive attention、teacher-forced forward、greedy 與 beam=3。這次核對直接使用保存權重及 synthetic-data.npz，沒有重新訓練或覆寫作者輸出。

手寫 gate forward 與 PyTorch 原 forward 的 float32 logits 最大絕對差為 1.1742115020751953e−5；attention 最大差為 5.066394805908203e−7。三組資料的全部輸出序列、編輯距離、結束狀態與範例 attention 均重現。

| 資料 | 整句正確，含 EOS | 編輯錯誤／參考字母 | Token error rate |
| --- | ---: | ---: | ---: |
| 訓練 512 句 | 512／512 | 0／1772 | 0% |
| 同長度測試 128 句 | 116／128 | 12／438 | 2.7397% |
| 較長字串 64 句 | 9／64 | 107／455 | 23.5165% |

獨立核對還包含以下內容：

- 模型參數逐組合計為 12,725。奇數長度的末端配零、有效 memory 長度、padding mask，以及把無效輸入改為大數後的有效 forward 都符合實作。
- 三組資料的種子與長度範圍相符。測試有 86 筆字串在訓練出現，另外 42 筆未出現；前者 83 句全對、3 個編輯錯誤，後者 33 句全對、9 個錯誤。新特徵由各組獨立資料種子重新產生。
- 程式每 100 步監看 test，固定在 1200 步結束並保留最後權重。正文保留第 1000 步 117／128 與最後 116／128 的差異。
- 保存模型的 beam=3 與 greedy 在全部 128 筆測試上輸出相同。手算樹則重現 ABB=.216、BBB=.324；八條路徑、補入的 .5/.5 分支與 EOS=1 條件均對上。
- 四位置 attention 的 energy、softmax、context、padding 分走 53.09% 權重的例子，以及解析梯度、autograd、獨立有限差分相符。
- 兩步 teacher forcing 小例的正確 token 機率為 .995569，argmax feedback 為 .029850。僅微分 L2 時，第一步 logits 沒有該條可微連線；第一步 hidden state 經 recurrent 路徑保有梯度。
- Location 小例的 cross-correlation 核方向、.812988 的主峰與左側 .152623 的總權重正確；正文已明寫固定參數與 soft 偏好。
- 八點 downsampling、pair 順序、dilation／stride，以及 AAA→triple a 的 2／4=50% WER 均已獨立重算。

## 原幀、實算圖與 Notebook

以原尺寸看過 56 張候選原幀，包含全部 36 張採用幀。採用秒數為：

100、150、225、275、315、415、635、765、815、875、950、1115、1205、1245、1320、1405、1495、1580、1705、1880、2015、2075、2150、2305、2345、2500、2640、2685、2805、2905、2980、3160、3200、3280、3348、3410。

八張實算圖也逐張原尺寸核對。最後第 07 圖的字母標籤已移入上方 panel，與標題分開；CAADB 的第一個 C 在 memory 0 的峰值已由正文連回雙向上下文。第 08 圖的長句例 ACDACB→ACABC、三組指標與參考字母分母均符合保存輸出。

Notebook 的 38 格全部讀完，18 個 code cells 的 execution count 為 1–18，0 errors。最終作者執行紀錄為 57.2339914 秒；程式、Notebook 與正文的資料、權重、圖表輸出路徑一致。`--reuse-trained`、`run(steps=300)` 與後續重畫入口均能在程式中找到，參數控制實際訓練步數。

## 題目與格式

44 題的選項、答案索引與題解全部逐題閱讀。特別核對 EOS／BOS 的時序、兩種 softmax 的軸、12／438 與 12／128 的不同分母、GRUCell 7104 參數、27 框→14 個 memory、sampling 與模型大小的來源條件。

獨立格式紀錄：`sources/notes/20261114-eighth-asr2-las2020-peer-format.json`。

- 44 張圖片的實際尺寸與 HTML 宣告一致，全部有 alt；首張 eager／high。
- 36 個原幀秒數與 YouTube 時間連結一致。
- 57 個不重複的本機連結存在；相關的 ASR1、ASR3、HW1 lesson ID 與各自 claim 一致。
- 10 張表有 caption 與可鍵盤聚焦的捲動容器；4 個 pre 可鍵盤聚焦。
- 最終 75 條公式由專案內 KaTeX 解析，0 errors。全文及 HTML id 無重複，題目答案索引均有效。

## 最後修正驗收

作者已完成並重新讀取確認：

1. CAADB 範例寫為「索引 8（從 0 起算）」。
2. Location 小例改寫為固定參數形成的偏好。
3. 第 275 秒原幀 alt 的文字位置改為「旁邊」。
4. 第 15 題明列直接更新 energy 的條件，題解區分共享 matching 參數收到各位置梯度的實際情況。
5. 第 22 節與第 22 題解改為 L1「提供 logits 的梯度」。
6. GRU 用語改為 reset gate、update gate 與 candidate 三組參數；context 的跨步描述改成自然文字。
7. 真實語音對齊的原論文定位改為第 7 頁 Figure 2 與 §4.1。

正文、題目、來源和數值互審已完成。桌機、手機呈現與正式課程整合由 root 接續處理。
