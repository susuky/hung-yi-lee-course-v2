# HW8 Seq2seq 2020：分析資料獨立互審

狀態：passed。審讀 /root/resume_transfer_peer_rl18。

已完整讀取 analysis、主模型與 decode 程式，使用保存的 result／history／training／tape／selected 權重獨立核算。共 863 組比較、3,731,076 個值；71 個分析陣列全部涵蓋，共 60,632 個陣列值，零失敗。

## 已核算內容

- 六路線、三種子共 18 組的選模輪次、參數量、各 split 統計、樣本標準差與歷史曲線。
- 全部保存預測對原始中文參考的 BLEU1，以及來源句長三組的平均。
- 每個種子的配對資料順序與 teacher coins；從每句實際長度重算全部更新的 eligible／teacher token 數量及四種 schedule。
- 固定實句的分詞、映射參考、預測與分數；beam 1／2／4／8 的統計與驗證集選擇。
- 五條單句解碼軌跡的 reset-after GRU 前向、token log probability、累加值、attention 與 hidden。
- 一條 K8 搜尋軌跡的每一步全域選枝，含 parents、tokens、scores 與 finished。

單句前向以顯式 float32 矩陣運算重寫 GRU，未呼叫作者模組或 GRU 類別。實際最大 trace 差值為 2.03400850296e-06；離散 token、parent、finished 選擇全部一致。

## 保留的結果

三個配對種子的 attention 相對 fixed 測試 BLEU1 差依序為 −0.00132965579009、+0.01527741044536、+0.02004268141651。第一個種子的下降保留。

驗證句 10 是最早符合條件的 beam 範例。來源為 “we are going to leave tomorrow .”，參考為「我們 明天 要 離開 。」。K1 的「我們 明天 要 去 哪裡 。」BLEU1 為 2/3；K8 的「我們 明天 回家 。」為 0.6191984998215584。K8 的 log probability 較高，輸出較短。

同句 K1 的保存 batch log probability 為 −7.338855743408203，作者逐句重算為 −7.338852344779298，獨立顯式 GRU 為 −7.338851391104981。K8 對應為 −5.925141334533691、−5.925140866544098、−5.925139197614044。原值全部保留，完整差值列於 JSON。

## 執行紀錄

第一版核算器在內圈重複解壓同一 NPZ member，原程序已確認 timeout、沒有完成輸出。第二版只改為首次讀入後共用，原數學與比較條件相同；process 56a04827f86c4a2a8f7ab993f79151f4 已實際 exit 0。作者模型、訓練及分析輸出均保留，新增訓練 0。

完整記錄：20261116-thirtyfifth-seq2seq-hw8-2020-peer-analysis-review.json。
執行記錄：20261116-thirtyfifth-seq2seq-hw8-2020-peer-analysis-execution.json。
