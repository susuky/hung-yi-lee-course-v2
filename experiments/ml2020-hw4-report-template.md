# HW4 Report

學號：　系級：　姓名：　
Collaborators（學號與姓名）：

## 1. RNN 架構、word embedding、學習曲線與準確率（1%）

列出切分方式與樣本數、tokenizer、詞表大小、PAD／UNK、句長、embedding方法與維度、是否更新embedding、LSTM層數／hidden size、readout、dropout、loss、optimizer、learning rate與epoch。插入learning curve，寫出所選checkpoint的epoch與正確句數／驗證總數。

## 2. BOW＋DNN與RNN的兩句分數（2%）

A：today is a good day, but it is hot
B：today is hot, but it is a good day

| 模型 | A正面分數 | B正面分數 | B−A |
| --- | ---: | ---: | ---: |
| BOW＋DNN |  |  |  |
| RNN |  |  |  |

記錄切詞後的完整token與BOW計數。交代模型的eval模式，以及你輸出的是單sigmoid正面分數，或兩類softmax的正面那一格。由實際輸出解釋詞頻、詞序與模型學到的反應。

## 3. 改進方式與前後差異（1%）

| 實驗 | 唯一改動 | 原設定正確率 | 新設定正確率 | 百分點差 |
| --- | --- | ---: | ---: | ---: |
|  |  |  |  |  |

保留相同切分；說明改動如何影響輸入或學習，配上實際結果。半監督學習留給第四題。

## 4. Semi-supervised learning（2%）

描述初始有標籤數、unlabeled來源與數量、teacher的checkpoint／epoch、正負門檻、實際選入的正負數量、pseudo label loss權重、重新訓練策略、optimizer與更新次數。

| 設定 | 最高驗證正確率 | 所選epoch |
| --- | ---: | ---: |
| 原teacher |  |  |
| 等更新次數，只用人工標籤續訓 |  |  |
| 加入pseudo label續訓 |  |  |

附上三條比較資訊：起點teacher分數、兩支續訓曲線、最後選用哪個checkpoint與原因。官方範本建議有標籤資料降到20,000筆以下，方便觀察半監督學習的影響。

完成後依原年度要求輸出為report.pdf。
