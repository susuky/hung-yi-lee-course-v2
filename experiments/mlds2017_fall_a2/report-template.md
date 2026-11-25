# A2 報告：把模型的選擇與結果說清楚

原作業要求中文、最多四頁。下面沿用投影片的六分報告項目；填入自己的實跑數字時，一起記下資料年份、切分、checkpoint 選擇與解碼設定。配套的實際重算表在 notebook-output/measured-results.json。

## 1. Seq2seq 模型與方法（2 分）

用一張圖交代：

```mermaid
flowchart TB
  V["編碼：80×4096 → 80×128"] --> R["紅色 LSTM"]
  ZR["解碼：零向量"] --> R
  R --> G["綠色 LSTM"]
  ZW["編碼：零詞向量"] --> G
  W["解碼：上一詞 embedding"] --> G
  G --> O["下一詞 logits"]
```

說明 BOS、EOS、PAD 各在哪裡出現，以及 input／target 的右移對應。用自己的話解釋：

- 紅色、綠色各有一組參數，如何在編碼與解碼之間沿用？
- training 的上一詞從哪裡來？testing 的上一詞從哪裡來？
- 哪些 token 進 cross entropy？句子長度不同時怎麼放進同批？
- 怎麼把多條合理字幕輪流給模型看？

附一個真實例子：影片 ID、reference、模型預測、逐詞 input／target。Notebook 第 2、3、5 節提供可直接追的資料。

## 2. Attention 怎麼做（1 分）

本配套 general attention：

- memory 是綠色 LSTM 編碼出的 80 個 hidden states。
- score 是 decoder hidden 和各位置的 W_a h_s 內積。
- 對 80 個位置做 softmax，得到 alpha。
- context 是 memory 的加權平均。
- context 與當前 decoder hidden 串接，經線性層、tanh 再預測下一詞。

標出每個 tensor 的形狀，選一個生成詞，列出權重最高的時間位置。用 attention_toy 的三位置例子驗算 softmax、context 與 score 梯度。

## 3. Seq2seq 與 attention 的比較（1 分）

把相同資料、epochs、選模指標與解碼設定的兩組放在一起。若比較不同設定，另開一張表，讓每一列的變動明確可讀。

| 模型 | epochs 預算 | development 選模指標 | 選中 epoch | test 新 BLEU-1 | test 舊 BLEU-1 | 不同句子數 |
|---|---:|---|---:|---:|---:|---:|
| S2VT |  |  |  |  |  |  |
| Attention |  |  |  |  |  |  |

至少挑三個有差異的影片例子。可從鋼琴、狗與藍球、倒米開始，把原幀、reference、兩模型句子放在同一排。寫清楚哪些名詞、動作或關係改對了，哪些地方仍然含糊。

再放一張 matched／shuffled 表：

| 模型 | 影片配對 | BLEU-1 新 | BLEU-1 舊 | 輸出改變幾支 |
|---|---|---:|---:|---:|
| S2VT | matched / shuffled |  |  |  |
| Attention | matched / shuffled |  |  |  |

從逐支輸出說明模型使用了多少影片訊息。固定句子高分的原因，可以接上 clipped count 與 BP 的實算。

## 4. 改進的方法（0.5 分）

選一個具體假設，再寫清楚你改了什麼。例如：

- Beam 3 讓前一步機率較低、後面較合理的句子保留下來。
- Length alpha 改變短句與長句的排序。
- Scheduled sampling 逐步降低餵真實詞的比例，讓模型練習接續自己的輸出。
- 改 checkpoint 選擇指標，觀察固定句子與內容差異。

一次固定其他條件。資料版本、seed、epochs、hidden、選模規則與解碼參數都列出來。

## 5. 為什麼採用這個方法（0.5 分）

從你觀察到的錯誤出發，解釋改動如何作用。例如 beam 保留被 greedy 提早刪掉的候選，scheduled sampling 讓訓練接到自己的輸出，length alpha 則改變不同長度的排序。把這個理由連到實際句子或計算步驟。

## 6. 實驗結果與設定（1 分）

先把改動前後的結果放在一起：

| 設定 | test 新 BLEU-1 | test 舊 BLEU-1 | 平均詞數 | 不同句子數 |
|---|---:|---:|---:|---:|
| 原設定 |  |  |  |  |
| 改動後 |  |  |  |  |

挑一個改好和一個改差的例子，追到生成詞或評分步驟。若分數上升但內容沒有更準，說出分數是如何上升的；若分數下降但某些動作詞更準，也把該影片的 references 與 clipped counts 列出來。

### 設定表

| 項目 | 本配套可用的對照值 | 你的實跑 |
|---|---|---|
| 資料 | 官方 MLDS 2018 HW2-1 |  |
| split | 1300 train / 150 dev / 100 test |  |
| 字幕 | 21735 / 2497 / 1674 |  |
| seed | 20171028 |  |
| feature | 80×4096，模型 float32，無額外 scaling |  |
| 詞表 | train only，min count 3，實際 2725 |  |
| hidden / embedding | 128 / 128 |  |
| dropout | 0.1 |  |
| optimizer | Adam 0.001 |  |
| batch size | 16 |  |
| gradient clip | 5 |  |
| teacher probability | 全程 1，或列出排程 |  |
| epochs / updates | 40 / 3280；200 / 16400 |  |
| 選模 | largest dev new／old BLEU-1，平手取較早 |  |
| 解碼 | greedy；beam 3，alpha 0／0.7 |  |
| 執行版本 | requirements.txt、training.json |  |

## 完成後對照

讀完報告的人，應該能從設定表重做同一組結果，從影片例子理解錯在哪裡，從公式與程式看懂你改了哪一段。最後把原作業指定的 hw2/report.pdf、README、訓練／預測程式、權重取得方式與入口腳本對齊；原投影片第 36–40 頁保留歷史提交要求。
