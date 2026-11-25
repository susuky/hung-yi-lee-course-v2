# HW4 五題回答：用實際保存模型完成一次比較

這份回答沿李宏毅 ML2017 Fall 原 Report 的五個題號整理。數字來自本包保存的實際訓練；從原有標籤檔取 20,000 筆訓練、4,000 筆 validation、4,000 筆 heldout，另取 20,000 句無標籤池。所有 split 的原始列索引、文字和標籤都在 [raw-subsets.json](../labs/hw4-2017fall/training/raw-subsets.json)。

原題見 [Report.pdf](../../sources/pdf/ml2017-fall-hw4-report.pdf) 與 [25 頁官稿](../../sources/pdf/ml2017-fall-hw4-slides.pdf)。原報告建議三頁；以下把比較條件與結果完整展開，方便你按題目取用。

## 1. RNN 的架構、超參數與訓練表現

**Collaborators（學號、姓名）**：＿＿＿＿＿＿＿＿


一句話先轉成詞索引，再查 embedding、沿時間走過 LSTM，取最後 hidden，送進分類層。這次架構是：

- 詞表 6,000 列，其中索引 0 為 PAD；embedding 維度 32。
- 句長 40，前補 PAD、過長時從前面截斷，保留最後 40 個已知 token。
- LSTM hidden 維度 48；Dense 32 + ReLU；最後一個 logit，經 sigmoid 得正面機率。
- 共 209,345 個參數。PyTorch LSTM 採 sigmoid gates 與兩組 bias。
- PAD 的 embedding 列可訓練，沒有 mask；40 個位置都會參與循環。
- Adam 學習率 .001、batch size 128、6 epochs，942 次更新。Dense kernel 的 L2 係數 .0001；梯度範數裁切上限 5；dropout 為 0。
- 每個 epoch 重新排列 training。keep 與 drop 共用初始權重、詞表和 6 次排列；split、詞表和初始化 seed 為 17。

原 TA 骨架的規模則是 embedding 128、LSTM 512、Dense 256，4,004,353 個參數；Keras 2.0.8 的 recurrent gates 預設 hard sigmoid，input dropout .3、Dense 後 dropout .3、Dense L2 .1。原碼先把文字轉序列，再取最前 10% 為驗證。本次小型重現先完成切分，再只用 training 建立詞表。兩份設定可分別在 [原 TA 程式](../../sources/code/ml2017-fall-hw4/RNN_model-2017.html) 與 [config.json](../labs/hw4-2017fall/training/config.json) 逐項對照。

保留標點的基礎 RNN，validation 最佳也恰好是最後 step 942：train 81.975%、validation 74.775%、heldout 74.025%。全部模型如下；每列使用該模型依 validation accuracy 選出的 best，平手保留較早 checkpoint。

| 模型 | best step | train accuracy | validation accuracy | heldout accuracy | heldout BCE |
| --- | --- | --- | --- | --- | --- |
| rnn-keep | 942 | 81.975% | 74.775% | 74.025% | 0.546946197 |
| rnn-drop | 785 | 80.910% | 74.400% | 72.750% | 0.556121695 |
| bow | 314 | 82.330% | 76.950% | 75.800% | 0.510673622 |
| rnn-semi | 550 | 85.225% | 75.400% | 73.450% | 0.613748524 |
| rnn-control | 400 | 85.470% | 75.675% | 73.400% | 0.581095228 |

曲線與逐筆輸出保存在 [training](../labs/hw4-2017fall/training/summary.json)。例如 drop 的 best 是 step 785，last 是 942；best heldout 72.75%、last 73.125%，但選模仍照 validation 執行。把 best 和 last 同時保存，就能回看「訓練停在哪裡」與「驗證挑哪一點」。

## 2. Bag-of-Words 架構與訓練結果

**Collaborators（學號、姓名）**：＿＿＿＿＿＿＿＿


BoW 使用同一個 training-only 詞表，對完整句子累加詞頻，輸入 6,000 維 count vector，接 Dense 32 + ReLU，再接一個 logit。共 192,065 個參數；使用相同的 split、epoch 次數、batch size、Adam 與 Dense L2。

BoW 在 step 314 得到最佳 validation 76.95%；此時 train 82.33%、heldout 75.8%，heldout BCE .510673622。這次整體 heldout accuracy 由 BoW 最高，4,000 筆中答對 3,032 筆。接著看第三題的相同詞袋句子，可以更清楚看見表示法對個別輸入的影響。

## 3. 原題兩句的正面分數

**Collaborators（學號、姓名）**：＿＿＿＿＿＿＿＿


原題指定：

1. today is a good day, but it is hot
2. today is hot, but it is a good day

| 模型 | 句 1 的正面機率 | 句 2 的正面機率 |
| --- | --- | --- |
| rnn-keep | 0.408834398 | 0.717460697 |
| rnn-drop | 0.422554082 | 0.781378014 |
| bow | 0.607683071 | 0.607683071 |
| rnn-semi | 0.440368562 | 0.741926927 |
| rnn-control | 0.357774927 | 0.574863629 |

兩句的詞頻向量完全相同，因此同一個 BoW 對兩句都輸出 .607683071。保留標點的基礎 RNN 依序輸出 .408834398、.717460697；循環狀態沿不同詞序更新，最後接到的分類輸入不同。

Notebook 的 QUERY_TEXTS 可直接換句子，會同時列 token、已知詞 ID 和五個模型的機率。完整模型仍要搭 heldout 結果看：這次 BoW 的整體 accuracy 較高，而 RNN 在這個轉折例子產生不同分數。

## 4. 標點符號的比較

**Collaborators（學號、姓名）**：＿＿＿＿＿＿＿＿


keep 與 drop 使用同一個詞表、初始化及 training batch 順序；drop 在編碼時移除非英數標點 token。兩者都依自己的 validation 選 best。

- keep：heldout 2,961/4,000 = 74.025%。
- drop：heldout 2,910/4,000 = 72.75%。
- 保留標點版多答對 51 筆，差 1.275 個百分點。

三句直接重推的例子：

| 句子 | keep | drop |
| --- | ---: | ---: |
| this is good ! | .958596521 | .853975155 |
| this is good ? | .898177396 | .853975155 |
| this is good | .920122030 | .853975155 |

drop 轉出的三個索引序列相同，所以三個分數相同；keep 讓驚嘆號、問號及沒有尾標點各走自己的狀態路徑。另對 256 筆 heldout 做移標點診斷，keep 有 12 筆決策改變，drop 為 0。這組比較的原始機率都保存在 [diagnostics.json](../labs/hw4-2017fall/training/diagnostics.json)。

## 5. Semi-supervised 方法、結果與對照

**Collaborators（學號、姓名）**：＿＿＿＿＿＿＿＿


從 keep 的最佳模型開始，對固定的 20,000 句無標籤池算正面機率。每輪重選 p<.1 或 p>.9 的句子，分別配上 0 或 1；剛好 .1/.9 不入選。這些 pseudo labels 和原有真標籤拼在一起，進行 200 次更新。三輪共 600 次，每 50 次做 validation。

每輪開始先恢復該組依 validation 選出的最佳 weights 與 Adam state；基礎 RNN 的 validation 分數也納入候選。這是本篇現代實驗的規則。原 TA 骨架每輪 fit 2 epochs、只回載 weights，新的 ModelCheckpoint 從 −∞ 起步，未預先納入基礎模型的驗證分數；講義另外把這段 callback 行為拆開手算。

三輪 teacher step 依序 0、150、400；入選數為 5,819、9,054、10,201。每輪都重新預測原母池，先前 pseudo 集合不會作為新的無標籤資料累加。

另設 control：同一起點、相同三輪/600 次更新及回載規則，繼續只用原真標籤。結果：

- semi best step 550：validation 75.4%、heldout 73.45%，比基礎 keep 少答對 23 筆。
- control best step 400：validation 75.675%、heldout 73.4%，比基礎 keep 少答對 25 筆。
- semi 與 control 的 heldout 正確數只差 2 筆。

高信心數量也一起檢查。基礎 keep 在 heldout 有 1,150 筆 p<.1 或 p>.9，其中 1,024 筆正確，89.043%；semi 增到 2,053 筆，其中 1,749 筆正確，85.192%。模型更常給極端分數，實際命中率反而下降；這次資料與更新設定下，pseudo labeling 沒有帶來 heldout 改善。

原題要求 RNN，因此正式測試輸出先限 RNN 候選，再按 validation 選 control step 400。BoW 的較高分保留作第二題比較。完整 200,000 筆官方測試已產生 id,label CSV；正面 92,845 筆、負面 107,155 筆，沒有使用官方測試標籤選模型。

## 可以直接接著做的實驗

在 Notebook 改 PSEUDO_THRESHOLD，先看入選數與正負比例；改 DECISION_THRESHOLD，看分類決策、混淆矩陣及 CSV 如何改變。需要比較 pseudo 訓練本身時，再使用完整訓練程式建立新的 run，保留同樣 split、teacher 與 optimizer 回載規則。

- [完整 Notebook](../../notebooks/20261121-ml2017fall-hw4.ipynb)
- [訓練／推論程式](../labs/hw4-2017fall/sentiment_lab.py)
- [兩參數 CLI](../labs/hw4-2017fall/hw4_cli.py)
- [原始實驗結果](../labs/hw4-2017fall/training/summary.json)
