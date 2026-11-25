# 語言模型：逐步演算與三模型實跑

先開啟完整講義，再依需要重跑 Notebook。四本都提供最前面的 CONFIG，使用 Run All 從頭重算。

| Notebook | 內容 |
| --- | --- |
| language-modeling-fall-2015-math.ipynb | 預設 16 組算例 |
| language-modeling-fall-2015-math-custom.ipynb | 自訂 16 組算例 |
| language-modeling-fall-2015-training.ipynb | 預設 softmax、class、NCE 訓練 |
| language-modeling-fall-2015-training-custom.ipynb | 自訂三模型訓練 |

Notebook 位於專案根目錄的 notebooks。把 notebooks 與 assets 一起保留在完整離線包內，程式會向上尋找 assets/labs/lm_fall_2015/lm_fall2015.py。

## 程式與資料

- lm_fall2015.py：所有小算例與 RNN forward、BPTT、三種輸出 loss。核心只用 Python 標準函式庫。
- plot_training.py：從保存的訓練紀錄畫圖。
- preprocess_example.py：小說文字前處理範例。
- results-default、results-custom：完整設定、數值與每次參數更新。
- notebook-runs：Notebook 真正重跑後寫入的結果。
- figures：講義使用的訓練曲線。

Notebook 使用 pandas、matplotlib、IPython／ipykernel。已執行的版本保留所有輸出。以 Jupyter 開啟後，選擇備有這些套件的 Python 核心即可。

## 完整訓練

兩句訓練資料為 the dog ran、the cat jumped；每句包含 EOS，共八個真實 token。每次完整讀兩句，loss 與梯度先加總再除以八。每句 h0=0，hidden 使用 sigmoid，完整四步 BPTT，普通梯度下降。

預設 H=3、180 次更新、學習率 0.5、NCE k=3；自訂 H=4、120 次更新、學習率 0.3、k=5。兩者固定 logC=ln(6)。noise 依訓練 unigram 有放回地抽樣，允許重複和抽中目標字。

每種模型的 CSV 都保留全部參數：

update, parameter, before, gradient_mean_per_token, learning_rate, after

training-results.json 另保存每次 loss、完整正規化的 PPL、所有 NCE noise draws、初始與最後參數，以及最後逐字分布。六份原始 CSV 共 61,080 列。

## 以命令列執行

在專案根目錄執行：

    python assets/labs/lm_fall_2015/lm_fall2015.py --output assets/labs/lm_fall_2015/my-run
    python assets/labs/lm_fall_2015/lm_fall2015.py --custom --output assets/labs/lm_fall_2015/my-custom-run
    python assets/labs/lm_fall_2015/lm_fall2015.py --fixed-only --output assets/labs/lm_fall_2015/my-math-run

想改更多參數時，在 Notebook 的 CONFIG 直接設定，例如 train_hidden、train_eta、train_updates、train_noise_k。設定會與結果一起保存。

## 曲線的量測時點

PPL：x=0 是初始模型，後續每點在更新後量；三模型均使用完整正規化的語言機率。

訓練 loss：在更新前量；NCE 每次重新抽樣，因此抽樣目標會起伏。

重組句子 the cat ran、the dog jumped 未加入訓練梯度，最後另列其 PPL。

## 原典

完整講義保留 Fall LM 21 頁、連結的句子填空作業 41 頁、Chen NCE 五頁、Mikolov 指定章節及 Hinton 補充來源。教學程式的小模型設定與原論文的大型實驗均分別列明。
