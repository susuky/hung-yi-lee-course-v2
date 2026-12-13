# Policy Gradient、SeqGAN 與聊天機器人跟做

原課是李宏毅 MLDS 2017 Spring，2017 年 5 月 19 日。這份跟做包含九組可以逐項重算的有限分布例子，以及已實際完成的 LSTM／CNN SeqGAN 訓練。

## 執行

在本資料夾安裝依賴，再開 Notebook：

    python -m pip install -r requirements.txt
    jupyter lab companion.ipynb

companion.ipynb 從第一格執行到底，會重算公式、載入現有權重、重播 rollout、重畫九張圖，再用 NumPy logsumexp 獨立核對保存的結果。若想重新訓練全部四條路線：

    python train.py
    python mechanics.py
    python plots.py
    python reproduce.py

這次訓練使用 CPU、一個 torch thread，實際花費 117.6005 秒。保存的環境是 torch 2.15.0+cpu、NumPy 2.5.4；完整訓練參數與版本也在 outputs/training.json。

## 檔案

| 檔案 | 用途 |
|---|---|
| mechanics.py | 九組公式與完整列舉算例 |
| train.py | 固定 oracle 資料、共同預訓練、四條路線 |
| plots.py | 從實際結果生成九張圖 |
| reproduce.py | 重播樣本、獨立 NLL／n-gram 統計、D 與 rollout 重算 |
| companion.ipynb | 逐步閱讀與實作；保存執行結果 |
| outputs/mechanics.json | 九組計算的完整數值 |
| outputs/training.json | 所有設定、每個 epoch／round 的 loss、reward 與評估 |
| outputs/data.npz | 4,096 train、1,024 valid、4,096 test |
| outputs/generated.npz | 預訓練與四個分支各 4,096 句 |
| outputs/evaluation-arrays.npz | 每句 NLL、unigram 與 bigram 頻率 |
| outputs/weights/ | Oracle、共同起點、四個 G 與各自 D 的權重 |
| outputs/figures/ | 九張可匯出的 PNG |
| outputs/reproduction.json | 從保存權重重算的結果 |

## 九組計算

1. Teacher forcing：逐字 cross entropy、整句機率、EOS／PAD mask 與平均單位。
2. Score function：解析梯度、autograd、中央差分、baseline 變異、有限 batch 的 softmax 機率競爭。
3. Credit assignment：四條二步序列完整列舉；整句 R 和逐字 Q 的期望相同，根節點變異下降；rollout 平均的變異。
4. 離散路徑：固定隨機抽樣與完整期望的微分。
5. Conditional D：回答邊際相同、history-response 配對不同。
6. Prefix D：真假後驗與目前 G 補完後的 terminal D 平均。
7. MaliGAN：density ratio、批內 normalized weights、1/N 置中、全部有限 batch 的精確期望。
8. Oracle metric：兩種 NLL 方向與集中生成的效果。
9. 對話 reward：容易接話、新資訊、正反向語意連貫及 0.25／0.25／0.5 合成。

## 訓練設定

本次使用 20 種符號、每句 8 個 token。序列都是固定長度，沒有 EOS／PAD；Notebook 的 mask 算例另外示範可變長句子。

Oracle 是不經訓練的固定 LSTM，全部參數用 N(0,1) 初始化。G 使用 embedding 32、LSTM hidden 32，BOS 是額外的 embedding 索引 20，輸出仍是 20 種符號。D 使用 embedding 24，CNN 窗口 1／2／3／5／8，每種 32 channels，接 max pooling、highway、dropout 0.25、單一 logit。

共同起點：

- G：30 epochs × 32 batches = 960 個 MLE 更新，Adam learning rate 0.003、clip 5。
- D：3 epochs × 32 balanced batches = 96 個更新，Adam learning rate 0.001。
- 四條路線各自從相同 G 權重與 D 權重出發；D 的 Adam 狀態也以 deep copy 分開。

| 分支 | 額外 G 更新 | D 更新 | G learning rate |
|---|---:|---:|---|
| mle | 120 MLE | 0 | 0.003 |
| whole | 120 整句 reward PG | 600 minibatches | 0.001 |
| rollout | 120 逐字 rollout PG | 600 minibatches | 0.001 |
| rollout_mle | 120 PG + 120 MLE | 600 minibatches | PG 0.001、MLE 0.003 |

每個 rollout prefix 抽 8 次後綴，包含剛選出的 token；句尾直接用 terminal D。Baseline 使用前面批次的移動平均，初值 0.5、decay 0.9。PG loss 對 token 加總、對 batch 平均；reward 與 baseline detach。D reward 在 eval mode 計算。

## 固定終點的結果

所有分支固定在 120 rounds 評估，沒有用測試集選 epoch。每次以固定評估 seed 抽 4,096 句。

| 模型 | Oracle NLL/token | Real-test NLL/token | Bigram JS | Unique fraction |
|---|---:|---:|---:|---:|
| 共同預訓練 | 1.824435 | 1.695354 | 0.006400 | 0.893066 |
| 再做 MLE | 1.851198 | 1.700073 | 0.006774 | 0.900635 |
| 整句 reward | 1.789192 | 1.702291 | 0.007736 | 0.877686 |
| 逐字 rollout | 1.786829 | 1.700228 | 0.006956 | 0.875488 |
| Rollout + MLE | 1.839677 | 1.697958 | 0.006845 | 0.905518 |

Oracle 對自己的獨立測試資料 NLL 是 1.548191。整句 reward／rollout 在本次終點降低 oracle 對生成物的 NLL；real-test NLL 與 n-gram 分布也保留在報告中，便於觀察輸出集中與資料涵蓋。完整曲線顯示四條路線都有波動。

Oracle NLL 標準誤以 4,096 個「每序列平均 token NLL」的標準差除以 sqrt(4096) 計算。訓練使用下列固定種子組。

## 固定亂數設定

| 用途 | seed |
|---|---|
| Oracle／G／D 初始化 | 2017000／2017002／2017003 |
| Oracle 資料抽樣／G 預訓練順序／D 預訓練抽樣 | 2017001／2017004／2017005 |
| 各分支的 torch 隨機狀態／G 抽樣／訓練資料選取 | 2017100／2017200／2017300 |
| 保存的 rollout 範例 | 2017800 |
| 每個評估點的生成抽樣 | 2017999 |

`CONFIG['seed']=2017` 是這組實驗的標記；實際亂數來源是 `train.py` 中各個 `manual_seed(...)` 與 `evaluate` 的 seed。若要換一組亂數重跑，修改對應呼叫，並讓 `reproduce.py` 與 Notebook 的重播種子使用相同設定。比較 learning rate、D-step 或 rollout 次數時，可以沿用這一組種子。

## 與原課資料的對照

| 項目 | SeqGAN v5／官方保存程式 | 本次跟做 |
|---|---|---|
| 詞彙／句長 | 5,000／20 | 20／8 |
| 訓練資料 | 論文 10,000；程式 floor(10000/64)*64 = 9,984 | 4,096 |
| G 預訓練 | 圖約 150 epochs；程式 120 | 30 epochs |
| Rollout 次數 | 官方程式 16 | 8 |
| D 對抗更新 | 5 個新 fake pools，每池 3 epochs | 5 個新 balanced minibatches／round |
| G PG loss reduction | 官方對 batch×token 加總 | 對 token 加總、batch 平均 |
| Rollout generator | 論文 β←θ | 目前 G |
| NLL | 論文式寫整句，官方程式平均每 token | 每 token，兩個方向都保存 |

官方 rollout.py 的 TensorFlow identity 與後續 Python 屬性指派，沒有重新接回已建立的 while-loop graph。本次直接採 current-G rollout；沒有實作 EMA rollout。

## 原始來源

- 原課影片：https://www.youtube.com/watch?v=pbQ4qe8EwLo
- 原課課表：https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php
- SeqGAN 上課前 v5：https://arxiv.org/abs/1609.05473v5
- Li 2016 對話 RL：https://arxiv.org/abs/1606.01541
- Li 2017 對話 GAN 上課前 v4：https://arxiv.org/abs/1701.06547v4
- MaliGAN 上課前 v1：https://arxiv.org/abs/1702.07983v1
- SeqGAN 官方程式：https://github.com/LantaoYu/SeqGAN

本次 mechanics.py、train.py、plots.py、reproduce.py 與 Notebook 是講義的教學實作。原課與論文的數字在正文另外引用；本資料夾的結果全部由附帶程式實際計算。
