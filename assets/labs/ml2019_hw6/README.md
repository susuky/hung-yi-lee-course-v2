# HW6 離線實驗：同詞袋，不同語序

**自製語序對照資料**，用來觀察 2019 ML HW6 提到的 BOW 與循序模型差異。所有 128 句均由本目錄的程式產生，標籤依固定句型定義：

- 「這句話 其實 不是 提醒 而是 辱罵」→ 1（攻擊）
- 「這句話 其實 不是 辱罵 而是 提醒」→ 0（善意）

從教材下載完整實驗包 ml2019-hw6-lab.zip，解壓後進入 ml2019_hw6；或者直接在教材的 assets/labs/ml2019_hw6 目錄執行。環境需要 Python 3.10 以上與 NumPy。保存的結果使用 NumPy 2.3.5 產生；資料與權重都隨實驗附上，執行時不使用網路。

## 立即重跑

Windows PowerShell，從專案根目錄開始：

~~~powershell
Set-Location .\assets\labs\ml2019_hw6
python .\experiment.py train
python .\experiment.py predict "這句話 其實 不是 提醒 而是 辱罵" "這句話 其實 不是 辱罵 而是 提醒"
~~~

macOS / Linux，從專案根目錄開始：

~~~sh
cd assets/labs/ml2019_hw6
python3 experiment.py train
python3 experiment.py predict "這句話 其實 不是 提醒 而是 辱罵" "這句話 其實 不是 辱罵 而是 提醒"
~~~

ZIP 解壓後可直接在 ml2019_hw6 執行上述 python 或 python3 命令。predict 讀取已保存的權重，先做推論時可省略 train。

程式以空格分詞。推論可輸入詞彙表內、以空格分隔的句子；每句各自處理，長度可不同。詞彙表由訓練資料建立，可用詞如下：

> 這句話、這則留言、這段回覆、這篇評論；其實、明明、看起來、本來；不是、而是；提醒、辱罵、建議、嘲諷、關心、攻擊、討論、歧視。

## 資料怎麼分

4 個主詞 × 4 個副詞 × 4 組詞對，共 64 個組合。每個組合有兩句相反標籤，交換的只有「不是」與「而是」後面的詞。

| 詞對 | 善意詞 | 攻擊詞 |
|---|---|---|
| 1 | 提醒 | 辱罵 |
| 2 | 建議 | 嘲諷 |
| 3 | 關心 | 攻擊 |
| 4 | 討論 | 歧視 |

以固定 data_seed=2019 打亂 64 組，再將前 48 組作為訓練資料，後 16 組作為驗證資料。兩句相同詞袋的對句永遠在同一 split。訓練有 96 句，驗證有 32 句；兩邊各自標籤平衡，驗證的主詞／副詞／詞對組合未在訓練出現，個別詞彙皆已出現。

資料欄位為 group_id、text、label。group_id 中的 s/a/p 分別對應主詞、副詞與詞對索引。make-data 可重建這份固定切分：

~~~sh
python experiment.py make-data
~~~

## 兩個模型實際做了什麼

**BOW+DNN：** 每個詞的出現次數除以句長，得到 18 維正規化詞頻；接一層 12 維 ReLU 隱藏層，再接線性輸出與 sigmoid。共有 241 個可訓練參數。

同一對句的 BOW 向量完全相同，因此經過任意確定性的分類器後，機率與分類結果也相同。每組剛好一筆 label 1、一筆 label 0，分類只能答對其中一筆，所以這份平衡配對資料上的 BOW accuracy 是 50%。兩筆平均的 binary cross-entropy 是：

~~~text
[-log(p) - log(1-p)] / 2
~~~

其最小值在 p=0.5，等於 log(2) ≈ 0.693147。這是表示方式丟失資訊後形成的界限。

**tanh RNN：** 18 個詞各有一個可訓練的 8 維 embedding；循序更新 16 維 hidden state，最後一個 hidden state 接線性輸出與 sigmoid。共有 561 個可訓練參數（144＋128＋256＋16＋16＋1）。

~~~text
e_t = E[token_t]
h_0 = 0
h_t = tanh(e_t @ Wx + h_(t-1) @ Wh + bh)
p   = sigmoid(h_last @ Wo + bo)
~~~

程式明寫完整 BPTT：從最後的分類誤差往前走，將每個時間步對 Wx、Wh、bh 與共享 embedding 的梯度累加。兩個模型都使用 binary cross-entropy、full-batch Adam、learning rate 0.01，訓練 300 epochs；驗證資料只計算指標。詞向量從亂數開始並跟著分類目標更新。

本句型的標籤由「而是」後的末詞決定，因此只讀末詞的規則也能解出這份資料。這個實驗讓詞序資訊的差別可直接觀察；要測否定詞作用域、諷刺或真實留言的分類能力，需另設對應句型與獨立資料。

## 保存的實際結果

seed=2019、data_seed=2019、300 epochs、NumPy 2.3.5。loss 為每句平均的 binary cross-entropy，分類門檻為 p >= 0.5。

| 模型 | Train loss（96 句） | Train accuracy | Validation loss（32 句） | Validation accuracy |
|---|---:|---:|---:|---:|
| BOW+DNN | 0.6931473287 | 50% | 0.6931492374 | 50% |
| tanh RNN | 0.0001369988 | 100% | 0.0001367819 | 100% |

指定示例在 **train**：

| 句子 | Label | BOW 的 p(label 1) | RNN 的 p(label 1) |
|---|---:|---:|---:|
| 這句話 其實 不是 提醒 而是 辱罵 | 1 | 0.5000861184 | 0.9998504193 |
| 這句話 其實 不是 辱罵 而是 提醒 | 0 | 0.5000861184 | 0.0001319262 |

一組未參與訓練的 **validation** 示例如下：

| 句子 | Label | BOW 的 p(label 1) | RNN 的 p(label 1) |
|---|---:|---:|---:|
| 這篇評論 其實 不是 提醒 而是 辱罵 | 1 | 0.4995941711 | 0.9998513752 |
| 這篇評論 其實 不是 辱罵 而是 提醒 | 0 | 0.4995941711 | 0.0001317746 |

這些成績描述的是本目錄的 **自製語序對照資料**。原課 Dcard 作業的語料、切分與排行榜成績另有其定義；本目錄的資料生成與訓練流程使用上述 128 個自寫句子。

## 訓練曲線

![Training loss and accuracy](results/training_curve.webp)

左圖為對數刻度的 binary cross-entropy，右圖為 accuracy；實線是 train，虛線是 validation。圖中每一點直接來自保存的 training_curve.csv。

繪圖使用 matplotlib，訓練使用 NumPy。資料更新後，在本目錄重畫：

~~~sh
python plot_curve.py
~~~

macOS / Linux 可用 python3。程式直接讀取 results/training_curve.csv，輸出 1200 × 480 的 WebP 與可縮放 SVG。

## 程式裡的數值檢查

每次 train 都會實際執行：

1. **配對與切分：** 兩句詞袋相同、標籤相反；train / validation 沒有相同組合或詞袋。
2. **BPTT 有限差分：** 在隨機初始化的 RNN 上，使用三句資料，對 embedding、輸入矩陣、循環矩陣、hidden bias、輸出權重與 output bias 共 11 個非零梯度座標做 central differences；擾動量為 1e-5。保存結果的最大絕對誤差為 1.1469859784e-11。
3. **BOW 語序不變性：** 所有 64 組對句的機率差皆為 0。
4. **RNN 語序差異：** 驗證集 16 組對句的 p(攻擊句)-p(善意句) 最小為 0.9997186777。
5. **保存／載入：** 將模型保存為 NPZ，再以 allow_pickle=False 載入；128 句的前後推論機率最大差為 0。

獨立執行梯度檢查：

~~~sh
python experiment.py gradcheck
~~~

試另一個初始化 seed，並保留原結果：

~~~sh
python experiment.py train --seed 7 --epochs 300 --output-dir results-seed7
python experiment.py predict --weights results-seed7/weights.npz "這篇評論 其實 不是 提醒 而是 辱罵"
~~~

## 檔案與原課對照

| 檔案 | 用途 |
|---|---|
| [plot_curve.py](plot_curve.py) | 依保存的 CSV 重畫曲線，需 matplotlib |
| [results/training_curve.webp](results/training_curve.webp) | 1200 × 480 的 loss / accuracy 曲線 |
| [results/training_curve.svg](results/training_curve.svg) | 同一張圖的可縮放向量版本 |
| [experiment.py](experiment.py) | 資料生成、兩模型、Adam、BPTT、訓練與推論 CLI |
| [data/train.csv](data/train.csv) | 96 句自寫訓練資料 |
| [data/validation.csv](data/validation.csv) | 32 句自寫驗證資料 |
| [results/training_curve.csv](results/training_curve.csv) | 兩模型每個 epoch 的 train / validation loss 與 accuracy，包含 epoch 0 |
| [results/predictions.csv](results/predictions.csv) | 全部 128 句的 split、標籤與兩模型推論 |
| [results/weights.npz](results/weights.npz) | 兩模型的權重、詞彙表與 seed / epochs / learning rate |
| ml2019-hw6-lab.zip | 教材提供的整包下載；解壓內容為上述檔案 |

原課 TA tutorial 使用 jieba、Word2Vec 與 PyTorch LSTM。這個小實驗選用已分詞的自寫句型、隨機初始化的可訓練 embedding 與手寫 tanh RNN，讓詞序與 BPTT 可以逐步讀懂。教材內保存的原 TA 教程位於專案 sources/primary/ml2019-hw6/ta-tutorial.md；這份實驗的模型實作與數據由本教材自製。
