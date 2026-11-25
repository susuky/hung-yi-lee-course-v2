# Deep Learning Tips：完整算例與 MNIST 實作

兩本 Notebook 各附預設版與自訂版，共四份已執行檔。第一本把 40 群小算例的完整輸入、中間值、梯度與更新列成表；第二本讀取原 12 模型實驗，並依 CONFIG 實際訓練一組新的 12 模型。

## 開始使用

保留解壓後的 assets、notebooks、sources 相對位置。使用 Python 3.10 以上，在解壓根目錄執行：

~~~powershell
python -m pip install -r assets/labs/dnn_tips_fall_2015/requirements.txt
~~~

| Notebook | 完整工作 |
|---|---|
| notebooks/20261123-dnn-tips-fall-2015-math.ipynb | 原 40 群，91 格、44 格程式、28 張圖 |
| notebooks/20261123-dnn-tips-fall-2015-math-custom.ipynb | 38 群改參數，重新產生全部表與圖 |
| notebooks/20261123-dnn-tips-fall-2015-training.ipynb | 原 12 模型＋600/200/1000 筆、hidden 12、6 epochs 的新 12 模型 |
| notebooks/20261123-dnn-tips-fall-2015-training-custom.ipynb | 原 12 模型＋800/200/1200 筆、hidden 16、7 epochs 的新 12 模型 |

可在 Jupyter 逐格執行，也可直接貼上以下單行命令：

~~~powershell
python assets/labs/dnn_tips_fall_2015/run_notebook.py notebooks/20261123-dnn-tips-fall-2015-math.ipynb
python assets/labs/dnn_tips_fall_2015/run_notebook.py notebooks/20261123-dnn-tips-fall-2015-math-custom.ipynb
python assets/labs/dnn_tips_fall_2015/run_notebook.py notebooks/20261123-dnn-tips-fall-2015-training.ipynb
python assets/labs/dnn_tips_fall_2015/run_notebook.py notebooks/20261123-dnn-tips-fall-2015-training-custom.ipynb
~~~

runner 使用目前這個 Python 的 kernel。--output 新檔名.ipynb 可另存已執行檔；--timeout 900 設定每格執行上限。要保留原 run，先在 CONFIG 改一個新的 run_name，再 Run All。

## 40 群算例

1–15 群：六種 activation、26 參數 ReLU、深層梯度、dead ReLU、PReLU、Maxout、固定 affine map、正尺度對稱、softmax／CE／平方損失、原研究表、PCA／whitening、batch normalization。

16–27 群：三種步長、AdaGrad、稀疏 logistic／hinge、Mahalanobis 投影與 regret、矩陣平方根／trace 預算、稀疏界、旋轉曲率、momentum／NAG、鞍點、Beale。

28–40 群：early stopping、十模型 ensemble、雙線性旋轉、輸入雜訊、L2、activation-L1、普通／inverted Dropout、16 遮罩、幾何平均、完整期望梯度與線性 Dropout 的精確平方損失分解。

改 CONFIG 的 overrides，例如：

~~~python
CONFIG["run_name"] = "math-my-rates"
CONFIG["overrides"]["17"] = {
    "gradients": [0.3, -0.2, 0.1, 0.0, -0.4],
    "learning_rate": 0.15,
    "epsilon": 1e-6,
}
~~~

每份 math run 會產生：

| 檔案 | 內容 |
|---|---|
| input.json | 套用 overrides 後真正使用的全部輸入 |
| results.json | 40 群完整中間值、梯度與結果 |
| config.json | 該 run 的 CONFIG |
| index.json | 724 張表的群號、數值路徑、CSV、HTML與 28 張圖 |
| csv/group-*.csv | 完整表，數值保留 17 位有效數字 |
| csv/*-all-values.csv | 每個 scalar 的 path、type、value |
| tables/*.html | 每張表的完整可讀版本 |
| figures/*.png | 從本次結果繪製的 28 張圖 |

顯示表採 9 位有效數字；非零的極小梯度以科學記號保留。計算統一 float64，陣列與類別索引從 0 起。Dropout 的 keep 是保留率 q；普通訓練使用 m，inverted 訓練使用 m/q。各群輸入與題面明列採用的尺度和損失分母。

## 原 12 模型與新短實驗

完整保存的原實驗在 training/：4,000 筆 train、1,000 筆 validation、10,000 筆 test，hidden 32、batch 64、30 epochs。最後一批 32 筆，每 epoch 63 次更新；12 模型共 22,680 次更新。五種 activation、SGD／momentum／AdaGrad、L2、Dropout及旋轉增強共用指定資料切分、抽樣次序與明列初始化。

每個模型以 validation CE 選 checkpoint，再由這些候選依 validation CE 選模型；同分取較早的候選。保存結果選到 ReLU-momentum 的 epoch 12／step 756，test accuracy 92.62%。每個模型自己的結果、完整軌跡與錯誤樣本也一併保留。

training Notebook 的一般 Run All 讀原結果，再呼叫 train_mnist.run 執行 CONFIG 中的新 12 模型。新結果寫入 runs/{run_name}/training/，表格與圖在同一 run 的 csv/、figures/。預設與自訂的輸出分別為 training-default、training-custom。

| 保存資料 | 可以重走的計算 |
|---|---|
| training/data.npz | 原資料切分、來源索引與標籤 |
| training/results.json | 12 模型、全部 checkpoint、validation 選模與評估 |
| training/{model}/updates.npz | 每一步 loss、24 個參數座標與對應 optimizer 欄位、批次索引、亂數 seed、保留數及旋轉角度 |
| training/{model}/update-*.npz | 指定步的完整輸入、前傳、全部梯度與更新前後參數 |
| training/{model}/checkpoint-*.npz | 可重算各 split 的保存權重 |
| training/{model}/*-predictions.npz | initial／best／last 的逐筆輸出、機率與預測 |
| runs/training-*/csv-index.csv | 原實驗與新實驗的完整 CSV 入口 |

原始 MNIST IDX 檔放在 sources/data/mnist/，執行時由本地讀取。所有模型使用 mean cross-entropy；L2 是 λ‖W‖²/2，作用在 W、U，bias 不加 L2。只有 Maxout 使用 branches 欄位；其餘 activation 的設定沿 hidden 寬度。

## 來源閱讀

原課 83 頁 PDF／PPTX、完整錄影、逐頁時間索引，以及 Glorot、Maxout、Dropout、Duchi、Fox、PCA／前處理、batch normalization、Theano MLP 的來源與可讀副本隨講義保存。原始文獻的實驗條件和本次新增算例分別在對應段落明列；原稿符號修正保留原圖並就近說明。

離線講義的下載入口指向這份操作說明。完整 ZIP 名稱為 dnn-tips-fall-2015-full-lab.zip。
