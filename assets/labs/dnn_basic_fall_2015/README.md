# 2015 秋季 Basic DNN：網路、梯度下降與 MNIST

兩本 Notebook 各附預設版與自訂版，共四份已執行檔。

| Notebook | 內容 | 本次輸出 |
|---|---|---|
| 20261122-dnn-basic-fall-2015-math.ipynb | 28 組固定算例的完整輸入、中間值、結果與圖 | runs/dnn-basic-fall-2015/math-default/ |
| 20261122-dnn-basic-fall-2015-math-custom.ipynb | 用另一組 OVERRIDES 重算同一批算例 | runs/dnn-basic-fall-2015/math-custom/ |
| 20261122-dnn-basic-fall-2015-training.ipynb | 讀原六模型，再訓練六組縮短模型 | runs/training-default/ |
| 20261122-dnn-basic-fall-2015-training-custom.ipynb | 改切分、樣本數、寬度、seed、batch、學習率與 epochs，再訓練六組 | runs/training-custom/ |

Notebook 位於整個離線資料夾的 notebooks/；本檔所在位置是 assets/labs/dnn_basic_fall_2015/。保留解壓後的目錄結構即可由相對路徑讀取來源與資料。

## 執行

在整個資料夾根目錄開啟 PowerShell。以下各行可直接執行：

    python -m pip install -r assets/labs/dnn_basic_fall_2015/requirements.txt
    python assets/labs/dnn_basic_fall_2015/run_notebook.py notebooks/20261122-dnn-basic-fall-2015-math.ipynb --timeout 900
    python assets/labs/dnn_basic_fall_2015/run_notebook.py notebooks/20261122-dnn-basic-fall-2015-math-custom.ipynb --timeout 900
    python assets/labs/dnn_basic_fall_2015/run_notebook.py notebooks/20261122-dnn-basic-fall-2015-training.ipynb --timeout 900
    python assets/labs/dnn_basic_fall_2015/run_notebook.py notebooks/20261122-dnn-basic-fall-2015-training-custom.ipynb --timeout 900

也可在 Jupyter 開啟並 Run All。runner 使用啟動它的 Python 建立 kernel，並從 Notebook 所在目錄執行。加 --output 可另存已執行版本。實際驗收環境為 Windows、Python 3.12.14；套件版本列於來源閱讀與執行紀錄。

## 28 組可追算例

data.json 保存全部原始輸入；results.json 是原預設結果。basic_examples.py 與 optimization_examples.py 計算像素/one-hot、sigmoid、XOR/XNOR、完整網路、未平方 L2、Taylor、梯度下降、原課二十點迴歸、SGD、mini-batch、初始化、選模、平移影像、LeCun 兩權重曲面、隱藏單元置換、分散表示與 saddle-free 更新。

數學 Notebook 的 OVERRIDES 從完整輸入深拷貝後修改，當輪 results、CSV 與圖都由這份輸入產生。每組所有輸入及輸出均有可讀資料表與 CSV；較長軌跡保留完整列數。可用命令列另存一輪：

    python assets/labs/dnn_basic_fall_2015/basic_examples.py --data assets/labs/dnn_basic_fall_2015/data.json --output assets/labs/dnn_basic_fall_2015/runs/math-command-results.json

## 保存的六組 MNIST 實驗

training/ 保存原實驗：784→24→10、兩層 sigmoid、平均未平方 Euclidean distance、float64、普通 SGD。像素為 uint8，進網路前除以 255。類別順序為 0 到 9，同分取第一個最大值。

原 training IDX 以 split seed 911 分層取每類 600 筆訓練與 100 筆 validation，合計 6,000／1,000；test 採原 10,000 筆。六組都跑 20 epochs，共 16,000 次更新。比較隨機、相同 hidden、全零初始化，B32／B256，以及大 batch 縮放學習率；seed 29 作另一組隨機初始化。

每組以 validation L2 選 checkpoint，同分保留較早 epoch；跨組依 validation L2、run ID 選模型。最後保留 seed29／B32，第 20 epoch、step 3760，test 為 9,182／10,000。完整結果在 training/results.json。

每組資料夾包含：

- config、資料索引及全 epoch 的 orders.npy、batches.npy。
- updates.npz：每次更新的批次成本、梯度範數、實際 batch 筆數與 24 個參數座標的 before／gradient／after。
- first-step.npz：完整首批輸入、所有 hidden/output 中間值、全部 19,090 個梯度與更新。
- full-update-traces.npz：原實驗前 8 步的完整參數／梯度／新參數。
- 每個 epoch 的完整 checkpoint、initial／best／last 參數。
- initial／best／last 對 train／validation／test 的逐筆輸出、標籤、預測與混淆矩陣。

## Training Notebook 新訓練的規模

Training Notebook 先讀保存的原六模型，再依 CONFIG 訓練六個新模型。

| 設定 | 預設版 | 自訂版 |
|---|---:|---:|
| train／validation 每類筆數 | 60／20 | 90／30 |
| test 原順序前幾筆 | 1,000 | 1,200 |
| hidden 單元 | 12 | 16 |
| epochs | 3 | 4 |
| split seed／shuffle seed | 121／919 | 223／971 |
| 初值 seed／另一 seed | 53／73 | 913／931 |
| 小／大 batch | 32／128 | 30／90 |
| 基本／大 batch 縮放學習率 | 1／4 | .7／2.1 |
| 六組更新總數 | 258 | 560 |
| 完整更新張量保存前幾步 | 3 | 4 |

兩版的選模結果分別是 random-second-seed，test 為 319／1,000 與 558／1,200；每版的表、圖與 CSV 都讀該版新結果。想保留另一輪，先更改 CONFIG 的 run_name。

本次 training/ 子目錄保存新模型；csv/original/ 對應原六模型，csv/short/ 對應新六模型。每版 422 份 CSV，csv-index.csv 列出每檔完整路徑、行列數及來源。notebook-results.json 保存兩組結果與 CSV 索引。顯示表使用十位有效數字，CSV 保存十七位有效數字。

## 原始資料與來源

四個 MNIST gzip IDX 檔位於 sources/data/mnist/。原始影像與索引也保留在各輪 training/data.npz。原課 DNN(v4) PDF、PPTX、完整主片、逐字稿、原圖，以及第 54 頁指定的 LeCun／Bengio 演講均由講義的來源與頁次索引連入。

原課使用未平方 L2；新增二十點線性迴歸算例明定 mean squared error。數學 Notebook 各節會列明所用目標。LeCun 兩權重曲面與 saddle-free 節也各自保留它們的成本定義。

## 程式入口

- basic_examples.py：28 群算例，--data 與 --output。
- train_mnist.py：--config 與 --output；使用相對專案根目錄的 data_source。
- notebook_fixed_tools.py／notebook_fixed_figures.py：數學表格、CSV 與圖。
- notebook_training_tools.py／notebook_training_figures.py：讀保存實驗、執行新實驗、匯出全部表格與圖。
- run_notebook.py：執行指定 Notebook，--output、--timeout。

若要依原 20-epoch 設定重新訓練，可另指定輸出目錄：

    python assets/labs/dnn_basic_fall_2015/train_mnist.py --config assets/labs/dnn_basic_fall_2015/training-config.json --output assets/labs/dnn_basic_fall_2015/runs/full-repeat/training
