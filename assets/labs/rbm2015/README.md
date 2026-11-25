# RBM、深層模型與預訓練：實作

兩本 Notebook 都附有已執行的表格與圖片。先沿講義讀推導，需要重算時再開對應 Notebook；每次計算的設定、數值表與圖會寫入自己的輸出資料夾。

## 從哪一本開始

| Notebook | 可以直接追的計算 | 預設輸出 |
| --- | --- | --- |
| `notebooks/20261122-rbm2015-math.ipynb` | 64 態 RBM、精確梯度、Gibbs、CD／PCD、Gaussian／Poisson、DBM、DBN、共享權重 AE | `runs/rbm2015-math-default` |
| `notebooks/20261122-rbm2015-training.ipynb` | 原始 MNIST、兩個 RBM、六個分類條件、全部抽樣軌跡與測試預測 | `runs/rbm2015-training-default` |

兩本 Notebook 的最前面都有 `CONFIG` 與 `OUTPUT_DIR`。修改設定後，從第一格重新執行到最後一格；要保留原結果，就把 `OUTPUT_DIR` 改成新的資料夾名稱。

## 在 Windows 執行

在專案或解壓縮後的根目錄開啟 PowerShell。建立環境並安裝套件：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assets\labs\rbm2015\requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab notebooks\20261122-rbm2015-math.ipynb
```

實訓使用另一個檔名：

```powershell
.\.venv\Scripts\python.exe -m jupyter lab notebooks\20261122-rbm2015-training.ipynb
```

開啟後選擇這個環境的 Python kernel，再使用「Restart Kernel and Run All Cells」。在既有課程專案中，也可以直接選已安裝這些套件的 Python 環境。

也可以在 PowerShell 一次執行兩本 Notebook：

```powershell
.\.venv\Scripts\python.exe assets\labs\rbm2015\run_notebooks.py
```

解壓縮包另有相同的根目錄入口 `run_notebooks.py`。只執行一本時，在命令末尾加上 `notebooks/20261122-rbm2015-math.ipynb` 或實訓檔名；自訂 Notebook 也使用相對於解壓縮根目錄的路徑。程式會把執行結果寫回所選 Notebook，並在根目錄留下 `notebook-execution.json`。實訓預設會重新訓練；要讀取已保存的結果，先在該 Notebook 設 `RUN_TRAINING=False`，並把 `OUTPUT_DIR` 指向已保存的實訓資料夾。

本次已執行的環境是 Python 3.12.14、NumPy 2.5.4、pandas 3.1.1、Matplotlib 3.11.2、PyTorch 2.15.0+cpu、nbclient 0.11.0、nbformat 5.11.1、IPython 9.18.1、ipykernel 7.4.0。訓練程式使用 CPU，預設四個執行緒。

## 數學 Notebook：十三組完整計算

| 計算 | 保留的中間量 |
| --- | --- |
| 四位元分數模型 | 16 個狀態、10 個特徵、分數、正規化機率 |
| 四個 visible、兩個 hidden 的 RBM | 全部 64 個聯合狀態、條件與邊際分布、條件與邊際 covariance |
| 最大概似梯度 | 八個權重、六個 bias 的正相、負相、梯度與一次更新 |
| Gibbs 鏈 | 四組權重尺度的完整 16×16 轉移矩陣、平穩分布、各步分布與 TV 距離 |
| CD-1／PCD | 每次均勻亂數、二元抽樣、14 個梯度、參數與精確 log-likelihood |
| Gaussian／Poisson visible | 全部 hidden 組合、條件平均或率、正規化常數與指定觀測的 posterior |
| DBM mean-field | 32 個聯合狀態、每輪近似分布、entropy、ELBO、KL 與精確 posterior |
| DBN 下界 | 固定 decoder／推論分布，逐次更新 top prior，保留各資料點的機率、下界與 KL |
| 共享權重 AE | BCE、半平方誤差的 forward、encoder／decoder 兩條權重梯度、一次更新 |
| Denoising／contractive AE | 四種 corruption masks 的精確期望、Jacobian、懲罰與梯度 |
| Large-margin 上界 | signed margin、負 log-likelihood、hinge 上界 |
| 原課網路寬度 | 784→1000→1000→500→10 的逐層參數數量 |
| 文字表示 | bag-of-words、明列的二維映射與完整 cosine 矩陣 |

原課使用正分數，機率與 `exp(score)` 成正比。講義的正值 `F(x)` 是對 hidden 加總的未正規化質量；free energy 為 `-log F(x)`。Gaussian 算例沿原稿的負二次項係數，條件變異數為 1/2。

可改的 `CONFIG` 包含權重倍率、學習步幅、抽樣 seed 與更新數、mean-field 輪數、DBN 更新數、denoising 保留率、contractive 係數及 margin。十特徵分數模型、Gaussian／Poisson 等固定示例的係數直接列在 Notebook 與 `rbm2015_examples.py`。

預設執行輸出 79 份 CSV、14 張 PNG，並保存 `config.json`、`results.json` 與 `tables.json`。完整表格會顯示在 Notebook；圖例與色階依該次結果生成。

## MNIST：兩個 RBM 與六個分類條件

原始資料在 `sources/data/mnist`，使用四個 gzip IDX 檔：

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

預設從原 60,000 筆訓練資料分層抽出 3,000 fitting、1,000 validation；fitting 中選 500 筆標籤訓練分類器。RBM 使用全部 3,000 筆影像，分類器與原始 10,000 筆 test 都用灰階像素。所有原始 ID 與固定 Bernoulli 樣本保存在 `data.npz`。

CD-1 與 PCD 共用初始權重、batch 排列及每步亂數種子。每個 RBM 為 784↔64，訓練 10 epochs、300 次更新。分類器為 784→sigmoid 64→softmax 10；random、CD-1、PCD 各做固定特徵與全部微調，總共六組。六組共用分類頭的初始值與有標記資料的更新順序。

分類器每組訓練 60 epochs，依 validation cross-entropy 的最低值選 checkpoint，再評估 test。本次預設結果如下：

| 條件 | 選中 epoch | Test 正確筆數／10,000 | 正確率 |
| --- | ---: | ---: | ---: |
| random-frozen | 60 | 1,745 | 17.45% |
| random-finetuned | 40 | 8,635 | 86.35% |
| CD1-frozen | 60 | 7,637 | 76.37% |
| CD1-finetuned | 51 | 8,674 | 86.74% |
| PCD-frozen | 60 | 7,663 | 76.63% |
| PCD-finetuned | 51 | 8,676 | 86.76% |

固定特徵時，預訓練的差別很明顯；全部微調後，CD-1、PCD 相對 random 多答對 39、41 張，兩種預訓練之間相差 2 張。講義同時列出重建、分類混淆與錯誤樣本，方便看這些數字各來自哪些變化。保存的完整基準結果在 `assets/labs/rbm2015/training/results.json`。

Notebook 預設 `RUN_TRAINING=True`，會實際重跑。若要讀已保存的一輪，將 `OUTPUT_DIR` 指到含有該輪 `results.json`、`data.npz` 和各模型子目錄的資料夾，再設為 `False`。此時表格與圖使用保存結果中的設定。

也可直接從命令列訓練：

```powershell
.\.venv\Scripts\python.exe assets\labs\rbm2015\rbm2015_train.py --source sources\data\mnist --output runs\rbm2015-training-cli
```

要從命令列改設定，可加 `--config` 指向一份 JSON；欄位名稱與 Notebook 的 `CONFIG` 相同。

## 每輪實訓保存什麼

| 檔案或目錄 | 內容 |
| --- | --- |
| `config.json`、`results.json` | 當次設定、診斷、六組評分與實際訓練時間 |
| `data.npz`、`data-summary.json` | 原始 ID、灰階／二元資料、標籤子集、validation 翻轉位置 |
| `batch-orders.npz` | RBM 與分類器每輪排列、RBM 各步種子 |
| `CD1`、`PCD` | 初始、首步、逐 epoch、最後權重；所有二元抽樣與 offsets；逐步及逐 epoch 記錄 |
| `first-update.npz` | 首步的完整機率、亂數、正負相、梯度、套用方向與更新前後參數 |
| 六個分類器目錄 | 初始／首步／最佳／最後權重、首步梯度與 momentum、逐 epoch 記錄、全部評估預測 |
| `figures`、各份 CSV、`tables.json` | 12 張圖、33 份完整表格及各表列數 |

大表在 Notebook 中會明列只顯示的列數，CSV 保留全部列。每個分類器的 10,000 筆 test 預測、每類 confusion matrix、300 次 RBM 抽樣軌跡與完整權重都能回到保存檔讀取。

BCE 先加總 784 個像素，再跨圖片平均；MSE 對像素與圖片取平均。一位元 pseudo-log-likelihood 用固定的 validation 翻轉位置估計條件 log 機率總和。分類選模依據是 validation cross-entropy。

## 已保存的自訂執行

`runs/rbm2015-math-custom/executed.ipynb` 修改權重倍率、步幅、鏈長、seed、mean-field／DBN 輪數與 AE 係數，附該輪全部計算。

`runs/rbm2015-training-custom/executed.ipynb` 使用 600 fitting、300 validation、150 個標籤、24 hidden、RBM 4 epochs、分類器 20 epochs。batch 64 與 32 都會遇到最後不足一批的情況，保存實際使用的粒子與每批分母。

兩本主 Notebook 與兩本自訂 Notebook 都保留實際執行輸出。執行記錄見 `sources/notes/20261122-rbm2015-full-root-math-notebook-execution.json` 與 `sources/notes/20261122-rbm2015-full-root-training-notebook-execution.json`。講義各節另附原課頁碼、影片時間與論文來源。
