# 線性代數：從一層神經網路算到 PCA

這份實算包對應 2017 Fall foundations 的三份線代閱讀。打開 `linear-algebra-foundations-2017.ipynb`，依序執行 72 格內容：36 格程式重算矩陣乘法、投影、最小平方、行列式、本徵分解、SVD、廣義反矩陣、梯度、梯度下降與 PCA。

資料與矩陣都在程式內建立，CPU 即可執行。原設定會顯示 17 張圖，並保留逐格數值輸出。

## 在 Windows 執行

在解壓後的資料夾開終端機：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_notebook.py
```

這會重新執行整本 Notebook，再將執行結果存回同一檔案。可使用 Jupyter、VS Code 或其他 Notebook 閱讀器開啟。如果要使用 JupyterLab 介面，可在同一環境安裝並啟動：

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

macOS／Linux 可用 `python3 -m venv .venv`，後續將 Python 路徑改為 `.venv/bin/python`。

## 改參數

前面的 parameters 儲存格集中以下設定：

| 參數 | 預設 | 會改變什麼 |
| --- | --- | --- |
| pca_shift | [10,0] | 四點資料與隨機點雲的整體平移 |
| rank_rcond | 1e-12 | 相對於最大奇異值的截斷閾值 |
| ridge_alpha | 1e-4 | ridge 的連續抑制強度 |
| fd_eps | 1e-6 | 中心差分步長 |
| gd_lr | 0.15 | 固定二次式的學習率，穩定區間 0<lr<1/3 |
| gd_steps | 20 | 二次式更新次數 |
| seed | 20170918 | 最後 120 點隨機延伸例；手算矩陣固定 |

提供的第二組設定可整本執行：

```powershell
.\.venv\Scripts\python.exe run_notebook.py --changed
```

它另存 `outputs/linear-algebra-foundations-2017-changed.ipynb`，使用 shift=[-4,6]、cutoff=1e-6、alpha=1e-12、fd_eps=2e-6、learning rate=.1、15 次更新、seed=20170921。

只產生數值與主圖：

```powershell
.\.venv\Scripts\python.exe run_examples.py --output-dir outputs/my-run
.\.venv\Scripts\python.exe run_examples.py --pca-shift -4 6 --rank-rcond 1e-6 --ridge-alpha 1e-12 --gd-lr 0.1 --gd-steps 15 --seed 20170921 --fd-eps 2e-6 --output-dir outputs/changed-cli
```

## 先對照這幾個結果

| 算例 | 結果 |
| --- | --- |
| CS229 原兩條方程 | x=(3,5) |
| 3×2 不相容系統 | x=(4/3,7/3)，殘差平方和 1/3 |
| 寬矩陣最小範數解 | x=(0,1,1)，平方範數 2 |
| N=[[0,1],[0,0]] | rank 1，本徵值 0、0，奇異值 1、0 |
| 近奇異例，未抑制 | x=(1,100) |
| 四點中心化 PCA，k=1 | 平方重建誤差 4，能量比例 16/17 |
| 同資料穿原點 PCA | shift=[10,0] 時平方誤差約 31.762516 |
| 二次式 GD，lr=.15、20 步 | 目標 14 → 約 7.9585072e-6 |
| 第二組穿原點 PCA | 平方誤差約 60.824874 |
| 第二組 ridge | 第二係數約 .0099990001 |

每筆平方距離平均與逐元素 MSE 會使用不同分母。四點、每點兩特徵、總平方誤差 4 時，前者為 1，後者為 .5。

## 檔案

- `linear-algebra-foundations-2017.ipynb`：完整說明、可編輯儲存格與成功輸出。
- `core.py`：所有數值算例；`compute_examples(config)` 是共用入口。
- `make_figures.py`：用實算資料重畫 16 張主圖。
- `run_examples.py`：終端機的改參數入口。
- `run_notebook.py`：執行原設定或另存第二組 Notebook。
- `materials.py`：重建未執行的 Notebook；一般重算使用 run_notebook.py。
- `results/results.json`、`figures/`：正文使用的原設定數值與圖。
- `outputs/notebook/`：Notebook 本次重算的數值、主圖與隨機點雲圖。
- `outputs/changed-parameters/`：作者實跑的第二組 CLI 結果。
- `SOURCE_NOTES.md`：原始來源、頁碼與必要條件補充。
- `source-coverage.json`：三份來源共 71 頁到講義段落的對照。

最後的 custom_A / custom_b 儲存格可以換成自己的線性問題。PCA 的資料入口是 `pca_fit(X,k,center)`；每列一筆資料，回傳平均、方向、code、重建、平方誤差與能量比例。

## 原始來源

- Goodfellow、Bengio、Courville，[*Deep Learning*, Chapter 2](https://www.deeplearningbook.org/contents/linear_algebra.html)，原書頁 29–50。
- Goodfellow，[Linear Algebra slides](https://www.deeplearningbook.org/slides/02_linear_algebra.pdf)，2016-06-24，共 23 頁。
- Zico Kolter，Chuong Do 更新，[CS229 Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf)，2015-09-30，共 26 頁。
- [2017 Fall 課表](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html)，Introduction / Neural Network Basics 的 Suggested Readings。

本包原設定已在 Python 3.12.14、NumPy 2.5.4、Matplotlib 3.11.2 執行；完整執行紀錄保留在 outputs。圖、梯度差分、矩陣分解與參數比較均由程式計算。
