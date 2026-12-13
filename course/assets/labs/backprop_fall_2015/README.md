# 反向傳播：把每個權重的梯度算出來

[完整圖解講義](../../../index.html#/lesson/backpropagation-fall-2015)　[17 參數 Notebook](../../../notebooks/20261122-backprop-fall-2015-full.ipynb)　[三層 Notebook](../../../notebooks/20261122-backprop-fall-2015-full-custom.ipynb)

講義沿 2015 秋季原片的 19 頁教材，用 38 張關鍵幀接完 chain rule、每層 δ、權重與 bias 梯度。正文有 46 節、40 題選擇題及 12 題完整計算；實作把兩套網路的輸入、中間值與每一次更新全部留下來。

## 兩套可以直接重跑的設定

| 設定 | 預設 | 三層自訂版 |
|---|---:|---:|
| 網路 | 2→3→2 | 2→2→3→2 |
| 參數 | 17 | 23 |
| 批次資料筆數 | 3 | 4 |
| 單筆更新學習率 | 0.5 | 0.35 |
| 連續訓練學習率 | 1 | 0.8 |
| 連續更新次數 | 180 | 120 |
| 初始平均半平方誤差 | 0.264271704946828 | 0.10896723737298777 |
| 最後平均半平方誤差 | 0.18886932526850167 | 0.09877897063309492 |

每套都有 18 組算例。L2 距離、平方誤差、半平方誤差各自明列定義，保留全部參數與輸入梯度。連續訓練使用平均半平方誤差。

## 執行 Notebook

在專案根目錄或離線包根目錄開啟終端機，準備 Python 環境：

~~~powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r assets/labs/backprop_fall_2015/requirements.txt
~~~

用目前這個 Python 環境，從清空輸出開始完整執行：

~~~powershell
.venv\Scripts\python.exe assets/labs/backprop_fall_2015/run_notebook.py notebooks/20261122-backprop-fall-2015-full.ipynb
.venv\Scripts\python.exe assets/labs/backprop_fall_2015/run_notebook.py notebooks/20261122-backprop-fall-2015-full-custom.ipynb
~~~

也可以在 Jupyter 開啟 Notebook，修改開頭的 data 儲存格後選擇 Run All。兩本各有 48 個儲存格、23 個程式格與 10 張輸出圖。它們重新產生結果，分別寫入 runs/notebook-default 和 runs/notebook-custom。

設定中的 layers 放每層 W、b；example_x 與 example_target 是單筆算例；batch_x 與 batch_targets 是批次資料。update_eta 控制單次更新，training 控制連續訓練。

## 只用命令列重算

下面的命令會產生 18 組結果、全部 HTML／CSV 數表、十張圖，以及每次更新的完整陣列：

~~~powershell
.venv\Scripts\python.exe assets/labs/backprop_fall_2015/run_examples.py --data assets/labs/backprop_fall_2015/data.json --output assets/labs/backprop_fall_2015/runs/my-default
.venv\Scripts\python.exe assets/labs/backprop_fall_2015/run_examples.py --data assets/labs/backprop_fall_2015/custom-data.json --output assets/labs/backprop_fall_2015/runs/my-custom
~~~

## 數值放在哪裡

| 檔案 | 內容 |
|---|---|
| data.json / custom-data.json | 兩套完整輸入、全部參數、學習率與更新次數 |
| results.json | 預設 18 組算例的全部輸入與輸出 |
| runs/custom/results.json | 三層版本的 18 組結果 |
| tables | 每組算例的完整 HTML／CSV |
| training/history.csv | 每次更新前後的 loss 與梯度長度 |
| training/all-parameter-updates.html | 預設 3,060 列參數更新，可直接閱讀 |
| training/all-parameter-updates.csv | 每一步、每個參數的更新前值、梯度、更新後值 |
| training/all-steps.npz | 全部更新的參數、每筆前向與反向中間值 |
| training/final-parameters.npz | 最後的全部 W、b |
| runs/custom/training | 三層版本的 120 步完整紀錄，共 2,760 列參數更新 |
| figures / runs/custom/figures | 兩套數值圖 |
| backprop_core.py | 前傳、三種 loss、反傳、批次平均與更新 |
| backprop_examples.py | 18 組算例與實際訓練 |
| backprop_render.py | 完整數表與圖形 |
| backprop_notebook.py | Notebook 的逐步閱讀表格 |
| run_notebook.py | 使用目前 Python 環境完整執行 Notebook |

讀取保存的訓練陣列：

~~~python
from pathlib import Path
import numpy as np

root = Path("assets/labs/backprop_fall_2015")
with np.load(root / "training/all-steps.npz") as trace:
    step = 0
    before = trace["theta_before"][step]
    gradient = trace["gradient"][step]
    after = trace["theta_after"][step]
    hidden_delta = trace["layer1_delta_dC_dz"][step]
    print(before)
    print(gradient)
    print(after)
    print(hidden_delta)
~~~

每個 layer 的陣列以「更新步、資料編號、該層單元」排列；支路貢獻再多一個下游單元維度。Notebook 最後有可直接修改 step_index 的完整展開格。

## 原課

- [2015 秋官方課表](https://speech.ee.ntu.edu.tw/~hylee/mlds/2015-fall.php)：2015/10/02 Backpropagation。
- [原 PDF 19 頁](../../../sources/pdf/mlds2015-dnn-backprop.pdf)。
- [完整原片](../../../sources/video/legacy-mlds2015-fall-t01-r005-1.mp4)。
- [逐頁與時間對照](../../../sources/notes/20261122-backprop-fall-2015-full-reader-page-index.json)。
- [來源與閱讀範圍](../../../sources/notes/20261122-backprop-fall-2015-full-source-cards.json)。

原片的單筆成本使用範數記號，未寫平方。講義因此逐一列出三種 loss。輸出式的 l／L、PDF 與錄影版本差異，以及結尾的 bias 練習，都已接回相應推導。
