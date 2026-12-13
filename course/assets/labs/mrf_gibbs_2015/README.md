# 圖模型與 Gibbs Sampling：實驗包

先開 `notebooks/20261122-mrf-gibbs-2015.ipynb`。裡面已保存每格輸出，從 factor score 一路算到四像素的完整機率、抽樣轉移矩陣與圖片重建。

想看改參數後的結果，開 `20261122-mrf-gibbs-2015-custom.ipynb`。這本已用另一組參數重新執行，40 組固定算例與後半部實訓都重新計算。

## 執行

在解壓後的專案根目錄開終端機：

```text
python -m pip install -r assets/labs/mrf_gibbs_2015/requirements.txt
python -m jupyterlab notebooks/20261122-mrf-gibbs-2015.ipynb
```

選擇安裝這些套件的 Python kernel，按 **Run All**。Notebook 會從目前位置向上找到專案根目錄。

也可在終端機直接執行：

```text
python assets/labs/mrf_gibbs_2015/run_notebook.py --input notebooks/20261122-mrf-gibbs-2015.ipynb --output notebooks/mrf-my-run.ipynb
```

`--output` 是執行後 Notebook 的位置。資料、CSV 與圖片的輸出目錄由 Notebook 裡的 `OUTPUT_NAME` 決定；換一個名稱即可保留前一輪結果。

## 每本會算出什麼

| 部分 | 內容 |
| --- | --- |
| 40 組固定算例 | 所有輸入、候選、factor、score、正規化、機率、梯度、轉移矩陣與逐步更新 |
| 四像素學習 | NLL、pseudo-likelihood、structured hinge 各三組 λ，加上 averaged perceptron；保存每一步更新與所有檢查點 |
| 長鏈抽樣 | β＝1、5、10 各三種起點，另加三條退火鏈；保存每一個 uniform、每輪溫度與狀態 |
| 圖片學習與重建 | 三組 pseudo-likelihood 訓練，以及三組權重各搭配逐格 Gibbs、棋盤 Gibbs、ICM、退火 |
| 圖與完整表格 | 每本 31 張圖、40 份算例 CSV、25 份實訓 CSV |

兩本各 119 格，其中 59 格程式。預設本在製作環境一次完整執行約 92 秒，自訂本約 27 秒；改變圖片尺寸、抽樣輪數或訓練量後，時間也會改變。

## 先改哪裡

前半部的 `ADDED` 控制講義新增算例。例如：

```python
OUTPUT_NAME = "my-experiment"
ADDED["nine_pixel"].update(a=.45, b=.25)
```

後半部的 `TRAIN_CONFIG` 控制真正的訓練與抽樣。預設本使用 256／128／256 筆四像素 train／valid／test、400 次 Adam 更新、每條鏈 100,000 輪，圖片為 24 × 24。自訂本使用 seed 731、64／32／48 筆、120 次更新、每條鏈 12,000 輪，圖片為 16 × 16。

改設定後重新執行整本。原課四像素的輸入、十個已展示狀態與原始頻率表保存在 `source_examples`；新增算例的設定另放在 `ADDED`。用來重現課堂十步路徑的 uniform 是依目標路徑構造的值。長鏈實驗使用固定 seed 重新抽取的 uniform。

## 輸出在哪裡

每輪資料寫入 `runs/mrf-gibbs-2015/OUTPUT_NAME/`：

| 路徑 | 可以追到什麼 |
| --- | --- |
| `data.json`、`results.json` | 本輪固定算例的參數與全部計算結果 |
| `csv/` | 40 組結果逐值展開的完整 CSV |
| `figures/` | 本輪產生的 31 張圖 |
| `training/config.json` | 實訓設定 |
| `training/results.json` | 實訓各組結果與資料位置 |
| `training/csv/` | 25 份完整實訓表 |
| `training/finite/data.npz` | 全部 x、y、候選特徵、生成機率、標籤 uniform、batch 與資料順序 |
| `training/finite/models/*/updates.npz` | 每步梯度、Adam 動量、更新前後權重；平均感知機另存逐步平均權重 |
| `training/finite/models/*/checkpoints.json` | 每個檢查點的參數與 train／valid 指標 |
| `training/finite/models/*/stages.npz` | 初始、驗證集選中、最後模型的完整候選分數、機率與預測 |
| `training/sampling/chains.npz` | 十二條鏈的每個 uniform、β 與狀態 |
| `training/images/` | 乾淨圖、雜訊圖、幾何設定、模型訓練與逐輪重建軌跡 |

讀取 NPZ 範例：

```python
from pathlib import Path
import numpy as np

run = Path("runs/mrf-gibbs-2015/default")
with np.load(run / "training/finite/data.npz") as data:
    print(data["test_x"][0])
    print(data["test_y"][0])
```

Notebook 後段列出第一批更新，並可指定抽樣區間查看逐輪狀態。其他訓練步可從上述 updates.npz 讀取，影像的逐輪結果則保存在 training/images/。

## 看圖時的座標與選取規則

原課四像素在圖上的上排是 y3、y4，下排是 y1、y2。程式索引從 0 起算，四條邊為 (0,1)、(0,2)、(1,3)、(2,3)。−1 畫黑，＋1 畫白。新增的大圖片按 row-major 排列，邊界保持開放。

固定算例的候選依 (−1,＋1) 字典序排列，分數差在 10⁻¹² 內時取排序最前者。Gibbs 以 U < P(＋1) 決定是否取＋1。

重建結果有三種讀法：`last` 是最後一輪，`best_visited` 是軌跡中最高分且最早出現的狀態，`retained_majority` 是保留區間逐像素投票。比較圖會標明使用哪一種。細線與棋盤案例同時列像素錯誤率和前景 IoU，方便看清楚平滑偏好的影響。

## 來源與程式

原課 PDF、PowerPoint 講者備註、完整影片與 Finkel 等人 2005 論文的連結放在兩本 Notebook 開頭。講義內的課堂數字與新增實驗各自標明來源。

`mrf_core.py`、`mrf_examples.py` 計算固定算例；`mrf_training.py` 執行訓練與抽樣；兩個 `notebook_tools` 模組把本輪結果整理成表與圖。

製作時的執行版本：NumPy 2.5.4、SciPy 1.18.1、pandas 3.1.1、Matplotlib 3.11.2、Pillow 13.0.0、nbformat 5.11.1、nbclient 0.11.0、ipykernel 7.4.0。
