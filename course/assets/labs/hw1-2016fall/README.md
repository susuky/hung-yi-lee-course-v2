# 2016 Fall HW1：用前九小時預測 PM2.5

先開 `lesson.html` 讀完整講義；原圖可以點開放大。`notebooks/20261121-ml2016fall-hw1.ipynb` 接著讓你換模型、換月份與案例，從原始 CSV 重算預測、梯度小例、貢獻圖與 240 題輸出。

## 開始執行

在解壓後的根目錄開終端機：

```bash
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/20261121-ml2016fall-hw1.ipynb
```

選擇安裝這些套件的 Python kernel，再執行 Run All。也可以直接執行：

```bash
python assets/labs/hw1-2016fall/run_notebook.py
```

這次會讀原始資料和已保存權重，重算 16 組小例、全部 5,652 筆教學資料預測、目前選擇的案例及兩份 240 列 CSV。Notebook 共 50 格、25 個程式格與 13 張輸出圖，預設 `RUN_TRAINING=False`。

## 先改這幾個值

Notebook 的參數格集中列出：

- `MODEL_ID`：例如 `all9-lambda0`、`pm9-lambda0`、`wind9-lambda0.01`。
- `CHECKPOINT`：`best` 或 `last`。
- `SPLIT`：`train`、`validation`、`heldout`。
- `CASE_ROW`：原始 5,652 筆視窗的零起算索引。預設 4,883，是 11 月 8 日 14 時、下一小時真值 94 的案例。
- `CLIP_OFFICIAL`：是否把本次產生的官方題預測截到 0 以上。預設保留模型原始輸出。
- `RUN_TRAINING` 與 `TRAIN_STEPS`：完整重新訓練時才開啟。

修改參數後 Run All。小算例的固定輸入在 `assets/labs/hw1-2016fall/hw1_examples.py` 對應函式；改完從 Notebook「重算 16 組小例與圖」往下執行，該格會 reload 模組。資料、模型、案例圖與當次 JSON 都存到 `assets/labs/hw1-2016fall/notebook-output/`。

重新訓練開關在任何模型載入之前執行；完成後設回 `False`，即可用新權重持續分析。原稿與這份一頁 Report 記錄的是包內固定實驗；自己的實驗請使用 Notebook 當次產生的表格與圖。

## 兩個原作業入口

原題要求兩個 shell 都不收參數。在 Git Bash、Linux 或 macOS 終端機執行：

```bash
bash assets/labs/hw1-2016fall/linear_regression.sh
bash assets/labs/hw1-2016fall/kaggle_best.sh
```

兩個檔案分別在目前工作目錄產生 `linear_regression.csv` 與 `kaggle_best.csv`，首列都是 `id,value`，後面 240 筆依輸入檔的 ID 次序寫出。Shell 從自己的位置定位資料與模型，因此程式目錄可以含空白，也可以從別的工作目錄呼叫。需要指定 Python 時，在 Git Bash 先設：

```bash
export PYTHON_BIN="/c/path to/python.exe"
```

Python CLI 也可指定另一份相同格式的測試檔：

```bash
python assets/labs/hw1-2016fall/air_quality.py predict --model assets/labs/hw1-2016fall/output/refit-linear_regression/weights.npz --input assets/labs/hw1-2016fall/data/test_X.csv --output my_predictions.csv --checkpoint last
```

## 資料與實驗怎麼接起來

原始 train.csv 是 2014 年豐原測站，每月前 20 天、18 種測項、每天 24 個小時。每個月獨立切出 471 個「前九小時→下一小時」視窗，共 5,652 筆。1–8 月用於訓練，9–10 月選設定和保存點，11–12 月留作教學 heldout。

16 個主要模型比較 PM9、ALL9、WIND9、PM9+平方四種特徵及四個 ridge 係數。另有四個學習率實驗與兩個選定設定的全資料 refit，總共 22 次 fit、65,567 次更新。每次更新均由本篇程式實作梯度下降。

標準化平均與標準差來自當次訓練資料。`NR` 依測站資料註記解為無降雨並轉 0；原檔 PM2.5 的 −1 值保留在數據與診斷表。原作業投影片沒有列出數字 baseline；本篇比較表使用自己的 MSE/RMSE 設定。

驗證集選出的兩個設定：

| 角色 | 特徵與 ridge | 保存步數 | Validation RMSE | Heldout RMSE |
|---|---|---:|---:|---:|
| 線性入口 | ALL9，λ=0 | 2,567 | 4.983519 | 5.820666 |
| 最佳候選入口 | WIND9，λ=0.01 | 3,000 | 4.983224 | 5.927250 |

兩個 validation 分數相差約 0.000295。講義保留這個選擇及其 heldout 結果，接著用同一選定設定在全部 5,652 筆上重新擬合，產生兩份原作業格式 CSV。

## 目錄

| 路徑 | 內容 |
|---|---|
| `lesson.html` | 58 節圖解、40 題選擇題與 16 題完整手算 |
| `notebooks/20261121-ml2016fall-hw1.ipynb` | 已執行的互動 Notebook |
| `assets/downloads/ml2016-fall-hw1-report.pdf` | 依原題五題整理的一頁 Report |
| `assets/labs/hw1-2016fall/data/` | 原始訓練與測試 CSV |
| `assets/labs/hw1-2016fall/output/` | 22 次 fit 的設定、首步、歷程、權重、預測與診斷 |
| `assets/labs/hw1-2016fall/hw1_examples.py` | 16 組可改輸入的小算例 |
| `assets/labs/hw1-2016fall/air_quality.py` | 完整資料處理、手寫 GD、選模、refit 與 CLI |
| `assets/labs/hw1-2016fall/hw1_notebook.py` | 隨當次模型與案例重畫圖的函式 |
| `sources/pdf/ml2016-fall-hw1-original.pdf` | 官方 28 頁原作業與 FAQ |
| `sources/pptx/ml2016-fall-hw1-original.pptx` | 原 PowerPoint；28 頁附註均空 |
| `sources/notes/20261121-ml2016fall-hw1-full-reading.md` | 原題、資料與補充來源的閱讀路線 |
| `sources/video/9QCg5T6iIpM.mp4` | 原 HW1 第 18 頁指定的 HW0 GitHub 教學影片 |

完整解壓並保留這些目錄的相對位置，就能離線讀原圖、執行 Notebook 和兩個 shell。
