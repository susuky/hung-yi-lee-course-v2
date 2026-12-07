# 2017 Fall HW5：一個人會給一部片幾分？

打開 **lesson.html** 可離線閱讀完整講義；互動計算入口是 **notebooks/20261121-ml2017fall-hw5.ipynb**。原作業 36 頁、TA 16 頁、原 Report、資料、兩個七筆小模型，以及 39 組完整模型的權重與結果都放在相對目錄中。

## 開始操作

在解壓後的根目錄執行：

~~~bash
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/20261121-ml2017fall-hw5.ipynb
~~~

選擇 Python 3 kernel，執行 Run All。預設會讀取已訓練權重，重算 89,988 筆教學 test、100,336 筆原作業 test、600 部電影的 t-SNE，並重畫 11 張圖。輸出集中在 assets/labs/hw5-2017fall/notebook-output/。

本次實際執行環境為 Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu、pandas 3.1.1、Matplotlib 3.11.2、scikit-learn 1.9.1。原 TA 的 Keras 2.0.8 程式另存於 sources/code/，講義逐行解說其操作。

## 改什麼會看到什麼？

| 參數／檔案 | 重算的內容 |
|---|---|
| MODEL | 選擇 course-random- 開頭的課程模型；與原作業 CSV 使用同一套 UserID |
| STATE | selected 為 validation 選中的 epoch；final 為最後一輪 |
| SPLIT | train、validation、test，決定教學評估的資料 |
| CLIP | 是否將預測裁到 1–5；評估與原格式 CSV 都使用這個設定 |
| CASE_POSITIONS | 目前 split 的零起算位置，重畫評分分解 |
| MOVIE_LIMIT、MIN_RATINGS | 抽取電影的數量與最低訓練評分數 |
| PERPLEXITY、PROJECTION_SEED | 重做電影 t-SNE，並重算鄰居保留率 |
| NEIGHBOR_POSITION | 目前電影名單的零起算位置，查高維／二維的具名鄰居 |
| hw5_examples.py | 16 組手算的原始輸入；改完從「重新產生16組算例」往下執行，該格會 reload |
| RETRAIN_TINY | True 時先訓練七筆小表，再分析本次新權重；可改 TINY_DIM、TINY_STEPS、TINY_LR、TINY_SEED |

RERUN_TSNE=False 會讀包內保存的原預設 600 部電影投影，該圖的模型與設定會列在輸出中。其他設定下可保留 True，直接算出對應的新圖。

## 原四參數介面

在 Git Bash 或 Bash 執行以下任一個入口。路徑含空白時保留引號：

~~~bash
bash assets/labs/hw5-2017fall/hw5.sh   "sources/data/mf2017/course-hw5-test.csv"   "prediction.csv"   "sources/data/mf2017/course-hw5-movies.csv"   "sources/data/mf2017/course-hw5-users.csv"
~~~

hw5_best.sh 接相同四個參數。本篇兩個入口都載入 validation 平均最佳配置的 seed17 MF selected 權重，保持原 TestDataID 與列次序。輸出標頭為 TestDataID,Rating。

若 Python 不在 Bash 的 python3 路徑，可指定：

~~~bash
export HW5_PYTHON="/c/your-folder/.venv/Scripts/python.exe"
~~~

原四參數入口已實跑兩種 shell × 原 100,336 列／重排非連續 ID，共四次；紀錄保留在 sources/notes/20261121-ml2017fall-hw5-full-cli-run.json。

## 重訓七筆模型

Notebook 的 RETRAIN_TINY 開關會把新模型寫到 notebook-output/tiny/，原保存模型保留在 tiny/。它們使用原七筆評分，MF 為內積加 user/movie bias；DNN 為 concat→150 ReLU→50 ReLU→1。預設 d=2、SGD 0.01、2,000 次全批次更新。

原 16 組精算與 tiny 訓練是兩套可各自修改的程式：hw5_examples.py 放手算；ta_tiny_train.py 放實訓。兩者都列明輸入和中間量。

## 重訓完整資料

在包的根目錄執行：

~~~bash
python experiments/matrix_factorization2017.py prepare
python experiments/matrix_factorization2017.py main
python assets/labs/hw5-2017fall/train_regularization.py
~~~

prepare 以原資料建立三套固定切分。main 訓練原 33 組；最後一行補上課程資料 λ=0.02／0.1 × 三 seed 的 6 組。它們會更新 experiments/output/matrix-factorization-2017/ 下同名模型。每組 20 epochs，批次 4096，保存 selected/final、曲線、首步及逐批資料。

課程資料使用 899,873 筆已公布評分，分 train 719,898／validation 89,987／test 89,988。原作業另外有 100,336 筆待預測資料。MovieLens 原始資料保留於 ml-1m/，供另 9 組 random/time 比較使用；它與課程版本各自沿用自己的 UserID。

重新訓練完成後，從 Notebook 初始化格重新執行，表格與曲線就會讀新結果。Report.pdf 是本篇預設結果的三頁範例；把本次重算的圖表寫進自己的 Report，Notebook 會另產生有六題 Collaborators 欄的 Report-notes.md。

## 檔案位置

| 內容 | 位置 |
|---|---|
| 完整 71 節／40 題講義 | lesson.html、lesson.json |
| 執行過的 Notebook | notebooks/20261121-ml2017fall-hw5.ipynb |
| 16 組精算／圖／七筆實訓／推論 | assets/labs/hw5-2017fall/ |
| 三頁 Report 範例 | assets/labs/hw5-2017fall/Report.pdf |
| 原作業／TA／Report | sources/pdf/、sources/pptx/ |
| TA 嵌圖程式的轉寫 | sources/code/20261121-ml2017fall-hw5-full/ |
| 原課四 CSV 與 MovieLens | sources/data/mf2017/ |
| 完整資料模型 | experiments/output/matrix-factorization-2017/ |
| 精確來源閱讀範圍／版本 | sources/notes/20261121-ml2017fall-hw5-full-reading.md |
| 獨立數值、模型與內容覆核 | sources/notes/ 中的 hw5fall-independent 報告 |

每個完整模型隨包保存初始、selected、final、首步、最後 Adam 狀態、selected/final 的逐筆預測與 result.json（含 20 輪曲線）。完整訓練程式會重新產生逐批紀錄及各 epoch 快照。所有圖中的評分、資料筆數、正規化尺度與 checkpoint 都在講義及 JSON 中列出。
