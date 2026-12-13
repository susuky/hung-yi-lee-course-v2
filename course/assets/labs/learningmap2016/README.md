# Learning Map：函數、答案與決策

打開 learningmap2016.ipynb，從上到下 Run All。這份補充接著 2016 秋季 Learning Map 全片，並使用既有 2017 秋季 HW1 的兩個實際訓練模型。

## 執行

需要 Python、NumPy、Matplotlib 與 Jupyter。可在解壓的資料夾執行：

    python -m pip install -r requirements.txt
    python learningmap_examples.py --figures
    python -m notebook learningmap2016.ipynb

第一個程式會重算 results.json 與五張圖。Notebook 的自行改參數結果寫到 notebook-output，方便與正文預設值並排閱讀。

## 可以改什麼

參數格包含詞表大小、句子長度、矩形網格大小、四個結構化輸出的聯合機率、三回答的 softmax 機率、正確類別與步幅、測試樣本、顯示門檻，以及 FP/FN 代價。

五張圖都讀本次計算；改參數後重新 Run All 即可更新。原分類模型以「下一小時 PM2.5 至少 30」為標籤訓練，這份補充保持該標籤定義。修改機率門檻是在固定模型的輸出上選決策；要換濃度標籤，則回到完整訓練筆記重新產生標籤與訓練。

## 檔案

- learningmap_examples.py：三組手算例子、保存模型的推論與門檻選擇、五張圖。
- learningmap2016.ipynb：35 格、17 段程式、5 張已執行輸出圖。
- results.json：本文預設參數的全部中間量與結果。
- source-artifacts/data.npz：月資料、各分區視窗、目標與索引。
- source-artifacts/data-info.json：資料來源、欄位、月份與前處理。
- source-artifacts/linear-all9-lambda0.01.npz / .json：線性模型的權重、checkpoint、訓練設定與原預測。
- source-artifacts/logistic-all9-seed17.npz / .json：分類模型的權重、checkpoint、minibatch 與原預測。
- source-provenance.json：原課、原資料與既有訓練的對應。
- peer/independent-numerics.json：另寫公式與推論的獨立數值覆核。

## 資料與模型

2017 Fall HW1 官方助教資料庫：https://github.com/ntumlta/2017fall-ml-hw1

資料為 2014 年豐原觀測。先分月份：1–8 月訓練、9–10 月驗證、11–12 月測試，再在月內建立九小時輸入與第十小時目標；每筆使用 18 通道×9 小時，共 162 特徵。

原實驗保存 42 個實際訓練模型。這個資料包取其中兩個已選定模型：

- 線性回歸：5,000 次 full-batch 更新，驗證 RMSE 選第 4,650 步。
- Logistic：2,000 次 Adam minibatch 更新，驗證交叉熵選第 1,300 步。

原訓練程式位於課程專案 experiments/machine_learning_introduction2017.py；完整從頭訓練筆記是 notebooks/20261115-machine-learning-introduction2017.ipynb。本包用保存的輸入、均值、標準差與權重直接重算四個分區，共 5,892 筆各模型預測。

## 預設結果

- 10,000 詞、10 位置：10^40 種字串。
- 32×32 網格：278,784 個非空軸向矩形。
- AA/AB/BA/BB 機率 .30/.35/.34/.01：逐位置錯誤數最小選 AA，整組錯誤率最小選 AB。
- 三回答機率 .2/.5/.3、正解 B：CE 梯度 (.2,−.5,.3)，期望回報梯度 (−.1,.25,−.15)。
- 固定分類器，FP 代價1、FN代價3：驗證集選機率門檻 .30；固定到測試集後 FP80、FN29、總代價167。

## 原課

2016 秋季 Learning Map，課表日期 2016/09/30，原片 25:39：

https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/Learning%20Map%20(v2).ecm.mp4/index.html

官稿：

https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/Learning%20Map%20(v2).pdf

本包的矩形計數、聯合損失與三回答梯度均為講義自編算例；原片提供對應任務與回饋的說明。
