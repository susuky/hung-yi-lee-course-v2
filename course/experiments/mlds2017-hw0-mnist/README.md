# 2017 春季 HW0：從 MNIST 原檔到提交 CSV

打開 **20261121-mlds2017-hw0-mnist.ipynb**，就能從 IDX 位元組開始，接著看圖片、切資料、算交叉熵和梯度，再載入兩個已訓練模型產生 CSV。Notebook 已保留 24 個程式格的實際輸出與 13 張圖片。

## 直接產生課程 CSV

先在這個資料夾安裝套件：

~~~sh
python -m pip install -r requirements.txt
~~~

用已保存的 CNN 權重預測課程測試檔：

~~~sh
python mnist_lab.py --images data/course-test-images-idx3-ubyte --output outputs/my-course-predictions.csv
~~~

這個入口載入 outputs/cnn-best.pt，第 8 輪權重逐張輸出 10 類 logits，再取 argmax。CSV 欄名是 id,label，ID 為 0 到 9999，順序與原始圖片相同。完整執行結果已在 outputs/course-predictions.csv，前五筆為 9、9、0、0、2。

若想用 MLP，在同一行加上：

~~~sh
--checkpoint outputs/mlp-best.pt
~~~

## 逐格執行

以 Jupyter 打開 Notebook 後執行所有格子，或執行：

~~~sh
python run_notebook.py
~~~

預設會使用保存的權重與實訓紀錄，實際重算固定 SGD 範例、兩個模型的標準測試結果，以及所有課程測試圖片。Notebook 的推論另外寫入 outputs/notebook-course-predictions.csv。

## 重新訓練兩個模型

~~~sh
python train.py --epochs 10
python plots.py
~~~

Notebook 中也可將 RUN_FULL_TRAINING 改成 True。train.py 會更新 outputs 裡的訓練產物；想比較新舊實驗，可先將整個資料夾複製一份。

本次以 seed 2017 初始化與切資料，每個數字抽 500 張 validation，共 5,000 張，剩下 55,000 張訓練；每輪順序 seed 為 3017。兩個模型各訓練 10 輪，batch 128，Adam learning rate 0.001、betas (0.9, 0.999)、epsilon 1e-8。使用像素 /255，沒有資料增強、dropout 或 weight decay。

保存依據是 **validation 平均交叉熵最低**。MLP 第 8、9 輪的 validation accuracy 為 97.62%，第 10 輪為 97.46%；交叉熵則以第 10 輪的 0.085259 最低，因此本次選第 10 輪。CNN 選第 8 輪。

| 模型 | 參數 | 選用 epoch | Validation CE | 標準 test 答對 | 標準 test accuracy |
|---|---:|---:|---:|---:|---:|
| MLP：784 → 128 → 10 | 101,770 | 10 | 0.085259 | 9,757 / 10,000 | 97.57% |
| CNN：兩層卷積與兩層 Dense | 206,922 | 8 | 0.041252 | 9,903 / 10,000 | 99.03% |

執行環境：Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4，CPU 4 threads。精確設定與版本在 outputs/config.json；每輪結果在兩份 history.json。

## 檔案怎麼讀

| 位置 | 內容 |
|---|---|
| mnist_lab.py | IDX 解析、模型定義、權重讀取、推論與 CSV |
| train.py | 資料切分、每輪順序、完整訓練與選模 |
| worked_math.py | 位址、參數量、softmax、交叉熵、梯度與一次 SGD |
| plots.py | 從資料與保存輸出重畫十張實驗圖 |
| data/ | 四個標準 MNIST gzip 檔與課程測試 IDX |
| original/ | 原題 PDF、全部 11 頁、資料來源紀錄與 2017 保存程式脈絡 |
| figures/ | 十張實驗圖 |
| outputs/*-first-update.pt | 第一批輸入、更新前後權重、梯度及 Adam 狀態 |
| outputs/*-best.pt、*-final.pt | validation CE 所選權重，以及第 10 輪最終權重 |
| outputs/split-indices.npz | 本次 train / validation 索引 |
| outputs/epoch-orders.npz | 十輪訓練順序 |
| outputs/*-standard-test.npz | 每張標準測試圖的 logits、預測、標籤與混淆矩陣 |
| outputs/course-predictions.npz | 每張課程測試圖的 logits 與預測 |
| outputs/course-predictions.csv | 完整課程提交格式 |
| outputs/training-results.json | 兩個模型的訓練與評估結果 |
| outputs/fixed-calculations.json | 固定算例的完整輸入與數值 |

## 原題與資料來源

- [2017 春季課程頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS17.html)
- [原始 Google Slides](https://docs.google.com/presentation/d/1rpcU3O9zBZmGSu_o3aUE126LtKfRNpCVoY_p3Pl3pSM/edit#slide=id.g1cab70817b_0_47)
- [HW0 Kaggle 競賽](https://www.kaggle.com/competitions/hw0-mnist)
- [2017 作業專案保存的課程 test-image](https://github.com/hsiaoyi0504/MLDS2017-HW0/blob/master/data/test-image)
- [MNIST 資料說明](http://yann.lecun.com/exdb/mnist/)

課程測試副本所屬專案的 README 連到同一個 hw0-mnist 競賽；當年的 main_keras.py 讀取 data/test-image，並從 0 起寫出 id,label。下載包中的課程影像 header 為 (2051, 10000, 28, 28)，檔案長度 7,840,016 bytes。完整來源 URL 與讀取紀錄放在 original/source-identity.json。

原投影片第 7 頁明列 ID 0–9999，這份程式採用該順序。第 8 頁的文字是「99% in public testing set」；Kaggle Description 另寫達到 90% 可取得加簽號碼，講義分別保留兩處原文。原題截止寫 2017/2/26（日）12 p.m.，即中午 12 點；第 9、10 頁用截圖說明學號隊名與每次 submission 的修課紀錄欄位。
