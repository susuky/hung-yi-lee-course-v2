# 2017 TensorFlow CNN：從一個視窗算到手寫數字
原課44頁、完整歷史tutorial、資料、20,000次更新的權重與逐層輸出。

## 開始執行
在解壓目錄，使用Python 3.12：

    python -m pip install -r requirements.txt
    python run_notebook.py

也可在VS Code或Jupyter開啟companion.ipynb。

Notebook重算卷積／stride／padding／pooling梯度／reshape／dropout／交叉熵，
載入完整模型測完10,000張測試圖，再以seed20170311從新初值練100次。
16個程式格已全部執行，21張圖保留在Notebook中。

## 原課完整實驗
- MNIST原60,000張訓練圖：前5,000張驗證，後55,000張訓練。
- 原測試集10,000張；像素除255；沒有資料增強。
- Conv5x5x1→32、Pool2、Conv5x5x32→64、Pool2、Dense1024、Dropout、Readout10。
- 3,274,634個參數，Adam0.0001，每批50，訓練keep_prob0.5、評估1。
- seed20170310，完整20,000次更新，1,000,000張次，約18.18遍訓練集。
- 完整訓練99.9364%、驗證99.24%、測試99.26%（9,926對、74錯）。
- 測試交叉熵0.025510090956661718；NumPy重算0.025510102676079612。
- 初始化到最後評估計時1,040.582秒；TensorFlow intra-op2、inter-op1。
- 實跑TensorFlow2.16.1、NumPy1.26.4、Python3.12.14、Matplotlib3.11.2。

## 檔案
- cnn_lab.py：資料、模型、手算對照、訓練與保存權重的推論。
- make_figures.py：由實際陣列重畫21張圖。
- data/mnist.npz：完整原資料。
- outputs/results.json：設定、九個記錄點、完整分數、混淆矩陣與全部74錯誤索引。
- outputs/model-final.npz：八組完整模型參數。
- outputs/predictions.npz：測試／驗證logits，測試標籤、預測、機率、混淆矩陣。
- outputs/layers-*.npz：同一張測試圖#0在九個時點的所有中間層。
- outputs/first-update.json：第一批50張索引與參數更新前後值。
- outputs/walkthrough-values.json：channel7的pooling實例與前後logits。
- outputs/micro-results.json：所有小算例的實際輸入輸出。
- outputs/figures：21張完整實驗圖。
- outputs/notebook-practice：Notebook重算與100次更新的新模型。
- original：44頁原PDF、v1.0.0完整tutorial、原資料reader與TensorFlow授權。

## 自己跑一趟
完整重新訓練並另存：

    python cnn_lab.py train --steps 20000 --out outputs/my-full-run

載入保存的完整模型：

    python cnn_lab.py infer --weights outputs/model-final.npz --out outputs/my-inference

重畫完整保存結果：

    python make_figures.py

## 看圖與讀數
中間層選測試集#0，正解7。Conv1、Conv2各自在同一層共用色階。
Conv1放大例子選平均activation最大的channel7，選擇規則寫在figure-data.json。
錯誤圖依測試原順序列最先16張，完整74個索引在results.json。
training_batch_loss是第k次更新計算梯度時的當批、更新前loss；
history是指定更新數完成後，以keep_prob1評估固定資料的結果。
第一批與其後每100次更新留一個當批loss，曲線不做平滑。
Notebook100次新模型測試85.53%、驗證85.20%，與完整20,000次模型分別保存。

## 來源與接續
原課：
https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/Tensorflow_CNN.pdf
完整歷史tutorial：
https://github.com/tensorflow/tensorflow/blob/v1.0.0/tensorflow/g3doc/tutorials/mnist/pros/index.md
資料切分：
https://github.com/tensorflow/tensorflow/blob/v1.0.0/tensorflow/contrib/learn/python/learn/datasets/mnist.py
API：
https://www.tensorflow.org/api_docs/python/tf/nn/convolution
https://www.tensorflow.org/api_docs/python/tf/compat/v1/nn/dropout

完整程式補上原第42/43頁省略的dropout定義，統一y/y_，明確指定loss參數。
7x7/F3/stride3的VALID實際得到2x2；SAME一般輸出ceil(N/S)，奇數補邊多的一格放下/右。
TensorFlow來源的Apache2.0授權保留在original/LICENSE-TensorFlow。
