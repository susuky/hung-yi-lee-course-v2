# Theano DNN 與 RNN：兩講共用實作

這份資料夾對應李宏毅 2015 年 10 月 2 日 Theano DNN 與 10 月 23 日 Theano RNN 原課。原課程式與現代可執行重現分別保存，算例、權重、資料和曲線都可從本資料夾讀取。

## 開始執行

本次執行環境是 Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu。進入解壓後的資料夾，安裝依賴：

    python -m pip install -r requirements.txt
    python -m jupyter lab

開啟其中一本 Notebook，從第一格執行到最後。也可用同一個 Python 一次執行兩本：

    python run_notebooks.py

| Notebook | 內容 |
| --- | --- |
| theano_dnn_2015.ipynb | 矩陣、單神經元、九參數 XOR 反傳、400,000 次 SGD 的保存結果、mini-batch、Miku 推論 |
| theano_rnn_2015.ipynb | 三步 RNN、完整 BPTT、最後一步 loss、截斷路徑比較、mask、雙向對齊、兩組 adding 實訓 |

每本 41 格，其中 20 格程式。預設執行會重算小算例、讀取保存的模型重新推論，並重畫圖表。完整訓練入口放在最後，RUN_NEW_TRAINING 預設為 False。

## 可以直接修改的設定

| 位置 | 改什麼 | 會看到什麼 |
| --- | --- | --- |
| DNN 單神經元 | NEURON_ETA、NEURON_STEPS、初值 | 每一步參數、輸出、loss、圖的橫軸 |
| DNN XOR | XOR_X、XOR_TARGET、XOR_ETA | hidden、九個梯度與一次更新 |
| DNN Miku | MIKU_THRESHOLD | 三個 split 的 accuracy 和全圖錯誤位置 |
| RNN 三步 | RNN_PARAMS、RNN_A0、RNN_X、RNN_TARGETS | 前向數字、完整反傳、逐時間梯度圖 |
| RNN 最後 loss | LAST_TARGET | early hidden 的梯度與更新方向 |
| RNN mask | PAD_VALUE、MASK_ALPHA | 正向／反向狀態與有效位置 loss |
| RNN 已訓練模型 | INPUT_KIND、USER_DELTA | 精確加法與模型對同一筆輸入的回應 |

Miku 訓練歷史的 accuracy 使用訓練當時固定 threshold=.5；圖上有標示。上方即時推論表和錯誤位置圖使用目前的 MIKU_THRESHOLD。

本次實際修改過 η=.03、60 步、XOR [1,1]→0、Miku threshold=.7，以及 RNN wh=.8、a0=−.1、最後目標=.2、mask alpha=.8、padding=−30、短序列 USER_DELTA=−.2。所有表格與圖皆隨當次計算更新。

## 四組完整實訓

| 實驗 | 配置 | 保存結果 |
| --- | --- | --- |
| XOR | 2–2–1 sigmoid，BCE，SGD .01，100,000 epochs × 4 筆 | 四個輸出 .006122、.995474、.995449、.006471；mean BCE .005433 |
| Miku | 2–64–64–1 sigmoid，Adam .003，100 epochs，batch512 | validation 選 epoch100；test MSE .051605，threshold=.5 的 accuracy .94 |
| adding 10–14 | sigmoid Elman 2→32→1 linear，Adam .003，2000 updates，batch64 | validation 選 step2000；test MSE .145160，同 test 固定猜1為 .162041 |
| adding 50–54 | 與短組相同網路和訓練步數 | validation 選 step1800；test MSE .186024，同 test 固定猜1為 .186847 |

原課 Miku 是 2–1000–1000–1、SGD .01、batch1000；本次較小網路設定在 training-miku/config.json。Miku 原檔有250,000個座標，三份隨機、不重疊 split 為40,000／5,000／5,000，來自同一張圖。原資料 y 座標由上往下增加，圖也採同方向。

原課 adding 是 hidden100、未縮放常態初值、SGD .001、每次一段50–54步，原碼的訓練迴圈是10,000,000次。本次兩組使用明列的現代設定。短組的第一個 marker 固定在索引0；原長度組的第一個 marker 在0–4。長組預測仍集中在1附近，完整散點和後期曲線都保留。

## 檔案怎麼讀

- theano_examples.py：九組固定算例；results.json 保存輸入、中間量、梯度與結果。
- theano_figures.py：依計算結果與保存的實訓輸出產圖。
- theano_train.py：XOR、Miku、兩種 adding 的完整訓練入口。
- original-rnn-example.py：老師公開的 Python 2／Theano 原碼，供逐行對照。
- original-miku-data.txt：官方250,000列座標與標籤。
- training-xor：初始、第一輪4次更新後、最後權重；第一輪完整四筆梯度；每1000輪曲線，含第0與第1輪。
- training-miku：資料與原索引、100輪全部batch排列；initial／step1／best／last模型與Adam狀態；第一批完整梯度、全圖預測和每輪曲線。
- training-adding-*：固定validation／test資料、第一批資料、2000個batch seeds與loss；initial／step1／best／last模型與Adam狀態；第一步梯度與保存預測。

## 重新訓練

Notebook 最後的入口會把程式複製到 user-run，再執行選定任務。要自行改設定，編輯複製出的 theano_train.py，在那個資料夾執行：

    python theano_train.py xor
    python theano_train.py miku
    python theano_train.py adding-short
    python theano_train.py adding-original-length

Miku 的資料檔也一併複製。固定算例可執行：

    python theano_examples.py

## 原始來源

- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/mlds/2015-fall.php
- DNN 官稿：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/Lecture/Theano%20DNN.pdf
- RNN 官稿：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/Lecture/Theano%20RNN.pdf
- 原始 RNN：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015_2/theano/rnn.example.py
- Theano 0.7：https://github.com/Theano/Theano/tree/rel-0.7/doc
- 本次對照的 Lasagne 上游：https://github.com/Lasagne/Lasagne/blob/master/examples/recurrent.py
