# DNN tip：六組逐步算例

先開 notebooks/20261121-dnn-tip-spring2017.ipynb。
Notebook 已保留 13 格程式的執行輸出、4 張算例圖與官方新聞分類原頁；六組數值函式都在 Notebook 裡。

## 執行

從解壓縮後的這個資料夾執行：

    python assets/labs/dnn-tip-spring2017/dnn_tip_examples.py

程式會把 results.json 與四張圖寫到同一個 lab 資料夾。
數值計算使用 Python 標準函式庫；畫圖使用 NumPy、Matplotlib。

若先算數字：

    python assets/labs/dnn-tip-spring2017/dnn_tip_examples.py --no-plots

Notebook 使用 Python 3、IPython、NumPy、Matplotlib。依序執行會把結果寫到當前工作目錄的 dnn-tip-output/。

## 調整參數

在 Notebook 各節的函式呼叫調整 copies、ELU alpha、leaky_alpha、factor、models、variance、bias、correlations。先重跑該格，再重跑最後兩格，表格與圖片會沿用新的 results。衰減圖的橫軸也會跟著新的 1% 門檻延長。

例如把 decay_example(factor=0.99) 改成 decay_example(factor=0.999)，或將 ensemble_example 的 models 改成 3。直接用 Python 時，也可把相同參數傳入 evaluate()，再交給 make_figures(results, output_path)。

## 內容

1. 偏移 sigmoid 和：N=20／50，與 softplus、ReLU、對應積分逐項比較。
2. ELU：正負支、α=1 的導數、α=.5／1／2 的零點左右導數、輸出平均。
3. Weight decay：每步乘 .99，完整保留 30 步、減半與 1% 門檻附近數字。
4. 梯度尺度：固定曲率的三個位置、首步正規化與 ε、負梯度的非負分母。
5. 新聞向量：三詞小例的次數／出現向量、one-hot，並列官方 1000 維輸入與 46 類形狀。
6. 模型平均：四乘四共變異矩陣、相關係數 0／.5／1、平均的變異與 bias。

## 原始來源

- 2017 官方原片：
  https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/DNN_tip.mp4
- 官方投影片：
  https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/DNN%20tip.pdf
- Nair & Hinton — Rectified Linear Units Improve Restricted Boltzmann Machines，PDF 第 2–3 頁：
  https://icml.cc/2010/papers/432.pdf
- Glorot, Bordes & Bengio — Deep Sparse Rectifier Neural Networks，PDF 第 2、4 頁：
  https://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
- Clevert, Unterthiner & Hochreiter — Fast and Accurate Deep Network Learning by Exponential Linear Units，PDF 第 5 頁：
  https://arxiv.org/pdf/1511.07289v5

完整課程講義中的 activation、正則化、最佳化與 Keras 訓練實驗，可以沿網站相應段落繼續讀。這份實驗包集中在本次六組算例。
