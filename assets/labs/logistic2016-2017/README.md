# 13 點、XOR 與 2017 Logistic Regression 附錄

先開 experiments/logistic2016_models_follow_along.ipynb。這份 Notebook 有 50 格、24 段程式，保留數值輸出與 4 張嵌入圖；前半從 13 筆分類資料走到 XOR，後半接 margin、IRLS、probit、標籤翻轉與 canonical gradient。

## 執行

保持解壓後的資料夾結構，在這一層開啟終端機：

```shell
python -m pip install -r requirements.txt
python -m jupyter lab experiments/logistic2016_models_follow_along.ipynb
```

兩支程式也可以各自執行：

```shell
python experiments/logistic2016_models.py
python experiments/logistic2017_appendix.py
```

第一支使用 13 筆固定資料，包含 20,000 次梯度下降、三類 Gaussian 和 XOR 的一次完整更新，產生原有的三張圖。第二支計算 2017 附錄和指定閱讀的小型例子，產生四張新圖。兩者都使用 CPU float64，結果寫在 experiments/output 的各自資料夾。

## 從哪裡對數字

- logistic2016-models/results.json：Naive Bayes 3/7、複製特徵 9/13、參數縮放、訓練歷程、先驗變更、三類 Gaussian、XOR 九參數梯度。
- logistic2017-appendix/results.json：signed margin 與平手規則、穩定 BCE、cross-entropy 和 KL、六個 Newton／IRLS 狀態、probit、label flip、canonical gradient、softmax Jacobian、兩種模型的參數量、平方特徵造成的重疊，以及 linear least squares 的一步 Newton 解。
- assets/figures：共七張由上述計算產生的圖。

## 教材來源

2016 原片：https://www.youtube.com/watch?v=hSXFuypLukA

2017 春季原片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/LR.mp4

2017 v4 投影片：sources/pdf/ml2017-logistic-regression-v4.pdf，共 38 頁；附錄在 35–38 頁。包內也保留原始 PPTX 與 2016 v3 投影片。

指定閱讀：Christopher M. Bishop, Pattern Recognition and Machine Learning, §4.3，印刷頁 203–213。作者頁：https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/

正式勘誤：sources/papers/bishop-prml-errata-first-20110921.pdf 的 PDF 第 12 頁。來源：https://www.microsoft.com/en-us/research/wp-content/uploads/2016/05/prml-errata-1st-20110921.pdf

2017 錄影的寶可夢列表包含 total，共七項；v4 第 19 頁刪除 total，列六項，兩版都印 73%／79%。Notebook 的固定小型例子使用明列的資料與參數。
