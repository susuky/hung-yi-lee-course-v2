# Word Embedding：兩份 Notebook 與完整實驗

保留解壓後的 assets/、experiments/、notebooks/、sources/ 目錄。

## 先開 2017 補充
notebooks/20261121-wordembedding-spring2017.ipynb
41 格、20 段已執行程式，包含七組算例與三張圖：
斷詞、三個窗口的全部 25 個參數梯度、語言模型與 EOS、concat/sum、參數數量、雙語加權更新、六詞詞序。
可以直接改 Notebook 中的 token／機率練習格。其餘輸入放在 assets/labs/wordembedding-spring2017/wordembedding_supplement.py 對應函式，改完從產生結果那一格往下執行。

## 環境與命令
Python 3.11 或更新版本；Notebook 用 Jupyter，出圖用 Matplotlib；2016 訓練另用 NumPy 與 PyTorch。

python -m pip install numpy matplotlib torch jupyter
python assets/labs/wordembedding-spring2017/wordembedding_supplement.py

新七組數值只用 Python 標準函式庫。若只要 results.json：
python assets/labs/wordembedding-spring2017/wordembedding_supplement.py --no-plots

## 接著看四種詞向量訓練
notebooks/20261114-word-embedding2016.ipynb
44 格、21 段已執行程式，讀取 72 句語料與保存的模型。CBOW、Skip-gram、SGNS、GloVe 各三個 seeds，共12組、每組900次更新。
experiments/output/word-embedding-2016/ 收入語料、資料陣列、12組權重、全部結果及兩組負採樣練習權重。
該 Notebook 執行到負採樣練習時會重新訓練兩組模型，各600次更新。

要重跑全部12組模型：
python experiments/word_embedding2016.py

## 閱讀來源
sources/notes/20261121-spring2017-wordembedding-full-reading.md 是逐段閱讀路線。
Notebook 的官稿、Bengio、Zou 論文連結都保留原相對路徑，完整 PDF 隨包提供。
新七組算例已獨立核對 631 項比較、481 個數值；數值報告亦收入 sources/notes/。
