# PCA / Neighbor Embedding 原片算例包

先打開 20261121-pca-neighbor-spring2017.ipynb，依序執行各格。
也可以執行：
    python pca_neighbor_examples.py --output output

需要 Python、NumPy、Matplotlib；Notebook 使用 IPython / Jupyter。
六組算例：K-means、PCA 第二軸與白化、Lagrange、寶可夢變異比例、
原公仔數量與因子、鄰居 kernel 正規化。

results.json 保存預設六組輸入、中間值及結果。
01-...png 到 06-...png 是這些結果產生的六張圖。
原圖藍字與顯示因子的直接乘積分別保存於 figurines.missing_values。

source-links.json 列出原片、投影片、原文與對應讀取範圍。
原有模型訓練程式與輸出仍在網站各講義的實驗下載入口。
