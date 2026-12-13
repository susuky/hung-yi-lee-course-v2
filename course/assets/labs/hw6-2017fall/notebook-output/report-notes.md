# 本次HW6實驗紀錄

## A｜人臉
圖片 414.jpg，保留 4 個方向，raw MSE=1337.971237。
![本次重建](02-current-face.png)

## B｜中文
查詢詞：台北；畫圖子集 148 詞，perplexity=30，init=pca。
![本次詞圖](04-current-word-map.png)
原始10近鄰交集比例：{"PCA": 0.21824324324324323, "t-SNE": 0.40472972972972965}。

## C｜公開教學圖片
本次模型 ae-last，heldout MSE=0.01041927。
全部無序對 F1=0.88893140；2萬抽樣對 F1=0.89185607。
![本次分布](08-current-cluster-projection.png)
![本次配對](09-current-pair.png)

完整數字：run-report.json。配對輸出：prediction.csv。
