# HW6 Report：十題可填綱要

姓名：  
學號：  
Collaborators（姓名與學號）：  
使用資料與訓練設定：

## A｜PCA of colored faces

### A1 畫出所有臉的平均

放平均臉；交代 415 張 600×600×3 圖片的排序、像素單位與逐像素平均。對照講義 mean-face 與 Notebook 的平均臉圖。

你的圖與說明：

### A2 前四個 Eigenfaces

放四個方向。顯示每個 eigenface 時可各自 min–max 到 0–255，重建則使用原始方向數值。對照 eigenface-display。

你的圖與說明：

### A3 任選四張，使用前四個方向重建

把每張原圖和重建並排，列圖片檔名與 MSE，說明從平均臉加回四個 score×方向的過程。這次範例選 0、100、200、414。

你的四張圖與說明：

### A4 四個 explained variance ratios

列 σ_j²／Σσ²，各用百分比，四捨五入到小數第一位。本次完整原資料依序為 21.6%、10.9%、7.2%、6.1%，合計約 45.8%。

你的計算與結果：

## B｜Visualization of Chinese word embedding

### B1 套件、調整的參數與意義

記錄斷詞／繁體詞典、詞表門檻、SGNS 或其他模型、維度、window、negative、subsampling、epochs、學習率與亂數設定。

你的設定與理由：

### B2 視覺化

放詞圖，寫出畫圖的詞頻門檻、顯示詞數、正規化方式、PCA／t-SNE、perplexity、初始化及迭代次數。原題建議頻率門檻在 3000–6000。

你的圖與設定：

### B3 觀察

挑一組能解釋的近鄰和一組需要回查語料的近鄰，列 cosine 與詞頻。可以比較 64 維／2 維十近鄰交集，說明改投影參數後哪些點移動。

你的觀察與下一個比較：

## C｜Image clustering

### C1 至少兩種方法

對照 feature extraction、fit 資料、中心或門檻、保存模型、MSE 與配對 F1。本篇教學例為 PCA32＋KMeans2 和 AE32＋KMeans2。資料欄明寫 MNIST／Fashion-MNIST 教學資料及規模；原題實驗則填官方 image.npy。

你的方法與結果：

### C2 用預測 label 著色

用已 fit 的表示處理 visualization 資料，再做二維顯示。列出顯示投影的 fit 資料與參數。這張圖的色彩代表模型群號。

你的圖與說明：

### C3 用真實來源著色，與 C2 比較

同一組二維座標換成來源色彩。原題 visualization.npy 前 5000／後 5000 為兩來源；本篇公開教學 heldout 按同樣列序建立。列出來源×群號表、具體錯配圖片與配對 F1。

你的圖與比較：

## 這次的執行結果

Notebook 的 notebook-output/report-notes.md 會帶入當次參數、數字及圖片。原十題保留上方題號，完成後輸出 Report.pdf。歷史截止日、原套件版本、三個路徑參數與評分規則另見講義，這份綱要供現在學習與重現使用。
