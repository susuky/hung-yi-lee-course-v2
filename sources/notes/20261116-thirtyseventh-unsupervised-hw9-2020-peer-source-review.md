# HW9 2020：獨立來源閱讀完成

14頁官方PDF、14張PPT、原Colab33格（16程式格及全部文字輸出）、完整16段ASR均已讀。四篇原論文共58頁也已逐頁全文讀完：KPCA21、t-SNE27、Denoising Autoencoder8、MiniBatch KMeans2。此檔將原先Windows進度與暫存環境失去前已完成的閱讀記錄合併；來源PDF仍留在Windows。

## 已對齊的內容

原片requirements寫9000張，現行PDF與實際trainX為8500；原片舊shell示例有兩個參數並寫trainY，現行PDF要求trainX、checkpoint、prediction_path三個。作業分類關注風景（植物也算）與其他圖片，CSV每張一列，群名0/1可整體互換。

原Colab的256×4×4表示有4096個純量，後段才以KPCA200與t-SNE2降維。Train與validation各自fit降維/分群，valY只在評分與著色使用。訓練迴圈印出的batch-mean總和，與固定checkpoint按全部像素重算的MSE，分別保留其定義。

KPCA使用正特徵值；新點沿用訓練核矩陣的中心化資訊。t-SNE主公式Eq5梯度已與中央差分核對；原Algorithm1的加號、附錄鏈式與Cholesky的印刷符號，均在來源記錄指出。新小例以實際KL下降方向計算。DAE原文的受污染輸入／乾淨目標，以及MiniBatch KMeans的count更新與中心規則，都已對到本篇實作。

本機的細節native記錄保留14官方頁、3原Notebook圖、2張原片關鍵幀。原論文關鍵公式頁也曾原尺寸核讀；舊scratch圖像清單失去後，這份記錄不補造圖檔路徑。

Report短網址的目的頁未成功取得；可讀的PDF報告要求已完整閱讀。模型與新Notebook的數值詳見同base-peer-numerical.json：六模型、60停點及12個實際保存完整更新全部通過。
