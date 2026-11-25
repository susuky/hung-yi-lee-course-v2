# ML2020 HW3 報告工作稿

姓名／學號：
實驗日期：
資料、模型設定與執行環境：

這份工作稿依 2020 投影片的六題整理，以下英文題目是內容改寫。依當年格式繳交時，從包內 `sources/pdf/ml2020-hw3-cnn.pdf` 第 11 頁保留原題號與題目文字，再填入下方實驗記錄，最後轉成 `report.pdf`。六題各占當年作業 1 分。

## 1. Describe the CNN model architecture and the number of parameters. What's the accuracy of this model?

列出每層輸入／輸出尺寸、可訓練參數總數，以及使用哪一批資料算出的 accuracy。記錄 epoch、batch size、optimizer、learning rate 與 checkpoint 選法。

## 2. Halve the number of convolutional layers. Keep the number of parameters approximately the same. What's the accuracy of the model?

附修改後的架構與參數量，說明為何調整通道或全連接層寬度，列出相同驗證集上的 accuracy。

## 3. Train a simple DNN model with similar number of parameters to your CNN model. What's the accuracy?

列出攤平後的輸入維度、hidden units、參數量與 accuracy。

## 4. Following the three questions above, what's your observation? Can you explain it?

對照訓練／驗證曲線、參數量與輸入處理，解釋實際看到的差異，再提出下一個能驗證該解釋的實驗。

## 5. Apply normalization and data augmentation. Describe your methods and compare the accuracy with and without them.

清楚列出縮放或標準化公式、增強的機率與角度，以及哪個 split 套用；用相同資料與訓練設定比較結果。

## 6. Plot the confusion matrix. Discuss which classes are easily confused and explain possible reasons.

標明列／欄意義、每類張數與正規化方向。挑出具體錯誤格子，對回原圖片與檔名，描述可見的內容。
