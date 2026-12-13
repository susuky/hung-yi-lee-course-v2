# Transfer Learning：選路、凍結與零樣本查表

從 notebooks/20261121-transfer-spring2017.ipynb 開始，依序執行 38 格內容。18 格程式會重算四組小例子，並讀取已保存的十二條完整訓練結果。

## 安裝與開啟

在解壓縮資料夾執行：

    python -m pip install numpy matplotlib notebook
    python -m notebook

完整重訓 Notebook 使用 PyTorch；要執行它，再安裝 torch。

## 可以修改什麼

- PathNet：B 的路徑、輸入、回歸目標、步長與凍結遮罩。後面的 cache、導數、權重、A/B 輸出與圖一起更新。
- DANN：第二列的來源、適應後與目標監督參考值。圖分列百分點與補回差距。
- Hinge：margin 與步長。查看差距達標後的零 loss，以及折點採用的次梯度。
- 屬性查表：圖片的預測向量與保留的屬性欄位，觀察最近候選與並列。

## 保存的完整訓練

notebooks/20261114-transfer-learning2016.ipynb 接到原本十二條訓練路線。experiments/output/transfer-learning-2016 保存資料、mini-batch 計畫、權重、逐筆輸出、學習曲線數據與機制計算；assets/experiments/transfer-learning-2016 保存 13 張圖。

原訓練共 12,000 次更新；本次四組小例子重新計算並通過獨立 268 項比較。你可以先讀保存結果，再選一條路線改設定重訓。

## 來源

- 官方原片： https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/TF.mp4
- 2017 官稿：sources/pdf/ml2020-transfer.pdf
- PathNet v1：sources/papers/transfer2017-pathnet-v1.pdf
- 新算例：assets/labs/transfer-spring2017/transfer_supplement.py
- 預設結果：assets/labs/transfer-spring2017/results.json

原片長 71:23。講義加入 PathNet 的模組與索引選擇，並把 DANN 原表中兩處顯示值與括號比例的差異分列。
