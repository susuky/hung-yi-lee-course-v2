# Special Networks：跟著小矩陣算一遍

三篇講義共用這份練習。Notebook 共54格，其中23格程式，附七張已執行的圖。

## 執行

使用 Python 3.12，安裝 numpy、matplotlib、jupyter。開啟 special_networks_2017_fall.ipynb，依序執行全部儲存格。
若只要重新產生固定結果與圖，執行：

    python special_networks_lab.py

程式使用 NumPy float64。每一節的輸入、中間值、解析梯度及差分結果都保存在 results.json。

## 章節

1. 共享卷積、embedding軸、pooling、轉置卷積、感受野與GLU。
2. Spatial Transformer雙線性取樣、對座標與參數的導數、輸入的兩條梯度。
3. Highway的三條輸入梯度、Grid LSTM兩條記憶與2×2展開。
4. Pointer機率、重複詞copy、兩跳Memory、完整NTM定址及erase/add、soft stack。
5. 凸包完整正確率與面積覆蓋的固定幾何例子。

數值例子的陣列與目標由講義編寫；課堂取樣座標和原論文表格在Notebook中註明。原始課程：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html
