# 反向傳播：NumPy 算例與 Notebook

這份教材使用固定、可手算的例子，從一個神經元推到兩層網路、分支、共享參數與整批資料。

## 開啟 Notebook

開啟 companion.ipynb，選擇裝有本目錄依賴的 Python 環境。檔案已保留 19 個程式格的輸出與三張圖。

若要由命令列重新執行，在本目錄執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

若只要重新計算數值與圖表：

    python backprop_lab.py

## 內容

- 單一 sigmoid 神經元的完整更新，以及三段 chain rule。
- 2 → 3 → 2 全連接網路：全部 17 個參數、前向值、分支貢獻、梯度與一次更新。
- 17 個參數的中心差分比較。
- 分支相加、偏導與總導數、兩次使用同一參數。
- 三筆樣本的平均梯度、大小 2 與 1 的 microbatch。
- 平方誤差、BCE、softmax 交叉熵及其完整 Jacobian。
- 1986 年圖 1 的已發表權重，逐一前向計算 64 種鏡像輸入。
- 將輸入從 (1, −2) 換成 (1, −1)，重新追蹤整條計算。

## 檔案

backprop_lab.py 是全部數值計算與圖表的實作。
results.json 留下主要算例數值，gradient-table.csv 列出 17 個參數，mirror-64.csv 列出全部 64 種鏡像輸入。
run_notebook.py 使用目前啟動它的 Python 執行 Notebook。
requirements.txt 列出重跑依賴。

原論文的 1,425 sweeps 是作者訓練圖 1 模型的描述。本包的鏡像算例直接使用圖上四捨五入後的固定權重。

## 原始來源

- 2017 秋週一 Backpropagation：https://www.youtube.com/watch?v=JSdt1YA-xEY
- 2017 秋週四 Backpropagation：https://www.youtube.com/watch?v=UuoLImnRdJQ
- 官方投影片：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/170925+170928_BackProp.pdf
- Rumelhart, Hinton, Williams (1986)：https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf

課堂由陳縕儂（Yun-Nung / Vivian Chen）授課，投影片註明採用李宏毅老師的教材。
