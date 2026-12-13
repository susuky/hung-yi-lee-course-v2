# 2022 線性代數 HW3：三個 DCT 問題

original 是正式助教原碼，completed 是本講補完 TODO 的版本。
data 保留正式作業的四份測資，outputs 是實跑輸出。
early-source 保存課程維護者早期的 p3_gen.py、p3.py、test2.png。
dct2022-worked.ipynb 是本講製作且已執行的 Notebook。

在這份 README 所在的資料夾開終端機，執行：

    python -m pip install numpy matplotlib opencv-python-headless
    python completed/p1.py data/test.txt outputs/p1
    python completed/p2.py data/JPEG_example.png outputs/jpeg-color
    python completed/p2.py data/test.png outputs/jpeg-gray
    python completed/p3.py data/messed.png outputs/recovery

Notebook 也從同一資料夾執行。原碼使用相對檔名，方便在 Windows 的中文專案目錄下使用。

## 原始來源

正式 2022 作業：
https://github.com/chiyuanhsiao/Linear_Algebra_2022fall_Hw3

當年課表：
https://googly-mingto.github.io/LA_2022_fall/2022-fall.html

第三題生成程序：
https://github.com/googly-mingto/Linear_Algebra_2022fall_Hw3

2021 歷史版本：
https://github.com/DanielLin94144/Linear_Algebra_2023fall_Hw3/tree/61a8f4b96909797659c1e5881835a4faf4d67a45

## 重做後可對照的數字

第一題五個峰：80、134、204、560、711。
第二題彩色圖輸出：768×616；保留區域非零比例約 0.143971805。
第三題灰階浮點 MSE：約 6.307931884；存成 PNG 後約 6.329266808。
第三題的像素數與平方誤差總和均按一個 702×702 灰階通道計算。
完整數字與程序結果見 results.json。
重跑 experiments/la2022_cosine_transform.py 的完整數值實驗時，另安裝 SciPy：python -m pip install scipy。
