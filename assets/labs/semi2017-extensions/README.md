# 半監督學習：程式與實驗

先開啟 notebooks/20261121-semi-supervised-2017.ipynb。Notebook 已保留執行輸出；重新執行時，會重算小型例子並讀取隨附的模型與訓練軌跡。

## 執行

在這個資料夾開啟終端機：

    python -m pip install numpy matplotlib notebook
    jupyter notebook notebooks/20261121-semi-supervised-2017.ipynb

資料夾結構請一起保留。Notebook 會從目前目錄往上尋找 experiments/output/morning-semisupervised2026/results.json。

## 內容

- 四點 EM：責任值、平均、共同變異數、joint 與 marginal likelihood。
- 兩個世界：相同輸入、相同已標記點與相同訓練後模型，按照左右或上下兩種標籤規則評量。
- hard pseudo-label、固定 soft target、entropy 的解析梯度與中央差分。
- 10 輪偽標籤的實際選點索引、輪末機率與錯誤案例。
- 六點 TSVM：全部 16 種指派、5 個可分解、間隔與目標。
- 成對換標籤：保持正類數量，成本由 0.50 降為 0.26。
- 原課九篇文件：七條共有詞連邊與兩條完整路徑。
- 四節點圖：Laplacian、固定端點的直接解與六輪更新。
- 月牙資料：局部／較密連邊、直接解與 1000 步傳播記錄。
- 隱藏表示：相似配對的吸引梯度，以及負配對的排斥梯度。

## 重建完整訓練

隨附結果使用 seed 20161111、CPU float64。完整訓練程式使用 NumPy、PyTorch、Matplotlib：

    python -m pip install torch
    python experiments/morning-semisupervised2026-examples.py --output experiments/output/semi-rerun --figures assets/diagrams/semi-rerun

這會產生一份新的結果與八張圖。原有記錄在 experiments/output/morning-semisupervised2026，含 31 個 EM 狀態、三組各 11 個 logistic 狀態、選點索引、三張圖的矩陣與解。

四組新算例可獨立執行：

    python assets/labs/semi2017-extensions/semi2017_examples.py

## 原始來源

原片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/semi.mp4
官稿：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/semi.pdf

TSVM、entropy、harmonic functions 與 semi-supervised embedding 的原論文連結及使用頁碼，列在 Notebook 最後。
