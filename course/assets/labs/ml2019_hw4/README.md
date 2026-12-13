# 2019 HW4：讓 CNN 的圖有可追的計算

先開離線包根目錄的 index.html，或開 hw4-follow-along.ipynb。講義沿 2019 原投影片、TA sample 與四題 report 展開；配套實驗採用已保存的 2017 Fall FER 參考 CNN。

## 重跑整批

在本資料夾安裝 requirements.txt，執行：

    python -m pip install -r requirements.txt
    python hw4_lab.py --out results-new

程式重新載入七張參考圖、計算三種輸入梯度、24 個 filter 的 160 步上升、七類各兩組 LIME 擬合與 Integrated Gradients。結果寫到指定目錄。圖檔包括原題 16 張 fig1/fig2/fig3，以及七張 fig4、上升中間圖與曲線。

參考 CNN 在原 FER2013 PrivateTest 的完整 confusion matrix 由 reference-confusion.json 保留；其圖是 results/reference-confusion.png。它對應已保存 best16 checkpoint 的 3,589 張評估。

## Notebook

修改參數格中的 CASE_INDEX、TARGET_CLASS、FILTER_LAYER、FILTER_ID、LIME_SAMPLES、IG_STEPS，再從該格往下跑。預設選 happy 參考圖與 conv2 filter 1，會實際重新求梯度、做輸入上升、產生 LIME 與 IG。每個輸出圖都保存在 notebook-output。

## 原題 CSV 介面

    bash hw4.sh path/to/train.csv path/to/output/

或：

    python hw4_lab.py --input train.csv --out output

CSV 欄位使用 label 和 feature（或 pixels），每列有 2304 個灰階數值。程式各類選第一張圖片。使用自己的 HW3 CNN 時，在 hw4_lab.py 替換 CNN architecture 與 load_model，並沿自己的訓練前處理讀入圖片；模型輸出是七類 logits。

## 檔案

- reference-cnn.pt：2017 Fall 教學 CNN 的 best16 權重與來源。
- reference-seven-faces.npz：七張 FER2013 圖、原始列號與標籤。
- reference-provenance.json：原 checkpoint、選圖規則與各圖完整機率。
- hw4_lab.py：saliency、filter ascent、LIME、Integrated Gradients 和輸出流程。
- results/results.json：每張圖的機率、梯度大小、兩種局部擬合、IG 合計及上升設定。
- results/arrays.npz：原圖、梯度、分割編號、mask、IG 與全部 filter 路徑。
- hw4-follow-along.ipynb：已執行且可以改參數的實作。

## 圖的設定

Saliency 對真實類別的 cross-entropy 求輸入梯度，取絕對值並各圖縮放到 0–1。原始單位是輸入像素已除以 255。

Filter ascent 固定模型、改圖片；目標是指定 ReLU 通道的 activation 總和，160 步、步長 0.04、梯度除以 RMS+1e-5，灰階範圍固定 0–1。中間步驟包含活躍通道與零梯度起點的例子。

LIME 以 SLIC 目標約 30 區、1,000 擾動、黑色背景、seed 19 執行。主圖使用全部區域擬合，顯示絕對係數最大的五區；另保存只用五區擬合的比較。覆圖與係數圖均以正紅、負藍表示。

IG 使用黑底、指定類別機率與 128 個中點積分，另以第一張圖的 512 點結果比較數值差。圖上的正負數值對應原圖機率減基準機率。

原作業的 2019 版本、10 分鐘介面、期限與評分方式完整保留在講義與原始來源。參考實驗使用 Python 3.9.15、PyTorch 2.0.0、NumPy 1.24.1、LIME 0.2.0.1、scikit-image 0.24.0。
