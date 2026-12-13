# 單像素搜尋與四種音訊變換

這份跟做對應 ML2020 黃冠博助教的 More about Adversarial Attack 兩段課。

## 開始

先解壓完整 ZIP。請保留 Notebook 與 Python 程式在同一個資料夾。

已實跑環境：Python 3.12.14；其餘版本列在 requirements.txt 與 example-output/results.json。

在解壓後的資料夾執行：

    python -m pip install -r requirements.txt
    python adversarial_ta2020_follow_along.py

Windows 若以 Python Launcher 選擇 3.12，可用：

    py -3.12 -m pip install -r requirements.txt
    py -3.12 adversarial_ta2020_follow_along.py

輸出會寫入 adversarial-ta2020-output/。想指定位置：

    python adversarial_ta2020_follow_along.py --output my-results

## 用 Notebook 逐步看

以 VS Code 的 Jupyter 功能，或安裝 JupyterLab 後開啟 adversarial_ta2020_follow_along.ipynb。選擇剛安裝依賴的 Python 環境，執行 Run All。共有 29 格，其中 14 格為程式。

Notebook 會匯入相鄰的 adversarial_ta2020_follow_along.py，所以兩個檔案要一起保留。程式使用 scikit-learn 隨套件附帶的數字資料，執行時不需下載資料或使用 API 金鑰。

## 內容與結果

- 手算差分演化：變異、裁切、交配、還原尺度、評分與替換。
- 訓練 8×8 手寫數字分類器，使用五參數 (x,y,R,G,B) 搜尋一個像素。
- 比較未指定目標、指定目標、省略交配，以及另一張高信心案例。
- 展開 20 ms Hann 視窗、10 ms 位移、26 個 Mel 頻帶與 13 個 MFCC 係數。
- 實算 TDI、RPG、HFA 與 TS 的頻譜、前端與時間條件。
- 更改 TDI 視窗、HFA 頻率與 TS 步距，直接比較結果。

example-output/ 提供已實跑的 9 張 PNG、6 個合成 WAV 與完整 results.json。WAV 使用統一固定增益；圖與數字使用運算原值。

影像實驗的 40 候選、40 代共有 1,640 次搜尋評分，基線與最後機率讀取另外計算。四維平方平均的 40 候選、60 代共有 2,440 次評分。

本地音訊實驗量測合成波形、頻譜及 MFCC；語音辨識的原研究結果在講義中對照原論文與示範音檔。

## 來源

- 助教投影片：https://docs.google.com/presentation/d/1uK9WBUsZtmux-GH5GjqJx8vUKwAY-NrjLHMR0FkSV7Y/edit
- 第1段：https://www.youtube.com/watch?v=tfpKIZIWidA
- 第2段：https://www.youtube.com/watch?v=PaHhMlxFPyU
- 差分演化原教學：https://pablormier.github.io/2017/09/05/a-tutorial-on-differential-evolution-with-python/
- One Pixel Attack v7：https://arxiv.org/abs/1710.08864v7
- Practical Hidden Voice Attacks v1：https://arxiv.org/abs/1904.05734v1
- NumPy FFT：https://numpy.org/doc/stable/reference/routines.fft.html
