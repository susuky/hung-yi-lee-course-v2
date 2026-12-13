# Matrix Factorization：原片口述算例

這份算例接回 2017 春季 MF.mp4 的兩段說明：PCA 與 SVD 的關係，以及用低 entropy 表達集中的偏好。

## 打開 Notebook

解壓後保留資料夾結構，在解壓資料夾執行：

    python -m pip install numpy matplotlib jupyter
    jupyter notebook notebooks/20261121-mf-spring2017-supplement.ipynb

選 Python 3，執行全部儲存格。Notebook 已附預設輸出，共 21 格、9 段程式、2 張圖。

## 可修改的設定

- matrix 與 rank：比較原矩陣的低秩近似，和先中心化、最後加回平均的 PCA 重建。
- initial_probabilities、lambda_entropy、learning_rate：逐項看 softmax entropy 的梯度與更新。
- 圖上的矩陣列數、平均、SSE、λ、步長、更新前後機率會隨本次計算改變。
- 三個 entropy／平方和對照分布是固定的比較表，Notebook 會明確標示。

## 直接執行程式

在解壓資料夾執行：

    python assets/labs/mf-spring2017/mf_spring2017_supplement.py

程式會輸出 results.json 和兩張圖。Notebook 自己改設定的結果另外保存在 notebook-output/current-results.json。

## 內容與來源

- assets/labs/mf-spring2017：兩組計算、預設數值、兩張圖。
- notebooks/20261121-mf-spring2017-supplement.ipynb：附輸出的 Notebook。
- sources/pdf/morning-factorization2026-mf2017.pdf：官方 8 頁投影片。
- sources/pptx/ml2017-mf.pptx：官方 8 張 PPTX。
- sources/text：PDF／PPTX 文字與講者 notes。
- sources/transcripts：4 段 OpenAI Audio API gpt-transcribe 全片口述。
- sources/notes：全片索引、閱讀紀錄與獨立數值覆核。

原片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/MF.mp4
課表列於 2017/05/25，全片 22:49。

兩組小例子是依原片口頭構想補寫的可重算版本。原專案另有 notebooks/20261115-matrix-factorization2017.ipynb，包含電影評分、遮罩梯度、ALS、冷啟動與 LSA 的完整實驗；該實驗的資料、權重與既有驗證記錄繼續保留在原專案中。
