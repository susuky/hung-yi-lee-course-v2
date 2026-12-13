# More Tips 2015：三篇圖解講義

先開啟 index.html，可直接閱讀三篇講義、106 張圖、112 題測驗與28份逐步詳解。圖旁原片連結可跳到本地完整錄影的對應時間。

## 重跑 Notebook

在解壓後的根目錄執行：

    python -m pip install -r requirements.txt
    python -m jupyter lab

依序開啟：

| 講義 | Notebook | 當次結果 |
|---|---|---|
| Activation、Maxout、Softmax與前處理 | notebooks/20261121-deepmore2015-activation.ipynb | runs/deepmore2015-activation/run_results.json |
| Momentum與適應式學習率 | notebooks/20261121-deepmore2015-optimizers.ipynb | runs/deepmore2015-optimizers/run_results.json |
| Weight decay與Dropout | notebooks/20261121-deepmore2015-dropout.ipynb | runs/deepmore2015-dropout/run_results.json |

三本都能從根目錄或 notebooks/ 資料夾開啟，選 Run All。最上方設定格可改輸入、參數、步數與保留率；後續數值、圖與標題會依這次設定重算。每次產生的圖和 JSON 放在表中的同一個 runs/ 資料夾。

也可用命令列執行全部：

    python run_notebooks.py all

單獨執行時，把 all 換成 activation、optimizers 或 dropout。執行完成的 Notebook 副本放在 runs/。

## 檔案

- assets/labs/deepmore2015/deepmore2015_examples.py：12組固定算例與全部中間量。
- assets/labs/deepmore2015/deepmore_notebook.py：三本共用的可改參數計算及繪圖。
- assets/labs/deepmore2015/results.json：講義固定算例結果。
- assets/labs/deepmore2015/notebook-results/：保存的預設Notebook結果。
- sources/video/：本堂兩段完整MP4；sources/transcripts/ 為24段Audio API轉錄。
- sources/pdf/、sources/pptx/、sources/papers/：官方版本、講者備註來源與引用原典。
- sources/notes/20261121-deepmore2015-full-coverage.json：全片25段連續時間範圍與講義落點。
- sources/notes/20261121-deepmore2015-full-recording-identity.json：Flash與MP4的91個章節對照。
- reports/：來源、內容、獨立算例與Notebook執行閱讀紀錄。

原片第2段的網址標為v7，成片顯示95張投影片；下載的更新v7是94頁。講義在相關圖旁保留這個版本差異，並使用修正後的推導。
