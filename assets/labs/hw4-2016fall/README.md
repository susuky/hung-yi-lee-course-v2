# 2016 Fall HW4：文件分群

先開啟根目錄的 `lesson.html` 閱讀完整圖解。80 節包含原作業的每個題目、四個 Report 實驗、16 組手算與 40 題練習；圖可以直接點開看原尺寸。三頁 Report 在 `assets/labs/hw4-2016fall/report.pdf`。

## 開始操作

保留解壓後的目錄結構。在根目錄建立 Python 環境並安裝依賴：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name python3
python -m jupyter lab notebooks/20261121-ml2016fall-hw4-document-clustering.ipynb
```

Notebook 已保存完整執行結果。選 Run All 會重算小例、以保存權重重新推論 20,000 則標題、計算全部 5,000,000 列配對、重畫 18 張圖，並產生兩份 CSV。也可在根目錄直接執行：

```bash
python assets/labs/hw4-2016fall/run_notebook.py
```

第一個參數格可以改文件表示、群數、配對題號、關鍵詞群號、近鄰查詢位置與 AE 重建筆數。預設是 LSA100／K=20；LSA100 另有 K=10、40、80，其他表示採 K=20。改好後 Run All。

16 組小例的輸入在 `hw4_examples.py` 各函式。修改後從「重新產生16組算例」往下執行，該格會重新載入模組；表格與圖會用新結果產生。原始資料與訓練模型另存在 data／output，手算修改不會改寫模型權重。

## 兩份 CSV 的用途

- `notebook-output/selected-model.csv`：採用 Notebook 這次選定的 FEATURE／K。
- `notebook-output/fixed-submission-cli.csv`：呼叫原作業兩參數介面，使用 `submission-model.joblib` 的固定 LSA100／K=20。
- 隨附 `output/submission.csv` 是固定模型原來保存的完整結果。

Linux、macOS 或 Windows 的 Git Bash 可執行：

```bash
bash assets/labs/hw4-2016fall/cluster.sh "assets/labs/hw4-2016fall/data" "answer.csv"
```

第一個參數是含 `title_StackOverflow.txt` 與 `check_index.csv` 的資料夾，第二個參數是輸出檔。Shell 會從自身位置找到模型；輸入路徑、輸出路徑與工作目錄可以不同，含空白時保留引號。若要指定 Python，設定 `HW4_PYTHON`。等價 Python 入口：

```bash
python assets/labs/hw4-2016fall/predict.py "assets/labs/hw4-2016fall/data" "answer.csv"
```

輸出欄位為 `ID,Ans`。每個題目 ID 依輸入順序保留；兩個標題的群號相同時輸出 1，否則輸出 0。

## 重做訓練

Notebook 的 `RUN_TRAINING` 位於第一次載入模型之前。設為 True 再 Run All，依序執行資料處理、SGNS／PV-DBOW、AE、十種群聚配置、全配對評估、診斷與投影，最後更新 CLI 模型。這個流程會重寫 output；先另解壓一份，就能保留現有結果作比較。調整設定可直接編輯 `document_lab.py` 的 CONFIG。

原實驗採 20,000 則標題，加上 docs.txt 的 181,563 個可切詞行。AE 訓練 20 輪，SGNS 5 輪，PV-DBOW 10 輪；十個群聚配置各試五個起點。所有表示、標準化與中心只從文字擬合，已發布主題用於後續評分、著色與錯例解讀。固定交件模型事前採 LSA100／K=20，其他配置完整列入比較。

重新訓練完成後把 `RUN_TRAINING=False`，再從「重新產生16組算例」往下跑，即可使用新保存結果分析。根目錄講義與三頁 Report 記錄的是隨包的原實驗；請用這次重算的表格和圖寫自己的 Report。

## 檔案位置

| 路徑 | 內容 |
|---|---|
| lesson.html / lesson.json | 離線完整講義、題目與原圖 |
| notebooks/ | 已執行 Notebook |
| assets/labs/hw4-2016fall/data/ | 原始標題、語料、五百萬配對與已發布標籤 |
| assets/labs/hw4-2016fall/output/ | 詞表、特徵、權重、50 次 KMeans、評分、投影、中間量 |
| assets/labs/hw4-2016fall/notebook-output/ | 這次 Notebook 的圖、計算紀錄與兩份 CSV |
| assets/labs/hw4-2016fall/report.pdf | 依原題四項要求寫成的三頁實驗報告 |
| sources/pdf/ / sources/papers/ | 原作業 28 個 PDF 頁面與本文引用的原論文 |
| sources/html/ | 官方課頁、資料作者說明與 API 原文快取 |
| sources/notes/ | 逐頁閱讀、內容覆蓋、獨立數值與完整推論檢查紀錄 |

原作業封面日期為 2016/11/17，官方課表列 2016/11/18。原稿的評分、截止日期、資料範圍與三頁／12pt Report 要求保留在講義中。

環境版本記錄於 requirements.txt；保存的 scikit-learn 模型由 1.9.1 建立。CPU 即可完成預設推論，資料與模型全數隨包提供。
