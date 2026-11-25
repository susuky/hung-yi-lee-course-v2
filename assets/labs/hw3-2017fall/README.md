# 2017 Fall HW3：圖像情緒分類、模型觀察與完整實作

先開根目錄的 `lesson.html` 閱讀 80 節圖解與 40 題練習，或直接開 `notebooks/20261121-ml2017fall-hw3.ipynb` 操作。所有檔案維持解壓後的目錄關係。

## 開始操作

在解壓根目錄建立 Python 環境，安裝依賴：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r assets/labs/hw3-2017fall/requirements.txt
python -m ipykernel install --user --name hw3-2017fall --display-name "HW3 2017 Fall"
jupyter notebook notebooks/20261121-ml2017fall-hw3.ipynb
```

在 Notebook 選擇 **HW3 2017 Fall** kernel，執行 Run All。預設讀保存權重，重新做所選 split 的完整推論、單圖梯度／遮擋、feature maps、filter ascent、class ascent、FGSM 與 CSV 預測。這份保存版使用 Python 3.12.14／PyTorch 2.15.0+cpu；原 TA 的 Python 3.5、Keras 2.0.8 程式另外保存在 sources/code。

## 想改哪個問題

| 參數 | 會重新計算的內容 |
|---|---|
| MODEL_NAME / CHECKPOINT / SPLIT | cnn_raw、cnn_unit、cnn_aug；initial、best、last；train、valid、public、private |
| CASE_ROW / TARGET_CLASS | 原 FER CSV 的零起算 row；None 採預測類別，或指定 0–6 |
| MASK_THRESHOLD / OCCLUSION_SIZE | 機率梯度遮罩門檻，以及遮擋方塊的邊長／步距 |
| FILTER_LAYER / FILTER_ID | conv1 的 8 個或 conv2 的 16 個 filter |
| ASCENT_STEPS / ASCENT_LR | 輸入上升的步數與步長，會連中間圖一起更新 |
| CLASS_ID / CLASS_STEPS | 指定七類之一的 logit 最大化 |
| EPS_GRAY / ADV_COUNT | 灰階擾動上限與 PrivateTest 前幾張圖片，例如 4、256 |

改參數後從參數格往下執行。要改 16 組手算輸入，修改 `hw3_examples.py` 對應函式，再從「重算16組小例」往下執行；該格會 reload 模組。結果與新圖寫入 `assets/labs/hw3-2017fall/notebook-output/`。

## 四個模型與選模

完整訓練共用 25,837 張 train、2,872 張 validation、20 輪、batch 128、Adam .001。每類以 Python round 留約 10% 作 validation；.5 平手取最近偶數。各模型選最高 validation accuracy，平手取較早 epoch，epoch 0 也參與。

| 模型 | 參數 | 最佳 epoch | Validation | PrivateTest |
|---|---:|---:|---:|---:|
| cnn_raw | 104,167 | 7 | 1323/2872 | 1681/3589 |
| cnn_unit | 104,167 | 16 | 1419/2872 | 1780/3589 |
| cnn_aug | 104,167 | 20 | 1413/2872 | 1771/3589 |
| dnn_unit | 104,047 | 19 | 1127/2872 | 1383/3589 |

符合原題 CNN 要求的三個候選中，validation 選出 cnn_unit。`submission/model.pt` 保存它的 best epoch 16。raw 使用 0–255；unit 除 255；aug 另加訓練時鏡射與整數平移。每個模型保留 initial、step1、best、last、optimizer、全部評估、20 輪順序、首步導數與實際 augmentation 配碼。

## 資料與原始版本

`sources/datasets/ml2017-fall-hw3/` 包含 TA Dropbox 的 `ta-train_pixels.pkl`、公開保存的 `fer2013-original.csv.zip` 及已解析的 NPZ。TA 的 28,709 張圖片，全部 66,145,536 個灰階值與 FER CSV Training 部分同序相等。emotion 與 Usage 欄取自該原 CSV；PublicTest、PrivateTest 各 3,589 張。完整對照在 sources/notes 的 ta-fer-pixel-comparison 與 independent-training 報告。

從原檔重新產生陣列與 CSV：

```bash
python assets/labs/hw3-2017fall/prepare_sources.py --export-csv
```

這會寫出 `csv-data/train.csv`（label,feature）與 `csv-data/fer-heldout.csv`（id,feature）。Fall 歷史作業的規則保存在原 17 頁投影片。原 Report 範本第 2 題是 normalization／augmentation，Fall 投影片第 2 題是相近參數 DNN；講義與實驗一起完成兩組比較。

## 訓練與預測

原題介面為 train 一個位置參數、test 兩個位置參數。在 Git Bash／bash 中：

```bash
bash assets/labs/hw3-2017fall/hw3_train.sh "path with spaces/train.csv"
bash assets/labs/hw3-2017fall/hw3_test.sh "path with spaces/test.csv" "path with spaces/prediction.csv"
```

shell 使用目前 PATH 的 Python；可用 `HW3_PYTHON` 指定環境中的 Python 完整路徑。train 會用輸入 CSV 建立 unit CNN、跑預設 20 epochs，將所選模型寫入 `assets/labs/hw3-2017fall/submission/model.pt`。test 依 CSV 的原順序保留文字 ID，輸出 `id,label`。輸入欄位接受 `feature` 或 `pixels`。

也可以直接使用 Python：

```bash
python assets/labs/hw3-2017fall/submission_cli.py train train.csv
python assets/labs/hw3-2017fall/submission_cli.py predict test.csv prediction.csv
```

要重跑本文四模型比較，把 Notebook 的 RUN_TRAINING 改為 True，從頭 Run All。訓練段在第一次讀取模型／結果之前；依保存切分及順序跑四模型，接著重建所有診斷。完成後用本次表格和圖寫自己的 Report，再將 RUN_TRAINING 改回 False。

## 程式與結果

| 檔案 | 內容 |
|---|---|
| hw3_examples.py / results.json | 16 組完整算例，卷積／共享梯度／pooling／Adadelta／FGSM等 |
| face_lab.py | 原 TA 五層 CNN 現代轉寫、四模型訓練、評估與資料流程 |
| face_diagnostics.py | 14 張圖三種梯度、504 次遮擋、48 條 filter ascent、7 類 class ascent、FGSM |
| hw3_notebook.py | 參數格對應的即時計算 |
| hw3_figures.py | 17 張完整實驗圖 |
| training/summary.json | 四模型所有 split 的 initial／best／last 結果 |
| training/diagnostics.json / .npz | 固定 best16 診斷、梯度、上升路徑、實際擾動 |
| Report-example.pdf | 三頁五題實驗報告，含每題 Collaborators 欄 |
| sources/notes/*independent*.json | 獨立算式／首步／推論／診斷與可攜操作的覆核範圍 |

原 TA HTML、六個程式區塊、17 頁 PDF／PPTX、Report、GitHub／Dropbox 教材、Simonyan／FGSM 論文與 Keras 指定文章都收入包內。完整讀取範圍見 `sources/notes/20261121-ml2017fall-hw3-full-source-reading.json`。
