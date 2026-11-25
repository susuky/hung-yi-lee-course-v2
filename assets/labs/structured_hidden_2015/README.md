# Structured SVM：框選位置與隱藏變數

這份練習包配合 MLDS 2015 的兩篇圖解講義。兩本 Notebook 各有 20 組可重算的算例；影像實驗另外保存 19 個模型的完整訓練資料、權重、限制集合與預測框。

## 開始閱讀

| Notebook | 內容 |
|---|---|
| `notebooks/20261122-structured-hidden-2015-localization.ipynb` | 框座標、IoU、積分影像、完整枚舉、branch and bound、loss-augmented inference、QP、對偶、cutting plane、抽樣候選與特徵縮放 |
| `notebooks/20261122-structured-hidden-2015-hidden.ipynb` | 跨模型分數、共同訓練、latent completion、初始化、DPM、樹狀推論、語音對齊、情感選句、語法樹、段落、無標記 HMM 與 precision@k |

兩本都已執行，開啟就能看表格與圖。每組算例列出輸入和中間值，完整陣列、候選與軌跡另存 CSV；頁面上的表格連結會帶到相應檔案。

## 執行

在整份練習包的根目錄開啟終端機，先安裝：

```powershell
python -m pip install -r requirements.txt
```

使用專案原目錄時，需求檔放在 `assets/labs/structured_hidden_2015/requirements.txt`。

兩本可以分別執行：

```powershell
python assets/labs/structured_hidden_2015/run_notebook.py --notebook notebooks/20261122-structured-hidden-2015-localization.ipynb
python assets/labs/structured_hidden_2015/run_notebook.py --notebook notebooks/20261122-structured-hidden-2015-hidden.ipynb
```

結果會寫回 Notebook。想另存一本，在指令後面加上 `--output notebooks/my-run.ipynb`。輸出的 CSV、JSON 與圖片會放在 `runs/` 下，由 Notebook 的 `RUN_NAME` 決定資料夾名稱。

## 改參數後會發生什麼

先改第 4 格程式的 `RUN_NAME`，替這次實驗取一個新名稱，再修改 `EDIT`。

- localization：調整像素分數倍率、指定像素的分數增量、QP 的 C；重新計算最佳框、loss-augmented 框與 QP 解。
- hidden：調整 latent C、初始權重、零件變形代價、音素分布的標準差與 HMM 的 EM 輪數；重新計算 completion、零件位置、語音對齊與觀測資料的 log likelihood。

每次 Run All 都會重新計算 40 組固定算例，再將該本的 20 組輸出。更改 `EDIT` 的結果另存 `changed.json`，方便直接對照原算例。

`RETRAIN=False` 讀取已保存的 19 模型實訓，並從完整資料重新整理表格與圖。`RETRAIN=True` 則依 `TRAIN_CONFIG` 產生新資料、重新訓練，結果保存在該次 run 的 `training/`。

想先跑小一點的資料，可改成：

```python
RETRAIN = True
TRAIN_CONFIG.update({
    "seed": 913,
    "side": 6,
    "train_size": 16,
    "valid_size": 12,
    "test_size": 12,
    "C_values": [5.0],
    "latent_seeds": [11],
    "latent_outer_rounds": 4,
    "sampled_boxes": 8,
})
```

這個設定會實際訓練 single、independent、joint、sampled，以及隨機初始化和零初始化的兩個 latent 模型，共 6 個。兩本自訂 Notebook 已分別使用 seed 913、917 完成這組實驗，保留實際輸出。

## 19 模型實驗怎麼組成

原設定用 8×8 灰階影像、3×3 目標，32 張訓練、24 張驗證、48 張一般測試圖。另有低對比、亮度增加 0.1、較大目標三組各 48 張測試圖，共 248 張。每張圖列出全部 1,296 個矩形候選，使用 10 個特徵。

C 取 1、10、100；每個 C 都跑 single、independent、joint、sampled、latent seed 17、latent seed 31，另加一個 C=100 的零初始化 latent 模型，共 19 個。sampled 版本對每筆訓練資料固定抽取 24 個錯誤框；完整推論版本會搜尋全部候選。

先依驗證資料選擇權重與模型，再列出六個資料集上的表現。圖中的 `initial`、`selected outer`、`last` 分別是初始化、驗證選中的外迴圈、最後一輪，方便追出表現是在什麼時候改變。

固定數值 QP 使用 `0.5*||w||² + C*sum(slack)`；影像訓練使用 `0.5*||w||² + (C/n_train)*sum(slack)`。框座標為 `(left, top, right, bottom)`，右邊界與下邊界不包含在框內。

## 從哪裡追完整計算

| 位置 | 可以看到什麼 |
|---|---|
| `assets/labs/structured_hidden_2015/results.json` | 40 組固定算例的完整輸入、輸出與中間值 |
| `assets/labs/structured_hidden_2015/source_tables.json` | 原論文數值表 |
| `assets/labs/structured_hidden_2015/training/summary.json` | 19 個模型與驗證選模結果 |
| `training/data/*.npz` | 影像、gold 框、完整候選、特徵、IoU、損失 |
| `training/models/` | 各模型的訓練軌跡、QP 限制、權重、各階段預測 |
| `runs/structured-hidden-2015-localization/` | 前 20 組算例、參數修改結果、完整 CSV 與 19 張圖 |
| `runs/structured-hidden-2015-hidden/` | 後 20 組算例、參數修改結果、完整 CSV 與 20 張圖 |
| `hidden_core.py`、`hidden_examples.py`、`hidden_training.py` | 推論與最佳化、固定算例、實際影像訓練程式 |

上表的 `training/` 位於 `assets/labs/structured_hidden_2015/`。圖 34、35 同時用在兩本 Notebook，整套共有 37 張不同的計算圖。

數值覆核紀錄包含全部固定算例、逐步 QP 解，以及 19 模型的資料、特徵、預測與選模。這些紀錄與原片、投影片、逐字稿、論文一起收在完整離線包，閱讀時可沿講義中的來源與時間連結回看。
