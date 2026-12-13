# Segmental CRF：直接預測片段

開啟 `index.html` 閱讀講義。完整包包含 67 節、48 題選擇題、14 題手算詳解、原片與原稿，以及預設、自訂參數兩份已執行 Notebook。

## 執行 Notebook

在解壓根目錄執行：

```bash
python -m pip install -r assets/labs/sequence2-2015/requirements.txt
python assets/labs/sequence2-2015/run_notebook.py
```

也可執行 `jupyter lab`，開啟 `notebooks/20261122-sequence2-2015.ipynb`，修改前段參數格後選 Run All。從根目錄或 `notebooks` 目錄開啟都能定位程式與資料。

Notebook 有 37 格、19 個程式格，重算 13 組小例、22 句訓練與 12 張圖，預設輸出在 `runs/sequence2-2015-default/`：

| 檔案 | 內容 |
|---|---|
| `math-results.json` | 候選切法、特徵、分數、前後向量、梯度、Hessian 與兩種更新 |
| `training/data.json` | 16 句訓練、6 句驗證及每句完整標記 |
| `training/results.json` | 兩個 CRF 的每一步梯度、checkpoint、全部預測；perceptron 的每次呈現 |
| `training/candidate-features.npz` | 每句所有候選的特徵矩陣 |
| `tables/` | 114 份完整欄位 CSV，含全部最終預測 |
| `figures/` | 12 張由當輪結果產生的圖 |
| `config.json`、`run-summary.json` | 當輪參數與輸出入口 |

重跑會更新同名輸出。修改 `OUTPUT_NAME` 可為新一輪另取資料夾名稱。

## 可以改哪些參數？

`MATH_CONFIG` 的 `text` 可用「李宏毅先生」或「這位是李宏毅先生」；這兩句的正確路徑已明列於程式。`weights`、`max_length` 改變分數與候選數；`gradient_eta`、`crf_l2` 改變 CRF 的一步更新；`length_weights` 用於需要保存前段長度的例子。

`TRAIN_CONFIG` 控制 22 句實訓的 `steps`、`eta`、`l2`、`perceptron_epochs`、`checkpoint_every`。`SPEECH_DURATION_STRENGTH` 是語音例子的段長係數。

包內 `notebooks/custom/20261122-sequence2-2015.ipynb` 已用八字句、最大段長 4、不同權重與步幅、300 次 CRF 更新、12 輪 perceptron 重新執行。它的保存輸出在 `runs/sequence2-2015-custom/`。要再跑這份設定：

```bash
python assets/labs/sequence2-2015/run_notebook.py --notebook notebooks/custom/20261122-sequence2-2015.ipynb
```

## 算例與資料

原課給定 `w=(3,1,3)`。本課 O 表示人名，X 表示其他；顯示的 `(start,end,label)` 使用從 1 開始、包含兩端的座標。Python 的內部切片使用 `[b,e)`。

`results.json` 保存 13 組預設算例，`segmental_examples.py` 可單獨重算：

```bash
python assets/labs/sequence2-2015/segmental_examples.py --out my-results.json
```

22 句是本講義明列的教學資料。三種方法使用同一份 16／6 句切分；三特徵 CRF、四特徵 CRF 以驗證 NLL 選 checkpoint。預設驗證整句正確數依序為 3／6、6／6；三特徵 perceptron 在固定順序下反覆更新，最後為 0／6。講義逐句列出邊界、逐字與人名 F1 的差異。

訓練程式也能獨立執行，`--config` 讀 JSON 物件：

```bash
python assets/labs/sequence2-2015/train_teaching_corpus.py --out runs/my-corpus
```

## 原課與閱讀

原課是李宏毅 2015/04/17 的 Sequence (2)。完整 49:49.376 錄影由原 EverCam FS 解碼而來，位於 `sources/video/legacy-mlds2015-spring-original-l020-1.mp4`。v8 的 29 頁 PDF、29 張 PowerPoint 及五份備註、九段完整轉錄、33 張採用原幀均在包內。

指定原典 Sarawagi 與 Cohen（2004）八頁全文位於 `sources/papers/sequence1-2015-sarawagi2004.pdf`。兩則原課引用的 JinYong 討論串也已保存。每個推導旁可開啟原頁或對應原片時間。

`reports/` 收錄來源閱讀、13 組獨立驗算與 Notebook 讀回。原片逐段及原稿逐頁對照位於 `sources/notes/20261122-sequence2-2015-full-coverage.json`。
