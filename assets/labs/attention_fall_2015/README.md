# Attention：從每一步讀取到完整訓練

這組實驗對應李弘毅老師 **2015 秋季 MLDS、2016/01/08 的 Attention-based Model**。三本固定算例各有 16 組，另一本共用實訓 Notebook 包含七個從零訓練的模型。每本都附一份改過輸入、已執行完成的自訂版。

## 從哪裡開始

所有 Notebook 位於專案／離線包根目錄的 `notebooks/`。解壓後保留原本的 `assets/`、`sources/`、`notebooks/` 相對位置。

| Notebook | 內容 | 預設行為 |
| --- | --- | --- |
| `20261122-attention-fall-2015-sequence.ipynb` | 01–16：attention 分數、完整反傳、雙向與金字塔編碼、影像描述、REINFORCE、coverage | 從輸入重算、完整表格與 15 張圖 |
| `20261122-attention-fall-2015-reading.ipynb` | 17–32：兩跳記憶、位置／時間編碼、DMN、閱讀理解、摘要、風格向量 | 從輸入重算、完整表格與 15 張圖 |
| `20261122-attention-fall-2015-spatial.ipynb` | 33–48：STN、雙線性取樣、NTM 定址／寫入／BPTT、Stack RNN | 從輸入重算、完整表格與 15 張圖 |
| `20261122-attention-fall-2015-training.ipynb` | 序列複製／反轉 2 模型、兩段關係閱讀 3 模型、圖形分類 2 模型 | 讀取完整保存訓練，完整表格與 28 張圖 |
| 同名 `*-custom.ipynb` 四本 | 修改過輸入或模型大小的實跑版 | 前三本重算新輸入；training-custom 重訓七個小模型 |

Notebook 已保留輸出，直接開啟即可讀圖與完整表格。表格也存成 HTML／CSV；向量與矩陣以完整數字顯示。

## Python 環境

本次實跑使用 CPU float64、單執行緒，套件版本記在 `requirements.txt`。在專案／解壓根目錄開啟終端機：

```powershell
python -m venv .venv-attention
.venv-attention\Scripts\python.exe -m pip install -r assets/labs/attention_fall_2015/requirements.txt
.venv-attention\Scripts\python.exe -m ipykernel install --user --name attention-fall-2015 --display-name "Attention (Python)"
```

在支援 Notebook 的編輯器中選取 `Attention (Python)` kernel，再執行全部儲存格。Linux／macOS 的虛擬環境 Python 路徑改成 `.venv-attention/bin/python`。

也可以直接用附帶的執行器：

```powershell
.venv-attention\Scripts\python.exe assets/labs/attention_fall_2015/run_notebook.py notebooks/20261122-attention-fall-2015-spatial.ipynb --kernel attention-fall-2015 --output notebooks/attention-spatial-rerun.ipynb
```

執行器以 Notebook 所在資料夾作為工作目錄。輸出檔保留每格結果；第一格仍依設定寫入相應的 `runs/` 子目錄。

## 修改固定算例

前三本的第一個 code cell 都有：

```python
LESSON = "spatial"
OUTPUT_NAME = "spatial-default"
CHANGES = {}
```

`data.json` 的 `added` 是本講義新增數例的輸入。`CHANGES` 依名稱覆寫其中欄位。例如：

```python
OUTPUT_NAME = "spatial-my-example"
CHANGES = {
    "spatial": {
        "theta": [[0.5, 0.1, 0.05], [-0.12, 0.4, -0.03]],
        "eta": 0.02
    },
    "ntm_address": {"gate": 0.4, "beta": 1.4, "gamma": 1.6},
    "stack": {"probabilities": [0.2, 0.6, 0.2]}
}
```

重新執行後，`attention_examples.build(data)` 算出完整結果，Notebook 再取本書的 16 群。實際輸入、結果、CSV／HTML、圖與 `figure-manifest.json` 都寫到 `LAB / "runs" / OUTPUT_NAME`。課堂與原論文表值在 `source_tables`；修改數例時沿用這些來源值。

| 自訂版 | 已實跑改動 |
| --- | --- |
| sequence-custom | match query、softmax 分數與溫度、attention query／beta、coverage penalty |
| reading-custom | 兩跳 query、位置編碼排列、temporal query、風格檢索筆數 |
| spatial-custom | affine θ／步長、NTM gate／beta／gamma、stack actions 與 push／pop 序列 |
| training-custom | seed 20160110、20 次更新、每 5 步評估、batch 8；較小詞彙／hidden／資料量，reading 改 3 實體，長序列改 10／14 |

## 讀取完整訓練

共用 training Notebook 預設 `RUN_NEW_TRAINING=False`，`TRAINING_DIR=LAB/"training"`。它讀原始七模型；選模規則是第 0 步及每 50 步的完整 validation 平均 CE 最低者，完全同值保留較早一步。

| 模型 | 參數 | best step | 一般 test |
| --- | ---: | ---: | --- |
| sequence-fixed | 3,586 | 1,500 | 11／128 整句正確 |
| sequence-attention | 4,130 | 1,500 | 128／128 整句正確 |
| reading-mean | 934 | 0 | 28／128 正確 |
| reading-1hop | 1,222 | 0 | 28／128 正確 |
| reading-2hop | 1,222 | 1,500 | 128／128 正確 |
| spatial-fixed | 832 | 1,500 | 98／128 正確 |
| spatial-attention | 3,942 | 1,350 | 126／128 正確 |

序列模型在長度 12／20 的兩份各 64 題上，整句正確數都是 0；attention 的內容編輯率為 .27604167／.57578125。兩跳閱讀在干擾句測試答對 37／128；該保存模型以補集方式讀取事實，正文有完整 key／value／query／logit 分解。STN 在 shifted 與 low_contrast 分別答對 46／128、53／128，平均 CE 為 4.19815549、2.21682253；同圖失敗對照另存 `figures/129-spatial-matched-failures.png`。

## 重訓一份新 run

第一個 code cell 的 `NEW_CONFIG` 會合併到訓練器的預設設定。改為：

```python
RUN_NEW_TRAINING = True
NEW_CONFIG = {
    "seed": 20160109,
    "steps": 100,
    "eval_every": 20,
    "batch_size": 16,
    "sequence": {"train": 128, "valid": 32, "test": 32, "long_test": 16},
    "reading": {"train": 128, "valid": 32, "test": 32},
    "spatial": {"train": 128, "valid": 32, "test": 32},
}
NEW_TRAINING_DIR = LAB / "runs/my-training-models"
OUTPUT_DIR = LAB / "runs/my-training-analysis"
TRAINING_DIR = NEW_TRAINING_DIR
```

接著沿原本的：

```python
if RUN_NEW_TRAINING:
    new_result = train.run_training(TRAINING_DIR, NEW_CONFIG)

t = T.load(TRAINING_DIR)
table_manifest = T.prepare_tables(t, OUTPUT_DIR)
prediction_tables = T.save_predictions_tables(t, OUTPUT_DIR)
figures = T.make_figures(t, OUTPUT_DIR)
```

執行全部儲存格。共用 Notebook 的三套圖表會分析同一份新 run。已附 `training-custom.ipynb` 保留 `RUN_NEW_TRAINING=True`；再次執行會按第一格設定重新產生七個小模型。

之後只想重讀這份 run，把第一格路徑賦值明確改為：

```python
RUN_NEW_TRAINING = False
TRAINING_DIR = LAB / "runs/my-training-models"
OUTPUT_DIR = LAB / "runs/my-training-analysis"
```

保留 `T.load(TRAINING_DIR)` 與後續分析。`TRAINING_DIR` 是模型、資料、batch、checkpoint、逐筆預測與 probe 的共同入口。

## 指定一筆保存的 probe

共用 Notebook 後段可改：

```python
INSPECT_MODEL = "spatial-attention"
INSPECT_STAGE = "best"
INSPECT_SPLIT = "low_contrast"
INSPECT_SAMPLE = 3
```

原始 run 對各 split 的第 0–3 筆都保存中間值與梯度。`saved-probes` 表列出所有可選項。序列 greedy 解碼只讀 active mask 與第一次 EOS 前的有效步驟，teacher-forced 輸出另表保存。

其他樣本的類別機率已在 `stages/` 完整保存。需要任意一筆新的 STN 前向與反傳時，在 training Notebook 第一格載入完畢後執行：

```python
import torch

model, cfg, spec = train.load_saved_model(
    TRAINING_DIR, "spatial-attention", stage="best"
)
arrays = dict(np.load(TRAINING_DIR / "data/spatial/shifted.npz"))
sample_index = 17
batch = train.tensor_batch(arrays, np.array([sample_index]))
batch["images"].requires_grad_(True)

out = model(batch, trace=True)
loss = torch.nn.functional.cross_entropy(out["logits"], batch["targets"])
image_gradient = torch.autograd.grad(loss, batch["images"])[0]

print("theta:", out["theta"].detach().numpy())
print("crop:", out["crop"].detach().numpy())
print("probabilities:", torch.softmax(out["logits"], -1).detach().numpy())
print("image gradient:", image_gradient.detach().numpy())
```

這段讀保存的最佳參數，重新計算所選影像。

## 檔案對照

| 檔案／資料夾 | 保存內容 |
| --- | --- |
| `data.json`、`results.json` | 48 群固定輸入、全部前向／反向數值、原典表值 |
| `attention_core.py`／`attention_examples.py` | NumPy 公式與建立 48 群的入口 |
| `attention_training.py` | 資料生成、七模型、顯式 Adam、評估與 probe |
| `notebook_tools.py` | 固定算例完整表格與 45 張數值圖 |
| `training_notebook_tools.py` | 指定 run 的完整預測表與 28 張實訓圖 |
| `training/data/<family>/<split>.npz` | 所有樣本與生成條件 |
| `training/batches/<family>.npz` | 每次實際使用的 minibatch index |
| `training/models/<id>/updates.npz` | 每步 raw gradient、loss、裁切係數、最後 Adam 狀態 |
| `training/models/<id>/first20.npz` | 前 20 次更新前後 θ／m／v／裁切梯度 |
| `training/models/<id>/checkpoints.npz` | 第 0 步與全部定期保存參數 |
| `training/models/<id>/history.json` | train／validation 曲線與當時最佳步數 |
| `training/models/<id>/stages/` | initial／best／last 對每份 split 的完整輸出 |
| `training/models/<id>/probes/` | 逐步 hidden、讀取／寫入／crop 與梯度 |
| `runs/` | 原版／自訂版表格、圖、自訂小模型 |
| `figures/129-spatial-matched-failures.*` | 本文追加的兩組同圖失敗對照與精確數字 |
| `spatial_failure_figure.py` | 由保存 run 重製第 129 圖 |

原課 PDF／PPTX／講者備註、完整錄影與 Audio API 轉錄、兩段補充影片、引用原典及逐頁／時間索引位於根目錄的 `sources/` 與 `assets/`。正文圖說可跳到原片時間，原典引用使用實體 PDF 頁碼。
