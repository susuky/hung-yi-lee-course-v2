# 2015 秋 HW2：RNN 語音序列實驗

從逐列 posteriorgram、句界與 label 對齊，走完逐時刻 RNN、完整／截斷 BPTT、RMSProp、validation 選模、平滑與提交 CSV。

## 開啟與重跑

專案或離線包根目錄的兩本 Notebook：

- `notebooks/20261122-hw2-fall-2015.ipynb`：重算 24 組固定例，讀取完整六模型實驗。
- `notebooks/20261122-hw2-fall-2015-custom.ipynb`：改動固定例的輸入與參數，並實際訓練六個 sigmoid 模型。

先在 Python 3.12 環境安裝依賴，再從根目錄執行：

```bash
python -m pip install -r assets/labs/mlds2015_fall_hw2/requirements.txt
python assets/labs/mlds2015_fall_hw2/run_notebook.py notebooks/20261122-hw2-fall-2015.ipynb
python assets/labs/mlds2015_fall_hw2/run_notebook.py notebooks/20261122-hw2-fall-2015-custom.ipynb
```

`run_notebook.py` 使用啟動它的同一個 Python 執行全部 cells，並在 Notebook 旁寫 execution JSON。預設保存版讀原實驗；自訂版每次執行都重新產生自己的資料、初始化與更新。

本次實跑環境為 Python 3.12.14、NumPy 2.5.4、pandas 3.1.1、Matplotlib 3.11.2、Pillow 13.0.0、nbformat 5.11.1、nbclient 0.11.0、jupyter_client 8.10.0、ipykernel 7.4.0。

## 檔案與資料流

| 路徑 | 用途 |
|---|---|
| `data.json` | 24 組固定例的完整輸入；19 參數小 RNN 使用 tanh |
| `hw2_core.py` | NumPy 前傳、BPTT、雙向、loss 分母、RMSProp、parser、編輯距離 |
| `hw2_examples.py` | 從輸入重建 24 組中間值與結果 |
| `results.json` | 固定例保存結果 |
| `48_idx_chr.map` | 原期別 48 音素、index、提交字元；sil=37/L |
| `hw2_training.py` | 合成或外部序列實訓、選模、保存模型與 predict CLI |
| `training/` | 完整六模型的原實驗；60 epochs、2,880 次更新 |
| `runs/notebook-default/` | 預設本重算的固定結果、全部表格與圖 |
| `runs/notebook-custom/` | 自訂本重算結果及新六模型訓練 |
| `notebook_tools.py` | 完整表格匯出及依指定 run 繪圖 |

每本輸出都包含 `data.json`、`results.json`、`tables/*.csv`、`tables/*.html`、`figures/*.png` 和 `notebook-output-index.json`。CSV 保留 17 位有效數字；複合值採 JSON 格式。

## 改固定輸入

Notebook 的 `INPUTS` 從 `data.json` 載入；修改後直接呼叫 `examples.build_results(INPUTS)`。可改三步 X、y、h0、全部權重、L2、SGD、clipping、RMSProp、字串與平滑設定。若改 hidden 大小，同步調整 Wx、Wh、bh、Wo、h0 與雙向支路的矩陣 shape。

只重算固定例也可用：

```bash
python assets/labs/mlds2015_fall_hw2/hw2_examples.py --data my-inputs.json --output runs/my-fixed/results.json
```

每個時刻都有完整 forward／backward 欄位。矩陣採行向量，Wx 的 shape 是 input×hidden，Wo 是 hidden×class。padding 的狀態保留前一格，輸入梯度和 loss 權重為零。完整實訓可選 `activation="tanh"` 或 `"sigmoid"`。

## 保存實驗與新實驗

`MODE="saved"` 令 `TRAINING_DIR=LAB/"training"`。所有後續表格、曲線、逐句預測與探針都讀這個目錄。

`MODE="train"` 令 `TRAINING_DIR=OUT/"training"`。先換 `RUN_NAME`，再改 `CONFIG`，即可保存另一個實驗。可改 seed、initial_seed、order_seed、hidden、activation、epochs、batch_size、句數、learning_rates、rho、epsilon、clip_norm、l2。三個 family 為：

- `frame`：Wh 固定為零，逐 frame 分類。
- `rnn_full`：完整 BPTT。
- `rnn_tbptt4`：每四個時刻截斷梯度，前傳保持連續。

完整原實驗以同一份初始化、每個 epoch 的相同句子順序比較模型。每個模型先按未四捨五入的 validation 平均編輯距離、frame CE、epoch 選 checkpoint；epoch 0 參與。再於同一 family 的兩個學習率間用相同規則選模型。

原實驗資料由本講義新增：48 維 posteriorgram 內有五個活動音素，段落第一幀帶線索。`long` 沿相同音素順序增加段落長度；`noisy` 保留句子與分段長度，改線索強度和觀測雜訊。實際生成規則及每句分段保存在 `training/data/specifications.json`。

## 讀全部更新與探針

每個模型目錄包含：

- `trace.npz`：全部更新前後參數、raw/clipped 梯度、RMSProp 狀態、batch 索引。
- `first-update.npz`：首批全部輸入、hidden、機率、兩路 hidden 梯度與每時刻參數貢獻。
- `checkpoints.npz` 和 `history.json`：每個 epoch 的參數、train／validation 指標。
- `initial.npz`、`best.npz`、`last.npz`：可重新載入的模型。
- `stages/`：每個狀態在全部 split 的逐 frame 機率與逐句預測。
- `probes/`：test、long、noisy 的句子 0／1，包含完整前傳與 BPTT。

Notebook 的 `TRACE_PARAMETER`、`TRACE_LOCAL_INDEX` 使用矩陣內 row-major、零起算索引；`TRACE_STEP` 選要展開全部座標的更新。`PROBE_SPLIT`、`PROBE_INDEX` 選保存的句子。所有表格從該次 `TRAINING_DIR` 讀取。

## 接外部 .post／.ark／.lab

文字 feature 檔每列為 `完整frame_ID 數值1 數值2 ...`；label 檔每列為 `完整frame_ID,phone`。最後一段底線後的數字是 frame 順序；標籤依完整 ID 接合。原期別 posteriorgram 為 48 欄，聲學特徵可有其他欄數。parser 保留原特徵值；需要標準化時，先由 train 估計統計量並套用到其他 split，再寫入輸入檔。

在獨立 config JSON 指定：

```json
{
  "hidden": 8,
  "epochs": 20,
  "batch_size": 16,
  "activation": "tanh",
  "external_data": {
    "train": {"features": "my/train.post", "labels": "my/train.lab"},
    "validation": {"features": "my/validation.post", "labels": "my/validation.lab"},
    "test": {"features": "my/test.post"}
  }
}
```

train 與 validation 需附標籤；test 可直接產生預測。執行：

```bash
python assets/labs/mlds2015_fall_hw2/hw2_training.py train --config my-config.json --output runs/my-external-training
python assets/labs/mlds2015_fall_hw2/hw2_training.py predict --model runs/my-external-training/rnn_full-lr0p01/best.npz --features my/test.post --output runs/my-external-training/submission.csv
```

預設 Notebook 的配對圖使用新增的 test／long／noisy 三份語料。外部資料的完整指標、更新與預測直接保存在新訓練目錄。

## 原來源

- [官方 HW2 原題](https://www.kaggle.com/competitions/104-1-mlds-hw2)
- [本地四頁原題閱讀入口](../../../sources/html/20261122-hw2-fall-2015-full/index.html)
- [原 TA 投影片](../../../sources/pdf/mlds2015-theano-rnn.pdf)
- [原 TA 錄影](../../../sources/video/legacy-mlds2015-fall-t01-r009-1.mp4)

官方日期、提交介面、評量方式與原 map 在講義逐項對齊。三步算例及六模型合成資料實驗由本講義新增。
