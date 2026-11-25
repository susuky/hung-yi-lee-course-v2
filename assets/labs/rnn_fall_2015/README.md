# RNN 記憶與訓練實驗

這份實驗包配合 2015 秋季的「Neural Network with Memory」與「Training RNN」。四本 Notebook 分別提供 48 組完整算例、兩個合成任務的十二種訓練組合，以及各自已執行的自訂版本。輸入、每一步前向與反傳、參數更新、完整預測和圖表都保留在包內。

## 從哪一本開始

| Notebook | 執行內容 | 當次輸出 |
|---|---|---|
| [固定算例](../../../notebooks/20261123-rnn-fall-2015-math.ipynb) | 從可編輯的 CONFIG 重算全部 48 群 | 96 份完整 CSV、33 張圖 |
| [固定算例自訂版](../../../notebooks/20261123-rnn-fall-2015-math-custom.ipynb) | 改初始狀態、CTC 機率、截斷範圍、gate 輸入與 optimizer 等設定後重算 | 獨立的 data、results、96 份 CSV、33 張圖 |
| [訓練實驗](../../../notebooks/20261123-rnn-fall-2015-training.ipynb) | 讀取原十二模型，另依 CONFIG 實際訓練十二個短實驗模型 | 完整訓練紀錄、CSV、30 張圖 |
| [訓練實驗自訂版](../../../notebooks/20261123-rnn-fall-2015-training-custom.ipynb) | 更換 seed、hidden width、資料量、序列長度、步數與 optimizer 參數，實際重訓 | 獨立保存的十二模型與 30 張圖 |

兩個訓練任務是 recall 與 adding。每個任務各使用 tanh RNN、LSTM、GRU、SCRN、IRNN、0.01I 初始化的 IRNN 六種 cell。原實驗每模型訓練 1,200 步，合計 14,400 步；Notebook 預設短實驗每模型 180 步，自訂版每模型 240 步。

## 安裝與執行

已執行版本使用 Python 3.12、CPU PyTorch。先在解壓後的專案根目錄安裝依賴：

~~~text
python -m pip install -r assets/labs/rnn_fall_2015/requirements.txt
~~~

可直接開啟 Notebook 後選 Run All，也可用隨包 runner。以下各行可直接貼入 PowerShell、Command Prompt 或一般 shell：

~~~text
python assets/labs/rnn_fall_2015/run_notebook.py notebooks/20261123-rnn-fall-2015-math.ipynb
python assets/labs/rnn_fall_2015/run_notebook.py notebooks/20261123-rnn-fall-2015-math-custom.ipynb
python assets/labs/rnn_fall_2015/run_notebook.py notebooks/20261123-rnn-fall-2015-training.ipynb
python assets/labs/rnn_fall_2015/run_notebook.py notebooks/20261123-rnn-fall-2015-training-custom.ipynb
~~~

runner 使用執行這個命令的 Python 環境，將 Notebook 的工作目錄設在其所在資料夾，並產生同名 `.execution.json`。如要把執行後的 Notebook 另存到新位置：

~~~text
python assets/labs/rnn_fall_2015/run_notebook.py notebooks/20261123-rnn-fall-2015-math.ipynb --output runs/rnn-my-notebook.ipynb --timeout 1800
~~~

`--output` 設定 Notebook 的保存位置。實驗資料的目錄由 Notebook 內的 `OUT` 或 `CONFIG['run_name']` 決定。

## 修改固定算例

固定算例 Notebook 的 `CONFIG` 對應 `data.json` 內的 `added`。列出的欄位取代原值，其餘矩陣沿原輸入。第 24、46、47 群的研究原表保留來源設定。

例如：

~~~python
OUT = LAB / 'runs/math-my-change'
CONFIG['bptt']['eta'] = 0.03
CONFIG['bptt']['detach_before'] = [1, 3]
CONFIG['scrn']['alpha'] = 0.8
CONFIG['clipping']['threshold'] = 0.8
DATA = mt.prepare_inputs(CONFIG)
~~~

接著 Run All。當次 `data.json`、`results.json`、`config.json`、`csv-index.json` 與圖表會寫入 `OUT`。每群的 inputs、outputs 各有一份 CSV；`path_json` 指明數值在完整結果中的位置，`type` 與 `value_json` 保留型別及完整浮點值。Notebook 會展開所有中間值，沒有只顯示表格前幾列的步驟。

自訂版另在第 33 群加入接近不穩定 fixed point 的參數：
`w=5`、`x0=0.5`、`b=-2.612296656009273`。在本次步長 0.05 下，初始 loss 約 0.00601256，原始梯度更新後約 0.09，norm 裁切到 1 後約 0.01891064。兩條路徑都由更新後的完整 50 步前向重新計算；讀圖時可同時比較移動距離、梯度方向與新 loss。

## 修改訓練實驗

訓練 Notebook 第一個 code cell 包含完整 `CONFIG`。新實驗請給新名稱：

~~~python
CONFIG['run_name'] = 'training-my-change'
CONFIG['training']['seed'] = 913
CONFIG['training']['hidden'] = 5
CONFIG['training']['steps'] = 240
CONFIG['training']['learning_rate'] = 0.004
bundle = lesson.prepare(CONFIG)
~~~

`lesson.prepare` 會實際訓練 `CONFIG['training']` 指定的新模型，保存在 `runs/<run_name>/training`；同時讀取原 `training/`，供圖表比較。後面的圖與表使用同一個 bundle。

Notebook 的完整章節使用 recall、adding 兩個任務與六種 cell。若只想重訓特定組合，可用 trainer CLI，將設定存成 JSON：

~~~text
python assets/labs/rnn_fall_2015/rnn_training.py --output runs/rnn-my-experiment/training --config my-rnn-config.json
~~~

JSON 可改 `tasks`、`families`、`hidden`、`context`、資料量、`recall_length`、`adding_length`、`long_multiplier`、`steps`、`batch_size`、`checkpoint_every`、`learning_rate`、`rho`、`epsilon`、`clip_norm` 等欄位；未列出的值沿 trainer 預設。單獨訓練某一任務或 cell 時，可直接讀當次 `results.json` 與該模型目錄。

讀取同一個已保存最佳模型的其他句子，可在 Notebook 已建立 bundle 後呼叫：

~~~python
probe = lesson.get_probe(bundle, 'original', 'recall', 'lstm', 'test', 7)
~~~

這會以保存的 checkpoint 計算該句完整前向與反傳，保存到當次輸出目錄的 `additional-probes`。原先保存的 sample 0、1 直接讀取既有檔案。

## 保存檔案

以下路徑以本 lab 為基準：

| 路徑 | 內容 |
|---|---|
| `data.json`、`results.json` | 正式 48 群完整輸入與結果 |
| `rnn_core.py`、`rnn_examples.py` | 前向、BPTT、CTC、搜尋、optimizer 與算例入口 |
| `rnn_training.py` | 兩個合成任務、六種 cell、完整訓練與重讀入口 |
| `training/config.json`、`training/results.json` | 原十二模型的設定、選模與全部結果索引 |
| `training/data/<task>/` | 每個 split 的輸入、目標、mask、共同 minibatch 索引 |
| `training/models/<task>--<family>/updates.npz` | 每次更新前後參數、raw/used 梯度、optimizer state |
| `training/models/<task>--<family>/checkpoint-*.npz` | 初始狀態及每個 checkpoint |
| `training/models/<task>--<family>/predictions/` | initial、best、last 的所有 split 預測 |
| `training/models/<task>--<family>/probes/` | 指定句子的每步 state、gate、輸出與完整反傳 |
| `runs/math-default/`、`runs/math-custom/` | 兩本固定算例 Notebook 的實際輸出 |
| `runs/training-default/`、`runs/training-custom/` | 兩本訓練 Notebook 的新模型、CSV、圖與索引 |

## 讀實驗結果時的條件

Recall 只在 read 時刻計分，目標是最近一次 write 或 reset 留下的值。query accuracy 以全部 read 次數為分母；sequence exact accuracy 要求整句所有 read 都答對。加長序列時，產生器保留指令機率，因此也會改變 read 的數量。要單獨比較等待距離，可以固定其餘指令，拉開同一個 write→read 的間隔。

Adding 的目標是兩個標記位置的數值和，只有最後輸出進入 MSE。永遠猜 1 的母體 MSE 是 1/6；每個保存 split 另有以實際 targets 計算的基準。配對干擾實驗把未標記數值乘 3，保持目標不變；較長序列使用三倍長度。

原模型依完整 validation objective 選 checkpoint，step 0 也列入候選。同一任務的六種 cell 共用資料與 batch 索引，hidden width 一致，參數量按各 cell 實際結構計算。Notebook 的短實驗有自己的資料、更新量與選模結果；adding 的短實驗多數仍接近常數 1 的基準，圖說依保存數值呈現。

## 原課與來源

- [記憶與應用原稿：43 頁](../../../sources/pdf/mlds2015-rnn-v4.pdf)
- [RNN 訓練原稿：28 頁](../../../sources/pdf/mlds2015-rnn-training-v6.pdf)
- [逐頁、錄影時間與講者備註對照](../../../sources/notes/20261123-rnn-fall-2015-full-page-time-index.json)
- [原課完整閱讀紀錄](../../../sources/notes/20261123-rnn-fall-2015-full-author-original-reading.json)
- [Pascanu／Sutskever 原典閱讀](../../../sources/notes/20261123-rnn-fall-2015-full-author-pascanu-sutskever-reading.json)
- [Cho／SCRN／IRNN 原典閱讀](../../../sources/notes/20261123-rnn-fall-2015-full-root-variant-primary-reading.json)
- [網頁、原程式與早期語音原典](../../../sources/notes/20261123-rnn-fall-2015-full-author-web-and-early-speech-reading.json)

原課共 71 頁、36 份非空講者備註，兩段錄影合計 9,293.056 秒；逐字稿由 Audio API 分成 27 段處理，時間索引保留與原片的對應。研究原表、原課示意與本講義新增完整算例都在講義及 inputs 中標明來源。

## 已完成的數值與執行核對

固定 48 群由獨立實作核算；原十二模型全部 14,400 次更新、252 個 checkpoints、180 份預測檔與 216 份探針由獨立 NumPy 前向及手寫 BPTT 核對。四本 Notebook 均已實際 Run All，完整 CSV、HTML 表與原尺寸圖已讀回；固定兩本亦在獨立複製的目錄執行。

正式紀錄位於 `sources/notes/20261123-rnn-fall-2015-full-*`，包括 math-output-review、math-native-figure-review、root-numeric-review、root-custom-numeric-review、root-training-review 與 training-notebook-handoff。
