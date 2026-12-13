# Sequence (1)：HMM、CRF、感知機與結構化 SVM

先開 `index.html` 選一篇閱讀。兩篇講義對應李宏毅 2015 春季 MLDS 的 Sequence (1)，保留原投影片、完整錄影、逐段轉錄、原始論文，以及能直接重跑的算例。

## 閱讀順序

1. **HMM 與 CRF**：從一條路徑怎麼計分，走到 Viterbi、forward–backward、節點與邊機率、CRF 梯度，再讀完整訓練實驗。
2. **感知機與結構化 SVM**：沿同一條小鏈比較更新，再看 margin、完整 QP、cutting plane、one-slack、搜尋與段落模型，最後回到相同資料上的實訓。
3. 每篇末尾有選擇題與逐步詳解。圖片可點開放大；原片時間連結可以直接定位要看的段落。

兩篇共用 40 組固定算例、39 張計算圖、17 個正式訓練模型與 9 張實訓圖。每個實驗的輸入、參數、中間值、完整輸出都保存在本包。

## Notebook

在 Jupyter、VS Code 或其他 Notebook 編輯器開啟：

- `notebooks/20261122-sequence1-2015-hmm-crf.ipynb`
- `notebooks/20261122-sequence1-2015-perceptron-svm.ipynb`

兩本預設讀已保存的 17 個模型。每本另有 `-custom.ipynb`：使用不同 seed、小型資料與四步訓練，已保存執行結果，每個 custom run 各有 9 個模型。兩本預設與兩本 custom 的儲存格、表格和圖片都已執行並保留。

### 安裝與執行

下列指令都在解壓縮後的根目錄執行：

```console
python -m pip install -r assets/labs/sequence1_2015/requirements.txt
python assets/labs/sequence1_2015/run_notebooks.py
```

第二行依序執行四本 Notebook，更新各本的輸出，並寫入 `sources/notes/20261122-sequence1-2015-full-root-notebook-execution.json`。個別實驗也可以在編輯器內逐格執行。

本次執行使用 NumPy 2.5.4、SciPy 1.18.1、Matplotlib 3.11.2、PyTorch 2.15.0+cpu、nbformat 5.11.1、nbclient 0.11.0、ipykernel 7.4.0。計算採 CPU、float64。

### 先改小算例

Notebook 開頭的 `CHAIN` 控制觀測、gold 標籤、權重縮放、轉移加分、學習率、正則化、C 與 loss scale。改好後從頭執行，即可讀到：

- 所有候選路徑與分數，普通與 loss-augmented Viterbi。
- forward／backward、node／edge marginals、觀察與期望特徵。
- CRF、感知機與 SVM 的更新。
- 完整 QP、cutting-plane 軌跡與 one-slack 解。

每次執行的資料表、CSV、圖與設定寫入 `assets/labs/sequence1_2015/notebook-results/RUN_NAME/`。

### 追正式保存模型

```python
RUN_TRAINING = False
TRAINING_SOURCE = LAB / "training"
MODEL = "pos-ewt-rich-crf"
TEST_INDEX = 0
TRACE_STEP = 0
```

`TEST_INDEX=0` 是有兩個 looked 的句子；`1` 是 Room was amazing；`6` 是含 Wendi、has、worked 的句子。`TRACE_STEP` 從 0 開始計數，所以 0 對應第一個更新。

英文模型名稱：

- `pos-ewt-hmm`
- `pos-ewt-word-crf`
- `pos-ewt-rich-crf`
- `pos-ewt-rich-perceptron`
- `pos-ewt-rich-ssvm`

HMM 的計數、平滑候選與預測放在 training 目錄；逐步 optimizer trace 適用於 CRF、感知機與 SVM。用各模型的 `results.json` 項目確認相對目錄。

### 跑自己的實驗，讓兩本共用

先在其中一本設定：

```python
RUN_NAME = "my-ewt-experiment"
RUN_TRAINING = True
TRAINING_CONFIG = {
    "seed": 20150411,
    "synthetic_steps": 50,
    "synthetic_evaluate_every": 10,
    "pos_steps": 40,
    "pos_evaluate_every": 10,
    "suffix2_vocabulary": 16,
}
```

新模型寫到 `LAB / "notebook-results/my-ewt-experiment/training"`。另一本直接讀這份結果：

```python
RUN_TRAINING = False
TRAINING_SOURCE = LAB / "notebook-results/my-ewt-experiment/training"
```

在程式中也可以呼叫：

```python
from pathlib import Path
import sys

LAB = Path("assets/labs/sequence1_2015").resolve()
sys.path.insert(0, str(LAB))
from sequence_training import run_training

run_training(LAB / "runs/my-experiment", {
    "seed": 20150411,
    "pos_steps": 40,
})
```

這時兩本 Notebook 都將 `TRAINING_SOURCE` 指到 `LAB / "runs/my-experiment"`。

## 讀保存資料

| 路徑（相對於 assets/labs/sequence1_2015） | 內容 |
| --- | --- |
| `results.json` | 40 組固定算例的全部輸入與中間值 |
| `training/config.json` | 正式實訓設定 |
| `training/results.json` | 17 模型的 train／valid／test 結果 |
| `training/synthetic-generator.npz` | 基底機率、支援位置與共用 uniform 亂數 |
| `training/dataset-*.npz` 與 `.json` | 輸入、gold、長度、UNK、詞表與選句索引 |
| `training/models/*/stages.npz` | 初始、validation 最佳、最後模型及全 split 預測 |
| `training/models/*/trace.npz` | 每步 batch、w_before、梯度、w_after、Adam 狀態 |
| `training/models/*/checkpoints.npz` | 每次評估權重與感知機 raw_w |
| `training/models/*/checkpoint-metrics.json` | 全 train／valid 指標與當時最佳步數 |
| `training/models/*/probes.npz` | 前八句 test 的完整動態規劃、機率與梯度 |
| `training-figures/tables.json` 與 CSV | 9 張實訓圖的繪圖資料 |
| `notebook-results/` | 四個 Notebook run 的完整輸出與兩組 custom 模型 |

切分依官方 train／dev／test；詞表和字形候選只從本次選中的 train 建立。validation 依全體位置錯誤率、整句錯誤率、逐句錯誤比例平均、較早步數排序，使用保存的未四捨五入值。test 結果隨選中的模型報告。

## 原始材料與授權

原始投影片、PPTX、錄影與轉錄分別保存在 `sources/pdf`、`sources/pptx`、`sources/video`、`sources/transcripts`；論文在 `sources/papers`，逐頁圖與關鍵幀在 `assets/slides` 及課程的擷取目錄。每篇最後的來源清單提供確切檔案和閱讀範圍，講義內的頁碼與原片時間可以直接對照。

英文實驗使用 UD English EWT r2.18。原始三個 split、README 與 CC BY-SA 4.0 授權檔均隨資料保存。圖中「新增實訓」的數字來自本次保存模型；原課與原論文的實驗表保留各自的資料、指標和版本。

原課程網站：https://speech.ee.ntu.edu.tw/~hylee/index.php
