# Caffe：資料、共享梯度、訓練與部署

這份實驗包把 2015/12/18 原課的 Blob、Net、Layer、Solver 接成可執行範例：40 組完整輸入與中間值、原 LeNet 與小模型、三種移轉訓練，以及四份已執行的 Notebook。講義中的原始長訓練保存在 `training/`；每次 Notebook 重跑會把新結果放進自己的 `runs/` 目錄。

## 從哪一本開始

四本都在專案或解壓目錄的 `notebooks/`：

| 檔名 | 內容 |
|---|---|
| `20261122-caffe-fall-2015-graphs.ipynb` | 22 組資料排列、卷積、pooling、BatchNorm、共享梯度、特徵與架構計數 |
| `20261122-caffe-fall-2015-graphs-custom.ipynb` | 同一套計算，已改輸入、前處理、loss 係數與 margin |
| `20261122-caffe-fall-2015-training.ipynb` | 18 組 solver／訓練／部署計算，讀完整五模型，再實際訓練五個短模型 |
| `20261122-caffe-fall-2015-training-custom.ipynb` | 改 solver、seed、資料量與平移，實際訓練另一組五模型 |

每本開始時都會由當次輸入執行全部 40 組，再展示該篇需要的群。每張表都有完整 CSV，圖與表的目錄記在當次 `notebook-output-index.json`。

## 執行環境與啟動

### 從 Git 取得教材時

在專案根目錄執行以下命令，從隨附的完整離線包復原 Caffe 的 Python dependencies、編譯程式及 Python bindings：

```powershell
python -c "from zipfile import ZipFile; z=ZipFile('assets/labs/caffe_fall_2015/caffe-fall-2015-full-lab.zip'); roots=tuple('assets/labs/caffe_fall_2015/runtime/'+name+'/' for name in ('python-deps','build','source')); z.extractall('.', [name for name in z.namelist() if name.startswith(roots)])"
```

`runtime/environment.json` 與授權文件保留在教材內。上述三個執行環境子目錄由離線包展開；完整離線包已包含它們，直接解壓整包後可接續下方啟動步驟。

Notebook 主程式使用一般 Python、NumPy、pandas 與 Matplotlib。數值計算則由 `caffe_runtime.py` 啟動隨附的 2015 Caffe CPU build。

- Caffe runtime：Ubuntu 22.04 x86_64、`/usr/bin/python3.10`，系統提供 Python 3.10 shared library 與 glibc。
- Windows：使用 WSL，launcher 選擇名稱為 `Ubuntu` 的發行版；該發行版須符合上列版本。
- `runtime/` 已含 Caffe shared libraries、Python bindings 與其 Python dependencies。Notebook 的 pip 環境讀表和畫圖，Caffe subprocess 使用隨附環境。
- Caffe 來源為 2015-12-14 的原碼版本；CPU build、Python 3.10／Boost 連接與 Python 語法相容調整記在 `runtime/environment.json`。數值 Layer／Solver 沿此版本。

在 Windows PowerShell，先從專案或解壓根目錄執行：

~~~powershell
wsl -d Ubuntu -- /usr/bin/python3.10 --version
py -m venv .caffe-notebook-env
.\.caffe-notebook-env\Scripts\python.exe -m pip install -r assets\labs\caffe_fall_2015\requirements.txt
.\.caffe-notebook-env\Scripts\python.exe -m jupyterlab notebooks
~~~

在 Ubuntu 22.04 直接執行時：

~~~bash
python3 -m venv .caffe-notebook-env
.caffe-notebook-env/bin/python -m pip install -r assets/labs/caffe_fall_2015/requirements.txt
.caffe-notebook-env/bin/python -m jupyterlab notebooks
~~~

打開一本 Notebook，改第一個設定格，接著 Run All。程式由 Notebook 所在目錄向上尋找 `assets/labs/caffe_fall_2015`，所以可以把完整解壓目錄搬到另一個位置。Windows 絕對路徑會經 `wslpath` 轉成 WSL 路徑。

若另有同版本 runtime，可設定 `CAFFE_2015_RUNTIME` 指向它；預設就讀本資料夾的 `runtime/`。

## 改固定算例

第一個設定格有 `RUN_NAME` 與 `INPUT_CHANGES`。`INPUT_CHANGES` 的第一層對應 `data.json` 的群名，再覆寫要改的欄位。例如：

~~~python
RUN_NAME = "my-graphs-experiment"
INPUT_CHANGES = {
    "linear": {
        "x": [[0.4, -0.8], [1.2, 0.3]],
        "labels": [1, 0],
    },
    "multihead": {"weights": [0.6, 1.1]},
    "batchnorm": {"rho": 0.7, "eps": 0.025},
}
~~~

本次的輸入、`results.json`、prototxt、caffemodel、CSV 與 PNG 都會寫在 `runs/my-graphs-experiment/`。原課範例的基準輸入是 `data.json`，其完整結果在 `results.json` 與 `fixed/results.json`。

可以直接由命令列執行。以下先切到本 lab 目錄：

~~~powershell
cd assets\labs\caffe_fall_2015
python caffe_runtime.py caffe_examples.py --data data.json --out runs/my-fixed
~~~

在 Python 中呼叫同一個入口：

~~~python
from pathlib import Path
import sys
LAB = Path("assets/labs/caffe_fall_2015").resolve()
sys.path.insert(0, str(LAB))
import caffe_runtime

caffe_runtime.run(
    LAB / "caffe_examples.py",
    ["--data", LAB / "data.json", "--out", LAB / "runs" / "my-fixed"],
)
~~~

## 讀取原五模型的全部訓練

`training/` 保存這次完整實驗：

| 模型 | 任務 | 更新數 | validation CE 選中的 step |
|---|---|---:|---:|
| `original` | 原 LeNet，十類數字 | 10,000 | 8,500 |
| `compact` | 小模型，十類數字 | 1,000 | 900 |
| `transfer_head` | 複製 compact trunk，只訓奇偶 head | 500 | 300 |
| `transfer_all` | 複製 compact trunk，全網路微調奇偶 | 500 | 250 |
| `target_scratch` | 相同小架構，從頭訓練奇偶 | 500 | 400 |

奇偶任務先將影像向右 3 pixel、向下 2 pixel 平移，移出部分裁掉，空缺補 0。奇偶標籤為數字 `% 2`。每像素以 `float32 / 256` 輸入。

總設定在 `training/config.json`，資料分割與原 ID 在 `training/data-description.json`、`data.npz`。每個模型資料夾都有：

- `batches.npy`：每次更新使用的 split 索引。
- `updates.npz`：`theta_before`、`raw_gradient`、`actual_update`、`theta_after`。原 LeNet 保存前 20 步完整梯度，其餘四模型保存全部更新。同檔的 `all_step_loss`、`probe_coordinates`、`all_probe_theta`、`all_probe_update` 保存全程 loss 與 24 個座標的軌跡。
- `checkpoint-00000.npz` 等參數快照、`curve.json` 與 `results.json`：每次評估的參數、訓練監看與 validation。
- `initial.npz`、`best.npz`、`last.npz`：三個模型狀態。
- 各狀態／split 的 `*-predictions.npz`：每筆機率、分類、標籤與 CE。
- `probes.npz`：同八張影像的逐層輸出。
- `network.prototxt`、`evaluation.prototxt`、`solver.prototxt` 與 `snapshots/`：實際設定、caffemodel 及 solverstate。

`training/results.json` 彙整全部模型及成果。

## 改參數，實際訓練新一輪

兩本 training Notebook 先讀 `LAB / "training"` 的完整結果，再使用設定格的 `SHORT_TRAINING` 真正訓練五個短模型。預設短跑各為 12／12／8／8／8 次更新；custom 為 20／24／12／12／12 次。

可修改 `seed`、`split_seed`、`source_train`、`source_valid`、`target_train`、`target_valid`、`test_count`、`batch_size`、`source_lr`、`target_lr`、`momentum`、`weight_decay`、`shift_xy`，以及三種 `*_steps`、`*_eval_every`。將 `RUN_NAME` 換成新名稱後 Run All，新訓練會保存在該 run 的 `training/`。

- `TRACE_LOCAL_INDEX` 選保存更新表要追的局部參數索引。
- `FEATURE_SAMPLE` 選 0–7 中的 probe。
- `ERROR_MODEL` 選要展開錯例的模型。

也可以從已保存的完整設定另寫 JSON，走同一個訓練入口：

~~~python
from pathlib import Path
import json, sys
LAB = Path("assets/labs/caffe_fall_2015").resolve()
sys.path.insert(0, str(LAB))
import caffe_runtime

config = json.loads((LAB / "training/config.json").read_text(encoding="utf-8"))
config.update({
    "seed": 1213, "source_train": 256, "source_valid": 96,
    "target_train": 128, "target_valid": 64, "test_count": 192,
    "batch_size": 16, "original_steps": 20, "compact_steps": 24,
    "target_steps": 12, "original_eval_every": 4,
    "compact_eval_every": 4, "target_eval_every": 4,
    "full_trace_original_steps": 20, "shift_xy": [-2, 3],
})
config_path = LAB / "my-training-config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
caffe_runtime.run(
    LAB / "caffe_training.py",
    ["--config", config_path, "--out", LAB / "runs/my-training"],
)
~~~

讀取另一份已完成的 run 時，把 training Notebook 的 `show_training`、`dataset_pictures`、`confusion_pictures`、`feature_pictures`、`error_pictures` 所用資料夾一起換成該 run。新結果的 `results.json` 保留相同五模型 schema。

原 MNIST gzip 檔在專案／解壓根目錄的 `sources/data/mnist/`；trainer 也接受本 lab 的 `data/mnist/`。四個原檔與資料切分都一起交付。

## 對照原稿與實際版本

原課 PDF 在 `sources/pdf/mlds2015-caffe.pdf`，PPTX 在 `sources/pptx/mlds2015-fall/Caffe.pptx`，原 2015 程式在 `sources/code/caffe2015-source-2015-12-18/`。本單元的 40 組是為講義加入的可重算例子；五模型 MNIST／平移奇偶則是本次實際執行的訓練。原課的 prototxt、當時 API 與這些實驗在兩篇講義逐段對照。
