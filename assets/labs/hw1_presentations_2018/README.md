# HW1 三份報告的可重跑實驗

三本 Notebook 分別接上劉俊緯／吳宗翰、毛弘仁／王克安／林哲賢、黃文璁／蔡昕宇／許傑盛的圖解講義。先 Run All，會重算固定例、顯示完整矩陣與梯度，再讀取已完成的訓練日記。

## 開啟哪一本

| Notebook | 對應內容 |
|---|---|
| `notebooks/20261123-hw1-presentations-2018-full-a.ipynb` | 31 個參數交換、參數插值、PCA、ReLU rescaling、四城市 Barker 接受決策、梯度／輸入噪音、八次實際訓練 |
| `notebooks/20261123-hw1-presentations-2018-full-b.ipynb` | 九參數 teacher–student、bottleneck、三步 TD、batch 排程、梯度範數與第二次 autograd、accuracy／CE |
| `notebooks/20261123-hw1-presentations-2018-full-c.ipynb` | logits 與機率介面、十二方向 sharpness、三種架構、完整 9×9 Hessian、零曲率方向、平方 loss 的兩項 Hessian、十二次函數擬合 |

三本已執行的自訂版在 `notebooks/executed/`，檔名末尾為 `-custom.ipynb`。它們使用 `config-custom.json`；預設版使用 `config-default.json`。

## Run All 與改參數

在 Notebook 的參數格中：

```python
SETTING = "default"   # 或 "custom"
CONFIG = copy.deepcopy(json.loads(
    (LAB / f"config-{SETTING}.json").read_text(encoding="utf-8")
))
RERUN_TRAINING = False
```

固定例每次都由 `CONFIG` 重新計算。例如把 `CONFIG["rescaling"]["scale"]` 改成 `2`，或改 `CONFIG["matrix_hessian"]["X"]` 中的一格，再 Run All，就會得到新表格。A 的排列必須同時作用在輸入權重、bias 與輸出權重；原始十個 hidden units 和矩陣座標順序都列在設定與輸出中。

訓練段預設讀取完整日記。要試新的訓練設定，在呼叫 `lab.fixed_examples(CONFIG)` 前加入設定，例如：

```python
CONFIG["training"]["permutation_pca"]["steps"] = 180
CONFIG["training"]["permutation_pca"]["learning_rate"] = 0.03
CONFIG["training"]["function_architectures"]["steps"] = 200
RERUN_TRAINING = True
```

接著 Run All。新增結果、NPZ、CSV 與圖會寫到教材根目錄下的 `hw1-runs/default/` 或 `hw1-runs/custom/`。這個開關會執行 `CONFIG["training"]` 內的三組訓練；固定例仍按同一份 `CONFIG` 計算。

## 實際訓練設定

| 訓練組 | 預設 | 自訂 |
|---|---|---|
| 八次 tanh 訓練與 PCA | seeds 10–17；100 次 SGD；步長 0.05 | seeds 30–37；120 次 SGD；步長 0.03 |
| 三種 batch 排程 | seed 25；初始 batch 4；步長 0.1；初始參數 `[0,0,0]` | seed 35；初始 batch 8；步長 0.05；初始參數 `[0.2,-0.1,0.1]` |
| 四函數 × 三架構 | 基礎 seed 44；120 次 Adam；步長 0.01 | 基礎 seed 54；160 次 Adam；步長 0.005 |

PCA 組使用 `[-1,1]` 上 41 個等距點、目標 `x²`、`1→10→1` tanh 網路，共 31 個參數。每五步存 checkpoint；八次訓練的所有 checkpoint 一起中心化、一起 fit PCA。圖中各條路徑共用同一組平均與主方向。

Batch 組使用 64 筆資料，每筆特徵為 `[x, cos(πx), 1]`，target 為 `0.7x−0.4cos(πx)+0.2+0.05sin(7x)`。三條排程跑六個 epochs，使用相同的每輪隨機排列；在從零起算的 epochs 2、4，分別選擇維持原設定、learning rate 除以 2、或 batch 乘以 2。這組用 mean half-squared error。

函數擬合組在 `[-1,1]` 上使用 64 個訓練點、257 個評估點。三架構依序為 `1→120→1`、`1→17→17→1`、`1→10→10→10→10→1`；含 bias 的參數量為 361、358、361。Hidden 層用 ReLU，輸出層線性。第 `fi` 個函數、第 `ai` 個架構的 seed 是 `base_seed + 10*fi + ai`，兩個索引均從 0 起算。

四個 target 的定義完整固定：

| 名稱 | 公式 |
|---|---|
| sinc | `np.sinc(5*x)`，即 `sin(5πx)/(5πx)`，原點取 1 |
| step | `1` 若 `x>=0`，其餘為 `0` |
| sum_sines | `sin(2πx) + 0.5*sin(6πx)` |
| fourier_square | `(4/π) * sum(sin(kπx)/k for k in [1,3,5,7,9])` |

兩組神經網路使用 mean squared error。Adam 的 `β₁=0.9`、`β₂=0.999`，bias correction 後在 `sqrt(v_hat)` 外加 `1e-8`。原片的參數與曲線在講義中分開保留；這些新訓練的資料、seed、每次更新與評估點均在檔案中。

## 每個日記欄位

`training-results-{setting}.json` 保存輸入、設定、所有 scalar history、初始／最終參數、checkpoint、訓練及評估預測。神經網路的完整逐步參數與梯度另在 `diaries/*.npz`；對應 `*.csv` 列出 step、MSE 與 gradient norm，與同名 NPZ 使用相同的步數索引。

NPZ 的 `parameters[t]` 與 `gradients[t]` 是第 `t` 次更新前的參數與原 MSE 梯度。訓練 `T` 次會保存 `T+1` 列，最後一列為更新完成後的評估。Notebook 的 `RUN_INDEX` 與 `STEP` 可以選擇任一筆，將全部 31／358／361 個座標列出。

Batch history 每列對應一次實際更新：`parameters`、`gradient`、`batch_half_mse`、`full_half_mse` 都在更新前；`updated_parameters` 在更新後。`indices` 是該次取到的資料列，`epoch` 從 0 起算。最後全資料 loss 另存 `final_half_mse`。

## 固定例的 18 組輸入

| 群組 | `CONFIG` 欄位 | 核心計算 |
|---|---|---|
| A1 | `permutation` | 全 31 個座標、十個 hidden values、相同輸出 |
| A2 | `relu_interpolation` | 七參數兩端點與七個 α 的重新 forward |
| A3 | `projection` | 五點 covariance／PCA、同投影不同 loss |
| A4 | `rescaling` | 四參數 ReLU 的預測、Jacobian、完整 Hessian |
| A5 | `barker` | 十個接受率、四次完整路線提案與抽樣 |
| A6 | `gradient_noise` | variance 排程、平方根、clipping 順序、參數 variance |
| A7 | `activation_noise` | 輸入／梯度 noise 與解析期望 |
| B1 | `distillation` | 九參數 student、全部梯度、更新與 teacher offset |
| B2 | `bottleneck` | 原矩陣與低秩分解的權重數 |
| B3 | `bootstrap` | 三步完整回報、TD targets 與值更新 |
| B4 | `batch_scale` | 完整／近似 noise scale、精確匹配 batch、momentum 累積 |
| B5 | `stationary` | `G=‖∇L‖²/2`、`∇G=H∇L` 與兩條完整軌跡 |
| C1 | `classification` | logits→softmax→CE、直接 NLL、四筆 accuracy 與平均 loss |
| C2 | `sharpness` | 十二個方向、二次型真正最大值、一階項 |
| C3 | `parameter_counts` | 三架構每層 weights／bias 與原標籤對照 |
| C4 | `matrix_hessian` | 兩次微分、完整 9×9 Hessian 與全部 eigenvalues |
| C5 | `minimum_ratio` | 正／負／零 eigenvalue 比例、八方向 probe 比例 |
| C6 | `hessian_decomposition` | `JJᵀ` 與 residual curvature 的兩項分解 |

## 從命令列執行

在教材根目錄安裝依賴後，執行其中一本：

```sh
python -m pip install -r assets/labs/hw1_presentations_2018/requirements.txt
python assets/labs/hw1_presentations_2018/run_notebook.py --input notebooks/20261123-hw1-presentations-2018-full-a.ipynb --output notebooks/my-a.ipynb
```

將 `--input` 改成 B 或 C，或加 `--setting custom`。執行器使用啟動它的 Python 環境，因此 PyTorch 和 Notebook 套件會在同一環境內。資料均在教材內，Run All 不需要下載資料集或呼叫 API。

固定例與完整訓練都另有獨立計算報告，放在 `sources/notes/20261123-homework1-presentations-full-independent-*.json`。訓練報告逐步覆核 5,492 次更新；題組、公式與來源校讀則列在同目錄的 HW1 prefix 報告。
