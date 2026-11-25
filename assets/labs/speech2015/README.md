# 語音辨識與說話者調適：可執行講義

兩本 Notebook 把原課的運算接成可以逐步查看的實驗：

- [語音辨識、HMM 與 CTC](../../../notebooks/20261122-speech2015-acoustic.ipynb)：從聲學特徵、狀態路徑與完整候選搜尋，走到 CTC 對齊與實際訓練。
- [說話者調適與聲學特徵](../../../notebooks/20261122-speech2015-adaptation.ipynb)：從 KLD、共享轉換與 speaker 向量，走到濾波器、語音增強、DTW 與軌跡生成。

課程來源為李宏毅 2015 年 MLDS「Deep Learning for Speech」。圖文講義保留原課畫面、逐段時間點與原論文出處；這個實驗資料夾提供新增算例的全部輸入、中間值、梯度和訓練結果。

## 先看哪裡

想理解一個公式，先在 Notebook 找對應主題：正文列出主要矩陣，展開表格可以看全部座標，圖則直接使用同一份結果。想研究模型行為，往後看實際訓練：同一筆 BBAC 在正常、加噪與慢速條件下都有逐幀輸出；第二本則比較同一個新說話者在三種調適前後的變化。

四本已執行的 Notebook 都保留輸出。兩本主版本使用正式設定，另有兩本改動狀態數、字元數、hidden size、context、訊號頻率與資料量的版本：

| Notebook | 實驗資料夾 |
|---|---|
| `20261122-speech2015-acoustic.ipynb` | `runs/speech2015-acoustic-default/` |
| `20261122-speech2015-adaptation.ipynb` | `runs/speech2015-adaptation-default/` |
| `20261122-speech2015-acoustic-custom.ipynb` | `runs/speech2015-acoustic-custom/` |
| `20261122-speech2015-adaptation-custom.ipynb` | `runs/speech2015-adaptation-custom/` |

## 在 Windows 開啟

在專案根目錄或解壓後的資料夾開啟 PowerShell，建立環境並安裝依賴：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assets\labs\speech2015\requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab notebooks\20261122-speech2015-acoustic.ipynb
```

要一次執行兩本主 Notebook：

```powershell
.\.venv\Scripts\python.exe assets\labs\speech2015\run_notebooks.py
```

每本開頭有四項設定：

| 設定 | 用法 |
|---|---|
| `RUN_DIR` | 這次實驗的外層資料夾；固定算例、自訂算例、模型和圖表都放在裡面。 |
| `CUSTOM_CONFIG` | HMM／CTC 或 KLD／訊號／DTW 的自訂輸入。 |
| `TRAIN_CONFIG` | 六個模型的資料生成、網路大小、訓練與選模設定。 |
| `RUN_TRAINING` | `True` 執行訓練；`False` 讀取 `RUN_DIR / "training"` 的既有結果與實際 config。 |

每次想比較新設定，替 `RUN_DIR` 取一個新名稱，執行全部儲存格。所有圖表都讀取當次結果；資料量或 hidden size 改變後，矩陣尺寸也會跟著改變。

## 自己改一個問題

### HMM 或 CTC

第一本的 `CUSTOM_CONFIG` 可以改：

- HMM 的初始分布、轉移矩陣、emission 矩陣與觀測序列。
- CTC 的 logits、目標字串索引、更新步長與 prefix beam 寬度。

HMM 會重算全部狀態路徑、forward/backward、後驗與一次 EM；CTC 會重算全部 raw paths、合法字串機率、動態規劃、對齊軟目標與 logit 梯度。小例採完整枚舉，因此觀測幀數與類別數適合保持在能逐項查看的大小。

### 說話者或聲學特徵

第二本可以改 teacher logits、adapted logits、標籤與 rho，也能改取樣率、FFT 視窗、步長、訊號成分、Mel 濾波器數、保留的 MFCC 係數、SNR 與 DTW 的兩組座標。

例如保留全部 DCT 係數時，log-Mel 可以反轉回來；把部分係數設零後，重建誤差會直接畫在圖上。相位診斷則使用已知 clean magnitude 配上 noisy phase，方便單獨看相位對重建的影響。

### 六模型實際訓練

可以在 Notebook 修改 `TRAIN_CONFIG`，也可以從專案根目錄執行：

```python
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "assets/labs/speech2015"))
from speech_train import run_training

RUN_DIR = ROOT / "runs/speech2015-my-experiment"
result = run_training(RUN_DIR / "training", {
    "seed": 731,
    "hidden": 8,
    "context": 2,
    "source_steps": 100,
    "adapt_steps": 80,
})
```

之後在兩本 Notebook 都設定同一個 `RUN_DIR`，並設 `RUN_TRAINING = False`，就能替這次保存的模型重建表格與圖。固定算例和 `CUSTOM_CONFIG` 的局部實驗仍會各自重算。

## 實際訓練回答什麼

資料由三種符號 A/B/C、blank、六維聲學特徵、說話者位移、增益與雜訊生成。每句的符號、時間長度、說話者與隨機 seed 全部保存；一般、加噪與慢速版本可以依樣本編號對照。這組資料用來觀察模型如何學、在哪些條件下改變答案。原課和原論文的真實語音評估另列於圖文講義。

正式設定比較六個模型：

| 模型 | 學習內容 | 正式設定可更新參數 |
|---|---|---:|
| `frame_si` | 18 維 splice → 12 sigmoid units → 4 類 | 280 |
| `frame_speaker` | 加入兩維 speaker 摘要，來源訓練時一起學 | 304 |
| `ctc_birnn` | 聲學輸入 → 雙向 ReLU recurrence → 字元與 blank | 736 |
| `adapt_full` | 以 SI 最佳模型為起點，更新全部參數 | 280 |
| `adapt_kld` | 逐幀 CE 與固定 SI teacher 的 KL 各占一半 | 280 |
| `adapt_transform` | 固定 SI，只學每幀共用的 6×6 矩陣與 6 維 bias | 42 |

來源模型使用 speaker 0–5；speaker 6 提供 8 句調適資料，speaker 7 是另一位未見說話者。Speaker summary 由另外的均衡校準錄音估計。三種調適從同一個 SI checkpoint 出發，使用相同的抽樣索引。

選模先比較 validation 的詞表句錯率，再比較 validation loss，仍同分時保留較早 checkpoint。六個正式模型分別選到第 50、50、475、200、80、40 步。每次評估的曲線與 checkpoint 都留著，可以查看最後一步與最佳版本為什麼不同。

## 讀結果時用哪個分母

| 欄位 | 計算方式 |
|---|---|
| Frame CE | 所有有效幀的標籤 cross-entropy 平均。 |
| CTC NLL | 每句負 log likelihood，再對句子平均。 |
| Greedy symbol error rate | 替換＋刪除＋插入，除以參考符號總數。 |
| Greedy sequence error | Greedy 輸出整串有錯的句數，除以句數。 |
| Lexical sequence error | 搜尋 16 個候選詞後，整串有錯的句數，除以句數。 |
| Probe input gradient | 指定一句的 loss 對六維聲學輸入微分。CTC 用該句 CTC NLL；逐幀與調適模型用該句平均 frame CE。 |

HMM 解碼把逐幀 posterior 除以訓練資料的 state prior，再乘轉移與詞項 prior；CTC 對可以折疊成候選詞的路徑加總。Greedy 直接逐幀取最大類別、合併相鄰重複，再刪 blank。

同一模型可能在兩種解碼下有不同排名。例如正式慢速測試中，CTC greedy 有 127 個編輯／274 個參考符號，而詞表解碼錯 7／96 句。Notebook 保存每個候選的分數與逐幀機率，可以沿著同一筆語音追到差異發生的位置。

## 四十組固定算例

| 主題 | 結果中的 group |
|---|---|
| Bayes、取幀、詞典、狀態共享 | `bayes_words`、`framing_splicing`、`lexicon_triphone`、`tied_emission_gradient` |
| HMM 路徑、學習、長序列與 GMM | `hmm_paths`、`hmm_learning`、`hmm_long_scaling`、`gaussian_mixture` |
| DNN、SVD、Tandem、Hybrid、序列目標 | `frame_dnn`、`low_rank`、`tandem_features`、`hybrid_prior`、`sequence_mmi` |
| CTC、prefix search、錯誤率、整詞與候選圖 | `ctc_collapse`、`ctc_enumeration`、`ctc_dynamic_program`、`ctc_gradient`、`ctc_prefix`、`edit_distance`、`whole_word`、`word_lattice` |
| 深度、因素共享與說話者調適 | `historical_depth`、`representation_factors`、`kld_adaptation`、`shared_input_transform`、`svd_adaptation`、`speaker_concat` |
| 多任務、多語言與群聚 | `multitask`、`multilingual_transfer`、`davies_bouldin` |
| 頻譜與學習特徵 | `stft_mfcc`、`learned_filterbanks`、`raw_filters`、`cnn_pool_maxout`、`hierarchical_network` |
| 增強、變聲、未來音訊與原文表格 | `enhancement_phase`、`voice_dtw`、`voice_trajectory`、`context_latency`、`historical_feature_tables` |

固定算例中的時間與類別索引從 0 開始；blank 索引為 0。HMM 與 CTC 的 backward 值都排除當前幀 emission，因此可直接用 forward×backward 計算當前狀態後驗。原始 CTC 論文採另一種 beta 記法，講義在公式旁保留兩種定義的換算關係。

## 檔案怎麼找

| 路徑 | 內容 |
|---|---|
| `speech_core.py` | HMM、CTC、prefix beam、edit distance、STFT、Mel、DCT、DTW 等小型實作。 |
| `speech_examples.py`、`results.json` | 四十組固定輸入、完整中間值與梯度。 |
| `speech_train.py` | 資料生成、六模型訓練、選模、解碼與 probe。 |
| `speech_notebook.py` | 自訂算例、完整 CSV 匯出與 Notebook 顯示。 |
| `make_figures.py`、`figures/` | 四十張固定算例圖。 |
| `make_training_figures.py`、`training-figures/` | 十四張正式實訓圖。 |
| `training/` | 正式實訓的原始保存結果。 |
| `runs/speech2015-…/fixed/` | 當次固定算例 JSON、各 group CSV 與圖。 |
| `runs/speech2015-…/custom/` | 自訂 config、完整結果、CSV 與圖。 |
| `runs/speech2015-…/training/` | 該輪 config、資料、batch 索引、teacher、模型與全部評估。 |
| `runs/speech2015-…/training-tables/` | 指標、曲線、第一步全部參數、前二十步摘要與解碼 CSV。 |
| `runs/speech2015-…/notebook-results.json` | 當次 config、選定步數、表格與圖的目錄。 |

上表的 `runs/` 與 `notebooks/` 都從專案根目錄起算。每個模型的 `first_update.npz` 保存梯度裁切前後、Adam 動量與更新前後參數；`first_twenty_updates.npz` 保存前期更新的完整座標。每次 checkpoint 的評估、initial／best／last 解碼，以及指定句子的 hidden maps、對齊與輸入梯度，也都在模型資料夾內。

## 計算核對

[固定算例獨立重算](../../../sources/notes/20261122-speech2015-independent-numerics.json)逐項對照 HMM、CTC、頻譜、轉換與梯度；[實訓獨立重算](../../../sources/notes/20261122-speech2015-independent-training.json)從保存參數重新前向、解碼並核對更新。大矩陣表另有[正文數值表對照](../../../sources/notes/20261122-speech2015-independent-training-content-tables.json)，直接比對頁面列值與保存的 NPZ／JSON。Notebook 的執行紀錄在 [notebook-execution.json](notebook-execution.json)；自訂版本另有[執行紀錄](../../../sources/notes/20261122-speech2015-root-custom-notebook-execution.json)。
