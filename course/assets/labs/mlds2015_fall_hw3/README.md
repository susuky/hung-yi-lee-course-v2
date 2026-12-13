# 2015 秋 HW3：HMM、Structured SVM 與 CRF

這份實驗從原作業的天氣 HMM、48→39 音素後處理與編輯距離，接到完整 Structured SVM／CRF 小例子，以及逐列公開的十二句、三音素訓練資料。

## 開始執行

在解壓根目錄開啟終端機：

~~~powershell
python -m pip install -r assets/labs/mlds2015_fall_hw3/requirements.txt
python assets/labs/mlds2015_fall_hw3/run_notebook.py
python assets/labs/mlds2015_fall_hw3/run_notebook.py --input notebooks/20261122-mlds2015-fall-hw3-custom.ipynb
~~~

也可以在 Jupyter 開啟 notebooks/20261122-mlds2015-fall-hw3.ipynb，執行 Run All。若使用另一個工作目錄，直接呼叫解壓包內 run_notebook.py 的完整路徑；runner 會以自己的解壓根目錄執行。--output 可另存已執行 Notebook，--workdir 可指定 kernel 工作位置。

兩版都是 64 格、32 個程式格與 20 張圖。預設版重算 24 群例子與七模型；自訂版使用不同 prior、duration、SVM／CRF 參數再計算。兩次結果分別位於：

- runs/mlds2015-fall-hw3/default/
- runs/mlds2015-fall-hw3/custom/

## 修改參數

Notebook 的設定格分成兩組：

| 設定 | 可調內容 |
|---|---|
| CONFIG | 天氣初始機率、轉移與 emission；HMM 平滑；posterior prior；最短音素長度；線性權重倍數；η、λ、loss scale；slack 例權重倍數；QP c；編輯距離字串；half-life 示例原分數 |
| TRAIN_CONFIG | HMM 平滑、三個 SVM c、三個 CRF λ、更新步數、學習率、checkpoint 間隔、posterior temperature、loss scale |
| RUN_NAME | 當次輸出資料夾名稱 |
| RUN_TRAINING | True 重建當次七模型；False 讀取同一 RUN_NAME 已保存的實驗 |
| PROBE_UTTERANCE | 展開 test 中哪一句的完整推論，索引從 0 起算 |

機率列應非負且加總為 1，prior 每格大於 0，temperature 大於 0；最短音素長度使用至少 2 個 phase。保留原三類、特徵維度與表格結構時，可在 DATA／TRAIN_DATA 建立後修改逐句數值與標籤。使用新的 RUN_NAME 可保留前一組結果。

RUN_TRAINING=False 會載入該次 training/config.json 與 data.json；展示的設定以保存實驗為準。首次使用新的 RUN_NAME，先以 True 執行一次。

## 每次執行會保存什麼

| 路徑 | 內容 |
|---|---|
| fixed/data.json | 當次可重算的完整輸入 |
| fixed/results.json | 24 群全部輸入、中間值與輸出 |
| csv/ | 全部固定例、更新、checkpoint、候選路徑與逐句結果 |
| csv/manifest.json | 每份 CSV 的欄名、列數與下載位置 |
| figures/manifest.json | 20 圖的標題、圖說與實際尺寸 |
| training/data.json | 原始十二句訓練／validation／test 資料 |
| training/effective-data.json | 當次 temperature 轉換後實際輸入 |
| training/hmm/ | 計數、平滑參數、完整推論與提交 CSV |
| training/ssvm-*/ | 全部 480 條限制、QP primal／dual、乘數、模型與各 split 推論 |
| training/crf-*/trace.npz | 每一步權重、梯度、NLL、log Z、期望特徵與完整路徑機率 |
| training/crf-*/checkpoints.npz | 每個保存步數的全部參數 |
| training/*/evaluations/ | 各 stage／split 的完整候選、DP、後處理、編輯距離與提交 CSV |
| training/results.json | 七模型比較與 validation 選模結果 |

預設版目前輸出 7,404 個 CSV，自訂版 7,332 個；差異來自更新步數與 checkpoint 數。每個 CSV 保留 17 位有效數字，Notebook 表格以 10 位顯示。長表的「展開全部」包含所有列，最後一格提供每份 CSV 的連結。

## 實驗與原作業的對照

原作業資料是逐 frame 的聲學特徵與音素標籤，另外提供 TA posteriorgram。這份七模型實驗使用明列的十二句新資料：6 句 train、3 句 validation、3 句 test，共 50 個 frame，類別為 aa、b、sil；每筆三維輸入視為 posterior。

HMM 以計數估計起點、轉移與 prior，解碼使用 q/prior。Structured SVM 對六句各 80 條錯誤路徑建立全部 480 條限制。CRF 以每句 NLL 的平均加 λ‖w‖²/2 訓練。參數順序為 K×D unary，再接 K×K previous/current 轉移。

選模依未四捨五入的 validation 平均 edit distance、mean sequence NLL、step 排序；同值保留設定列表較前者。SVM 的 NLL 是將其路徑分數正規化後的比較指標，QP 訓練目標是 ‖w‖²/2+cΣξ。test 成績在選定設定後報告。

## 音素與評分規則

提交流程依序是：

1. 依 utterance 分組，以 frame 索引的整數值排序。
2. 將 48 音素映射到 39 音素。
3. 合併連續相同音素。
4. 移除首尾 sil，保留句中 sil。
5. 依原 map 編成字元，輸出 id,phone_sequence。

原 map 的 sil 字元是 L，大小寫有意義。官方 Levenshtein Mean 是每句編輯距離的平均；Notebook 同時展示 corpus PER 與逐句平均 PER 的分母與排序。

## 原件與程式入口

- sources/pdf/mlds2015-fall-hw3-original.pdf：完整 42 頁原題。
- sources/pptx/mlds2015-fall-hw3-original.pptx：原投影片。
- maps/：原 48→39 與字元對照。
- hw3_core.py：HMM／Viterbi／forward-backward／duration／編輯距離／QP／CRF。
- hw3_examples.py：24 群輸入與結果建立。
- hw3_training.py：十二句資料、七模型訓練與評估。
- notebook_tools.py、notebook_figures.py：當次完整表格、CSV 與圖。
- lab 根目錄 data.json、results.json、training/：講義預設保存結果；Notebook 的新輸出寫到各自 runs 目錄。

單獨重算固定例與訓練可在 Python 中使用：

~~~python
from pathlib import Path
import sys
lab = Path("assets/labs/mlds2015_fall_hw3").resolve()
sys.path.insert(0, str(lab))
import hw3_examples, hw3_training
hw3_examples.build(Path("runs/my-hw3/fixed"))
hw3_training.run_training(
    Path("runs/my-hw3/training"),
    config={"crf_steps": 100, "crf_learning_rate": 0.1}
)
~~~

原稿與 Kaggle 的截止時間各自保留在講義來源表；half-life 圖的起始分數是可改的教學輸入。
