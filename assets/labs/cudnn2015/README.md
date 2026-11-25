# cuDNN 2015：卷積、workspace 與完整反傳

先開啟同層的 **index.html**。講義包含 71 節、38 張原圖與數值圖、12 題完整計算、40 題選擇題；圖片可放大，原稿頁碼可以直接開到 PDF 相應頁。

原課是 MLDS2015 的 2015/05/15「Introduction of cuDNN」。官方列提供 29 頁 PDF；本包另收 Chetlur 等人的 2014 年 cuDNN 原論文 9 頁、實際讀取的官方 API 文件、全部原圖、17 組算例與 CPU 實測。

## 先看哪裡

- 想看卷積怎麼變成矩陣乘法：從「先算出左上角那一格」一路看到 RGB、batch 和 implicit GEMM。
- 想知道記憶體花在哪裡：看「workspace」與「tile」幾節。32 張、64 通道、56×56 的例子，完整 patch 矩陣是 220.5 MiB。
- 想親手算反傳：先做 36 個輸入／參數的卷積例子，再走完整小型 CNN 的 28 個參數更新。
- 想比較實作：看六種 shape、五種 forward 的 CPU 實測，再於 Notebook 改自己的輸入。

原課／原典的效能表保留當年 GPU、框架與測量條件。新增實測是在 2026/11/22 的 Windows、Intel Core i9-13900KF、PyTorch 2.15.0+cpu，float32、單執行緒環境完成。

## 執行 Notebook

Notebook 位於：

**assets/labs/cudnn2015/cudnn-2015.ipynb**

主檔已保存全部輸出。用 VS Code 或 Jupyter 開啟後，依序執行即可。每個大表都放在可展開、可橫向捲動的區塊；向量、矩陣與逐項梯度會完整顯示。

保存輸出的環境使用 Python 3.12.14。若要建立同版本的 CPU 環境，可在解壓後的根目錄執行：

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_notebooks.py
~~~

這個 runner 會執行全部 22 個 code cells，把新 Notebook 與 execution.json 寫進：

**assets/labs/cudnn2015/executed/**

也可以指定 Notebook 或輸出資料夾：

~~~powershell
.\.venv\Scripts\python.exe run_notebooks.py --notebook path\to\custom.ipynb --output-dir my-execution
~~~

## 修改實驗

Notebook 開頭的設定格統一控制量測資料的位置。預設讀取隨包保存的 benchmark；要重新量測，可改：

~~~python
BENCHMARK_DIR = LAB / "my-benchmark"
RUN_BENCHMARK = True
CUSTOM_CASES = [
    dict(name="custom_non_square",
         N=2, C=5, H=11, W=13, K=3,
         R=2, S=3, pad=1, stride=2)
]
BENCHMARK_SEED = 20261123
BENCHMARK_THREADS = 1
MIN_TIME = 0.2
DEVICE = "cpu"
~~~

接著從該格開始重新執行。量測表、raw blocks、patch memory 圖與 CSV 匯出都讀取 BENCHMARK_DIR。DETAIL_CASE 預設為 None，會選這次結果的第一種 shape；也能改為該 case 的 name。結果會保存在新資料夾，原始六種 shape 的量測仍在 benchmark/。

Notebook 最後另有可修改的卷積，會把逐項運算、im2col 矩陣乘法和 PyTorch 結果放在一起：

~~~python
TOY_SEED = 20261123
TOY_X_SHAPE = (1, 3, 5, 7)
TOY_OUT_CHANNELS = 2
TOY_KERNEL = (2, 3)
TOY_PADDING = (1, 0)
TOY_STRIDE = (2, 1)
TOY_DILATION = (1, 2)
~~~

這組設定使用非正方形輸入、非正方形 kernel 與水平方向 dilation。輸出的完整座標、三種實作數值及差異會列成表。

## 只跑 Python

重算 17 組教學數值，寫到另一個檔案：

~~~powershell
.\.venv\Scripts\python.exe assets/labs/cudnn2015/cudnn_examples.py --out results-recomputed.json
~~~

重新量測六種內建卷積形狀：

~~~powershell
.\.venv\Scripts\python.exe assets/labs/cudnn2015/benchmark.py --output my-benchmark --threads 1 --min-time 0.3 --device cpu
~~~

benchmark.py 會保存每次 Timer block、每個 block 執行次數、median、IQR、output strides 與 patch bytes。Notebook 也會匯出以下完整 CSV，放在選定的 BENCHMARK_DIR/notebook-exports/：

- timing-summary.csv：這次選定結果的所有量測。
- conv-36-gradients.csv：卷積例子的全部 36 個輸入／參數梯度。
- cnn-44-gradients.csv：小型 CNN 的 16 個輸入與 28 個參數梯度。
- cnn-28-updates.csv：小型 CNN 每個可學參數的更新前值、梯度與更新後值。
- custom-convolution.csv：可調卷積的所有輸出座標與三種實作。
- notebook-settings.json：本次讀取路徑與實驗設定。

## 數據與圖怎麼對照

**cudnn_examples.py / results.json** 包含 17 組固定 float64 算例。記憶體大小例子會另寫明使用 float32 的 4 bytes；CPU benchmark 使用 float32。

**benchmark/benchmark.json** 保存 6 種 shape × 8 種量測，共 48 筆。五種 forward 為 PyTorch NCHW、PyTorch channels_last、完整 unfold+GEMM、tile 64、tile 512；另外三種量測分別是 unfold、對既有 patch 做 GEMM、輸入 layout 轉換。

**benchmark/initial-benchmark.json** 保留首次量測。small_rgb 的 tile_64 首次出現兩群時間，已以相同輸入延長量測；講義採用重測的 2.02173 ms，並保留原始與重測 blocks。

**figures/** 包含 13 張新增數值圖。講義中的其餘圖片來自原稿與原典；完整 29 頁原稿及 9 頁原典圖也全部放進離線包。

## 原稿中需要逐格看的地方

第 16 頁的每個 RGB 展開區塊有三個 D 編號誤植。正確的四個 patch 是 [0,1,3,4]、[1,2,4,5]、[3,4,6,7]、[4,5,7,8]，分別放在展開矩陣的四個 column。講義保留原圖並給出完整正確矩陣。

原論文 Table 3 保留原表利用率；同頁以 GTX980 峰值 4.95 TFLOPS 重算，第 2、4 層得到約 50.303%、44.242%，原表寫 51%、45%。Table 4 四階段新時間合計 213430，Overall 寫 213431；全程倍率沿原 Overall 計算為約 1.35925，時間減少約 26.43%。

## 本包的內容

| 路徑 | 內容 |
| --- | --- |
| index.html | 可離線閱讀、放大圖片、展開答案的完整講義 |
| cudnn-2015.json | 講義、來源與 40 題選擇題的結構化資料 |
| assets/labs/cudnn2015/ | Notebook、算例、benchmark、CSV、數值圖與執行程式 |
| notebooks/20261122-cudnn-2015.ipynb | 已執行 Notebook 的另一個入口 |
| sources/pdf/ | 2015 原稿 PDF |
| sources/papers/ | 2014 原典 PDF |
| assets/slides/、assets/papers/ | 全部原尺寸頁面圖 |
| sources/text/、sources/html/ | 已讀來源的文字與保存網頁 |
| sources/notes/ | 來源閱讀、逐頁對照、數值驗算與 Notebook 執行記錄 |
| reports/ | 主要閱讀與驗算報告的集中副本 |
| authoring/ | 講義、圖表與包裝的生成程式及獨立數值檢查程式 |
| assets/vendor/katex/ | 離線公式顯示資源 |

獨立數值審核完成 6,941 項比較，其中 80 個變數使用五點有限差分；其餘比較涵蓋每格 patch／implicit 索引、col2im、所有 CNN 更新，以及保存的 benchmark 輸出與統計公式。完整記錄見 reports/20261122-cudnn2015-independent-numerics.json。

原始課表：https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLSD15.html
