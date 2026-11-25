# 把語音基石模型的小例子跑一遍

這組實作把 26 個例子拆成三本，每本各有預設版與改參數版。打開 Notebook 就能看到已執行的完整表格；改參數後選 **Run All**，會重新計算每一步並更新圖。

| 想追的問題 | 預設版 | 改參數版 |
|---|---|---|
| 卷積、對比學習、HuBERT、WavLM、BEST-RQ、層加權、CTC | [語音表示](../../../notebooks/speech-foundation-2023-representations.ipynb) | [語音表示：改參數](../../../notebooks/speech-foundation-2023-representations-custom.ipynb) |
| 單元去重、溫度、三串流、UnitY、RVQ、AudioLM、VALL-E | [聲音生成](../../../notebooks/speech-foundation-2023-generation.ipynb) | [聲音生成：改參數](../../../notebooks/speech-foundation-2023-generation-custom.ipynb) |
| WER、任務 token、長片視窗、MOST、局部與分塊 attention | [Whisper／USM](../../../notebooks/speech-foundation-2023-multitask.ipynb) | [Whisper／USM：改參數](../../../notebooks/speech-foundation-2023-multitask-custom.ipynb) |

原課與原論文放在[來源頁](../../readers/20261123-speech-foundation-2023-full-sources.html)。每題也直接連到採用的原課頁碼。

## 怎麼執行

在專案根目錄或 notebooks 目錄開啟 Notebook，選擇裝有 NumPy、Matplotlib、IPython 的 Python kernel，再執行全部儲存格。

參數格會讀取 inputs-類別-default.json 或 inputs-類別-custom.json。在讀檔那行下面改 CONFIG，例如：

~~~python
CONFIG["R05"]["requested_db"] = 3
CONFIG["R10"]["alpha"] = 0.8
~~~

每本的 CONFIG 只包含自己的題組。聲音生成版可以改：

~~~python
CONFIG["G02"]["temperatures"] = [0.3, 0.7, 1.0, 1.5]
CONFIG["G06"]["text_weight"] = 0.0
~~~

Whisper／USM 版可以改：

~~~python
CONFIG["U05"]["text_weight"] = 0.0
CONFIG["U06"]["chunk_frames"] = 2
~~~

輸入矩陣、target、mask 與維度對照都列在各題的「完整輸入」。若改矩陣形狀，沿題目接線一併調整對應的 head、target 和 mask。

## 每題保留哪些步驟

| 題組 | 可直接讀到的中間值 |
|---|---|
| R01–R03 | 每層卷積長度與感受野、正負候選分數、softmax、cosine、碼本平均使用率、各項 loss、全部梯度與更新 |
| R04–R06 | 每次分群的完整距離與新中心、遮罩學生機率、完整訊號與局部混音能量、固定投影與碼本、分類頭更新 |
| R07–R10 | 每層權重及反傳、全部講者驗證門檻、全部 CTC alignment、forward 與 posterior、各語言抽樣倍率 |
| G01–G04 | 全部 run 與持續格數、每一步 CDF 抽樣、三種波形的全部 samples、內容與 pitch 碼率、speaker 攤提開銷 |
| G05–G06 | 完整 teacher-forcing 輸入、文字與單元 softmax、兩路 loss、共享參數各路梯度與更新 |
| G07–G10 | 每層 RVQ 全距離與殘差、逐碼本索引順序、AR 各時間步與 NAR 各輪、梯度平衡前後的每個座標 |
| U01–U04 | 編輯距離全表與對齊、每個 token 的 loss mask、每個窗口的 sample 與時間座標、資料時數與改善率 |
| U05–U06 | duration 展開、三路前向與 loss、matching、全部共享梯度、每層 attention／卷積可達矩陣 |

表格顯示 10 位有效數字。完整精度結果會寫到 runs/default 或 runs/custom；圖會寫到 figures/default 或 figures/custom。原始參數與對應結果保存在本目錄的 inputs-*.json、results-*.json。

calculations.py 定義數學計算，worked_specs.py 放題目與推導，notebook_display.py 把全部中間值排成表，plots.py 從同一次結果畫圖。三份 *-equations.md 列出每個例子的公式、索引與微分約定。

## 三張圖怎麼讀

語音表示版先看卷積的格數與感受野，再看層權重，最後把 CTC 的逐格機率、forward 與梯度放在一起。CTC 右圖以零為色階中心：負梯度表示普通梯度下降會提高該 logit，正梯度表示會降低它。

聲音生成版先比較溫度造成的機率分布，再固定內容改 pitch 或諧波，最後看 RVQ 一層一層修正殘差。G03 使用題內定義的正弦波小模型，每個 sample 都能由公式重算。

Whisper／USM 版先對照長片窗口的重疊，再看 MOST 各路梯度怎麼加到同一個參數，最後追每層可接觸哪些原始位置。可達矩陣的深色格為 1、淺色格為 0，表示有無資訊路徑。

## 想從程式直接算

在這個 lab 目錄執行：

~~~python
import json
from pathlib import Path
from calculations import calculate

config = json.loads(Path("inputs-generation-default.json").read_text(encoding="utf-8"))
config["G02"]["temperatures"] = [0.5, 1.0, 1.5]
results = calculate(config)
print(results["G02"]["result"])
~~~

calculate 回傳每題的標題、完整輸入與完整結果。保存自己的 config 與結果，就能把觀察整理成可以重做的實驗。
