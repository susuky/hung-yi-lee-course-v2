# Listen and Translate：完整實作包

先開 lesson.html 閱讀完整圖文講義，公式、圖片和練習解析都可離線使用。

要動手計算，開 notebooks/20261121-ml2017fall-listentranslate.ipynb，按 Run All。

Notebook 會從聲波、MFCC、mask、EOS 走到 seq2seq 與雙編碼器，重新計算 16 組小算例，再載入包內固定權重，重做驗證／測試、換聲音、零特徵、自由生成和 2,000 列官方 CSV。

## 執行環境

Python 3.12 的 CPU 環境已實際執行。依賴套件：

    python -m pip install numpy torch matplotlib nbformat nbclient ipykernel jupyterlab

從解壓後的根目錄啟動：

    python -m jupyterlab notebooks/20261121-ml2017fall-listentranslate.ipynb

Notebook 使用相對目錄定位資料。請保留 assets/、notebooks/、sources/ 的目錄關係。

## 可以直接修改的地方

Notebook 參數格包含：

- MEL_POWER：五格 power；後面的頻帶、log、DCT 數值與圖同步更新。
- HINGE_ETA、TINY_ETA：小算例的一次更新步幅。
- TEST_ROW：512 題自建測試集中的一題，零起算。
- MODEL_MODE：dual 或 seq2seq。
- CHECKPOINT：best 或 last。
- MAX_GENERATION_STEPS：自由生成的最大步數。

其他小算例的固定輸入位於 listentranslate_examples.py 的同名函式。改完後從「重新產生這次的算例」往下執行，會 reload 程式。當次數字、重畫圖片、逐題分數與 CSV 寫到 assets/labs/listentranslate2017/notebook-run/。

## 包內主要檔案

| 路徑 | 內容 |
|---|---|
| notebooks/20261121-ml2017fall-listentranslate.ipynb | 已執行 Notebook，62 格／30 code |
| assets/labs/listentranslate2017/listentranslate_examples.py | 16 組可手算例子 |
| assets/labs/listentranslate2017/prepare_data.py | 整句分割、pooling、train-only normalization、同字數負例 |
| assets/labs/listentranslate2017/train_models.py | 兩個 GRU 模型與完整訓練／推論 |
| assets/labs/listentranslate2017/diagnose_models.py | 保存權重的輪替／零特徵與生成診斷 |
| assets/labs/listentranslate2017/plot_examples.py | 圖表程式，算例圖依傳入數字更新 |
| assets/labs/listentranslate2017/training-seq2seq/ | initial／step1／best／last、首步導數、全部 history、逐題結果 |
| assets/labs/listentranslate2017/training-dual/ | 同上，另含 cosine／hinge 與三負例 |
| lesson.html | 可離線閱讀的 77 節、20 詳解、40 選擇題與圖說 |
| lesson.json | 完整講義的結構化內容 |
| sources/notes/20261121-fall2017-listen-translate-full-reading.md | 正式來源與實讀頁碼 |
| sources/pdf/、sources/papers/、sources/pptx/ | 原課、指定參考與具名論文 |
| assets/slides/ | 正式原頁與入文圖 |

data.npz 保存這次固定 5,120 筆 pooling 後的聲學特徵；official-test-data.npz 保存全部 2,000 筆官方 test 的 pooled 特徵。examples.json 保留原始訓練列號與完整文字，batch_orders.npz 保存共用的 1,200 批。raw_examples.npz 保留 12 筆原特徵；source-example-1.wav 是官方波形示例。

## 再跑一次訓練

預設 Notebook 重新推論保存權重，並重做各模型第一批更新。要重新訓練全部 1,200 步，在根目錄執行：

    python assets/labs/listentranslate2017/train_models.py --mode seq2seq --output assets/labs/listentranslate2017/my-seq2seq
    python assets/labs/listentranslate2017/train_models.py --mode dual --output assets/labs/listentranslate2017/my-dual

這兩行直接使用包內資料、詞表與 batch 順序。原保存版本的 selected 分別是 seq2seq step 0、dual step 600；完整選模規則是 validation accuracy 優先，平手才比較 validation loss。

若要重新選資料或改 pooling，先從原課取得完整 data.zip：
https://drive.google.com/open?id=1rqz_-uIrPyVee96H83hGo6KNy9UJt1uB

prepare_data.py 的來源資料位置列在程式開頭；本包提供這次實際使用的特徵子集與官方測試特徵。

## 怎麼讀這次結果

seq2seq 最後權重的自建 test 為 142/512，輪替聲音或把標準化特徵設成零時，512 題全維持原選項；展示的 16 段聲音都生成「我們不是我的」再 EOS。

dual selected 的同一批 test，原聲音 140/512，輪替後 150/512，零特徵 142/512。輪替後有 371 題改選。這些逐題分數、錯誤案例與曲線均保留，適合拿來比較 attention、資料量或訓練目標改動的效果。

數值與實訓已由另一位代理以獨立公式重算。詳細方法與結果位於 sources/notes/20261121-listentranslate2017-independent-*.json。
