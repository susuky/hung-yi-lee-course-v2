# 2015 神經網路導論：動手算一次

開啟 `notebooks/20261121-dnnintro2015.ipynb`，從第一格依序執行。前段的參數格集中放 INPUT、TARGET、權重尺度、步長與其他設定；改完後執行 Run All，後面的表與圖會跟著重算。

## 執行

在專案根目錄執行：

```bash
python -m pip install -r assets/labs/dnnintro2015/requirements.txt
python assets/labs/dnnintro2015/run_notebook.py
```

程式會執行全部儲存格，再把輸出存回 Notebook。若要另外保留執行後的檔案，可加上 `--output notebooks/dnnintro2015-my-run.ipynb`。使用 Jupyter 或 VS Code 時，也可以直接開啟 Notebook 執行。

圖表與數值寫入 `assets/labs/dnnintro2015/runs/notebook/`：9 張 PNG 加上 `results.json`。同一個目錄會保留最近一次執行的結果。

## 這份練習怎麼讀

1. **先算前向傳遞。** 2 個輸入、3 個隱藏單元、2 個輸出，共 17 個參數。表格保留每層的加權和與 sigmoid 輸出，對照矩陣大小就能找到每個數字的位置。
2. **辨認損失函數。** 用殘差 `[3, 4]` 比較 L2、SSE 與 half-SSE，再看分類例子的機率、損失與梯度。課堂前段與反向傳播段使用的定義都在這裡對照。
3. **看 Taylor 近似如何決定方向。** 改展開中心、距離與階數，再看曲線和表格。浮點計算差值與理論截斷誤差界分開列出。
4. **把圓上的搜尋算出來。** 同一張圖比較真正的圓上最低點、一次近似選出的方向與固定步長更新。中心、曲率與半徑都能調整。
5. **試不同步長與起點。** 二次式例子展示收斂、震盪與發散；帶傾斜的四次式則展示不同起點如何走到不同低點。
6. **沿著所有路徑反向走。** 先算簡短的鏈式法則例子，再看小網路中每個隱藏單元收到的兩條輸出路徑。最後算一筆與三筆資料的梯度，完成一次參數更新。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `dnnintro2015_examples.py` | Taylor、圓上搜尋、二次式、初始值、鏈式法則與分類損失的計算 |
| `backprop2015_examples.py` | 已使用於 Backpropagation 2015 的 17 參數網路、前向與反向傳遞 |
| `results.json` | 六組課堂補充算例的既有數值 |
| `retained-backprop2015-results.json` | 沿用的小網路數值 |
| `retained-sources.json` | 小網路與既有 Miku 實驗的來源對照 |
| `run_notebook.py` | 從命令列執行 Notebook |
| `runs/notebook/` | 本次執行產生的表格資料與九張圖 |

## 對照原課

原課是李宏毅 MLDS 2015 的 2015/03/13 神經網路導論：[課程頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLSD15.html)。主要講義為 `sources/pdf/dnnintro2015-v4.pdf`，完整 64 頁。

Notebook 各段附上相關頁碼與閱讀來源。分類損失另對照 McCaffrey 的三筆分類例子與 Golik 等人的 2013 論文；學習率的二次式分析對照 LeCun 等人的 *Efficient BackProp*。完整講義保留原片時間點、原圖與推導過程，方便從數值回到老師當時的說明。
