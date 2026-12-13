# 2017 秋季 Introduction：可重算練習
陳縕儂（Yun-Nung / Vivian Chen）主講；李宏毅老師頻道收錄兩班錄影：
- 2017-09-18：https://www.youtube.com/watch?v=hwUca8gsXdM
- 2017-09-21：https://www.youtube.com/watch?v=EmGyu7lDx9c
- 43 頁官方投影片：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/170918+170921_Introduction.pdf

## 在 Windows 執行
使用 Python 3.12，在此資料夾開啟終端機：

~~~powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_notebook.py
~~~

follow-along.ipynb 會從頭執行並保存輸出，執行摘要寫在 outputs/notebook-execution.json。
只重算數值與圖片可用：

~~~powershell
.venv\Scripts\python.exe examples.py
~~~

## 內容
- 三個候選函數、同樣貼合訓練點的兩個函數，以及保留資料的作用。
- 神經元逐項乘法、sigmoid 曲線、2→3→1 矩陣形狀。
- 三個權重的端到端同步更新，手寫梯度與數值微分，以及 60 步擬合曲線。
- 仿射層合併、兩顆 ReLU 實作 XOR。
- 兩種 86 參數架構；40 個 hidden units 的兩種安排為何各有 282、562 個參數。
- 三角形函數重複組合後的 2、4、8 段直線。
- 原投影片第 22 頁 WER 表重算；插入／刪除／替換的自編對齊例子。
- 兩班不同的語序例子與詞袋資訊遺失。

這些小例子由講義作者編寫；圖與結果都由 examples.py 產生。原片與投影片的歷史實驗數字在 WER 節標明。三權重例子只訓練一個指定點，XOR 與三角形函數則直接指定權重。

## 檔案
examples.py 完整計算／繪圖；follow-along.ipynb 逐段說明；run_notebook.py 使用執行它的 Python 重跑整本；outputs/ 保留數字與 5 張圖；sources/introduction.pdf 是官方 43 頁投影片。
