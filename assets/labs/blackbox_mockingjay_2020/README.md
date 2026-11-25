# 黑箱攻擊與 Mockingjay 防禦

開啟 index.html 閱讀講義。圖、公式、練習回饋、原片與來源頁都在同一包中。

## 跟著算

在 notebooks/ 開啟 blackbox-mockingjay-defense-2020.ipynb，依順序執行。自訂參數版帶 -custom。兩本都已保留完整輸出，也能改 CONFIG 後重新執行。

需要 Python、NumPy、Matplotlib、Jupyter、nbformat、nbclient、ipykernel。環境準備好後，在解壓目錄執行 `jupyter notebook`，再開啟 Notebook。

輸入與完整結果放在 assets/labs/blackbox_mockingjay_2020/data/。equations.md 列全部方程；blackbox_mockingjay.py 實作所有前向、梯度與更新；blackbox_plots.py 畫四張圖。

## 六組內容

| 題組 | 計算 |
|---|---|
| B01 | BCE、輸入梯度、FGSM與指定目標更新 |
| B02 | 每步PGD候選值、投影與跨模型分數 |
| B03 | 三種遮罩、L1完整反向、固定前端分類訓練 |
| B04 | 九個視窗、三種濾波、9×9線性矩陣 |
| B05 | 平坦化L2、spectral、作者函式與三種彙整 |
| B06 | 每筆預測、四格計數、accuracy與兩類recall |

B03的E／D是小型線性教學模型，讓每個梯度可列出。原論文前端是12層Mockingjay LARGE，原始實驗圖在講義與來源頁保留。B05直接擷取作者公開檔案的compute_lnsr函式執行，兩種norm的數字並列。

所有實作都能在CPU執行；重算六組小例題不需要語音轉錄API。

## 原始資料

sources/video/ 保存完整原片；來源頁保存47張影片畫面、五頁正式論文與六張原圖裁切。sources/transcripts/ 是既有三段轉錄。sources/code/blackbox-mockingjay-original/observe_lnsr.py 是完整作者原檔。

Haibin Wu、Andy T. Liu、Hung-yi Lee，Defense for Black-box Attacks on Anti-spoofing Models by Self-Supervised Learning，INTERSPEECH 2020，3780–3784，DOI 10.21437/Interspeech.2020-2026。
