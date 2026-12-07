# 反向傳播：把每一條權重的梯度算清楚

先開 **lesson.html**，即可離線閱讀37節講義、33張原片分解圖、4張算例圖、30題測驗與6題詳解。目錄、題目回跳、原圖與原片時間連結都在同一頁。

## 執行 Notebook

在這個資料夾執行：

    python -m pip install -r requirements.txt
    python run_notebook.py

執行結果會寫到 notebooks/20261121-backprop2015.executed.ipynb；本次計算與四張圖在 notebook-output。也可以用慣用的 Jupyter 開啟 notebooks/20261121-backprop2015.ipynb，依序執行全部儲存格。

Notebook共44格、21格程式，預設已執行完成並嵌入4張圖。只需NumPy、Matplotlib與Notebook執行套件。

## 先改哪裡

第一個設定格可改 x、答案、學習率、獨立殘差、逐項相乘例子的上游δ與局部斜率、圖1橫軸範圍。Batch小節另有X_BATCH與TARGETS_BATCH，資料以欄排列。改完從頭執行，表格與圖會跟著新數值產生。

可以先把 x 的第二個分量由−2改成+2，追同一條輸入線的梯度；接著把學習率改小，比較三種loss各自的一次更新。

## 本篇的計算起點

2015官稿第6頁使用未平方的L2距離，整份資料取各筆距離的平均。因此單筆loss種子是 e/||e||₂。平方誤差與半平方誤差分別使用2e與e，三者在本篇並排重算。

17參數的2→3→2網路沿用已核對的2017秋配套例。固定結果在 assets/labs/backprop2015/results.json；原先平方誤差例的保存值放在 retained-fall2017-results.json。所有新loss、中間值、梯度、中央差分與一步更新都有存下。

## 原始來源

2015/03/20，李宏毅老師，Backpropagation，全長37:08。包內保留完整MP4、7段OpenAI Audio API gpt-transcribe、29頁PDF、PPTX與備註文字。Flash與MP4播放器的同場錄影對照，列出24個章節、錄製日期、長度與尺寸。

原片中的層號誤植和最後「逐項相乘」問答，已在相關圖旁對照正確公式。33張採用圖保留投影片裁切與完整螢幕原幀。

## 檔案入口

- lesson.html：離線講義
- lesson.json：完整段落與題目
- notebooks/20261121-backprop2015.ipynb：可修改參數的Notebook
- assets/labs/backprop2015/backprop2015_examples.py：五組算例程式
- sources/pdf/backprop2015.pdf：原課PDF
- sources/pptx/backprop2015.pptx：PowerPoint原稿
- sources/video/legacy-mlds2015-spring-original-l006-2.mp4：完整原片
- reports：來源、內容、數值與Notebook閱讀紀錄

每次封包都直接讀取目前的draft與檔案；後續段落修訂會出現在重新產生的lesson.html與lesson.json。
