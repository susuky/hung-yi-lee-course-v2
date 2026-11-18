# 持續學習講義：來源與實作閱讀紀錄

日期：2026-11-11

## 完成範圍

隔離稿 .qa/morning-continual2021-draft-20261111.json，共29節、30題、9項來源。舊講義11個section ID全部保留。正文有17張原片幀、3張官方投影片與6張真實實驗圖。

## 原課程

Y9Jay_vxOsM 的作者繁中字幕987段已全文讀完（00:03.81–36:38.24）；依1–250、251–500、501–750、751–987分批閱讀。原片37張候選幀逐張實看：既有14張與新增23張；正文選用17張。沒有將字幕閱讀寫成親耳完整聽過。

Life Long Learning投影片34頁全文讀完，34頁圖像經六張接觸表逐頁查看；第15、16、21、28頁另看完整圖。官方2021課程頁、目錄和課表對應已核對；這支影片在2022、2023、2025秋重用，本次擴寫原主題，不新增影片計數。

## 補充論文

- EWC：PDF第1–3、8–10頁，二次保護、Fisher與序列任務。
- SI：PDF第1–5、10頁，路徑貢獻、任務邊界更新、model與empirical Fisher。
- Three scenarios：PDF第1–3頁，Task／Domain／Class-IL的輸入與作答條件。
- GEM：PDF第1–5頁，矩陣指標、保存舊資料、內積條件、投影與演算法。
- PackNet：PDF第1–4頁，25位置示意、剪枝／重訓／凍結時序、mask及其他模型狀態。
- Progressive Networks v3：PDF第1–4頁，舊欄位固定、新欄位讀取舊特徵、容量與任務資訊。

## 與既有講義分工

原continual-learning-mechanisms全文11節／6題保留並擴寫。continual-learning-workshop與finetuning-forgetting各32節全文已讀。本篇用二維資料把完整矩陣、FWT實測起點、model Fisher、SI路徑、replay與測試條件串起來；Permuted MNIST程式細節與LLM／LoRA例子留在對應講義。

## 真實執行

experiments/morning-continual2021-examples.py 在Windows CPU環境執行完成，exit 0，程式計時約8.11秒。五組共用初始化與新資料亂數流，各450更新；額外保存joint、隔離模型、六類共同作答／配對測試，以及全部六種任務順序。結果、資料與模型參數均已落盤。

Domain-IL最後平均：naive65.83%、L2 66.58%、EWC66.42%、SI66.17%、60筆replay83.75%。joint同450次更新且從開始能看到全部資料，99.25%。A在B後5.5%、C後97.75%；B最後0%。初始化A50%、B98.25%、C1.25%照實進FWT。

圖例移位只重繪已保存的class_study結果，沒有重跑訓練。root已讀完整程式、算式、矩陣、29節與30題。PackNet重訓時序與SI題目措辭已按複核修正。

## 交接

source-review JSON列出精確閱讀頁碼與來源；visual-review列出逐張原幀及所有實驗圖；integration JSON列出正式目標、必需檔案、原section ID與影片更新資料。正式頁、全域目錄與production由root整合。
