# 2016 Fall HW1 來源與閱讀路線

## 原作業與 FAQ

原頁：[ML2016 Fall](https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML16.html)。保存 HTML 的第 57 行位於歷史註解，明列 HW1、原 PDF 與 **2016/09/30**。

[28 頁官方 PDF](../pdf/ml2016-fall-hw1-original.pdf) 與 [原 PowerPoint](../pptx/ml2016-fall-hw1-original.pptx) 全部正文、原頁圖、外部連結均已讀；28 份附註全空。

| 原頁 | 本篇接法 |
|---|---|
| 1–3 | 題目背景；地圖使用古亭範例，實際 CSV 測站是豐原 |
| 4–7 | 18 種測項、24 小時資料、月內九小時視窗、240 題 CSV |
| 8–11 | 個人參賽、兩個零參數 shell、手寫 GD、五題 Report 與原配分 |
| 12–18 | 兩個入口、重新填表、函式庫、兩種截止時間、指定 HW0 影片 |
| 19–28 | 原 GitHub 學生申請、ML2016 private、ML2016TA、Quick setup 與 Git 指令 |

第 27 頁延用 HW0 教學畫面，出現 mkdir hw0；本題的實際交件路徑依第 10 頁為 ML2016/hw1。

## 原數據

主要保存本為 [topjohnwu/ML2016](https://github.com/topjohnwu/ML2016/tree/master/hw1)，另一份為 [silverneko/ML2016](https://github.com/silverneko/ML2016/tree/master/hw1/data)。完整 CSV 在 sources/data/ml2016-hw1/，可直接執行的同份輸入在 assets/labs/hw1-2016fall/data/。

兩份 train.csv 與 test_X.csv 的全部 164,187 個欄位內容相同。原稿第 4 頁的 PM2.5 起始列、第 6 頁 id_0 的九值與第 7 頁 CSV header，也逐項對回保存本。12 個月各自保留 480 小時，得到 5,652 個視窗；官方測試是 240 組 18×9 觀測。

環境部的 [測站資料註記](https://airtw.moenv.gov.tw/cht/Query/InsValue.aspx) 說明 NR 為無降雨。本篇保存目前的完整註記段，用來解釋 RAINFALL 的 NR；2016 原 CSV 仍完整保留。資料中的其他負值則原樣進入本次實驗與診斷。

## 表單與指定影片

- 原登記短鏈 https://goo.gl/EZGBf8 現在導到已結束頁；原稿第 14 頁保留重填取最後一筆、每人填寫的要求。
- 原遲交短鏈 https://goo.gl/DTH8Kp 的完整說明與欄位已讀。其例子是準時 8 分、遲交原分 10 分乘 0.7 得 7 分，最後採 7 分；填表時間為 TA 取件時間。
- 第 18 頁指定 [HW0 原影片的 9:32](https://www.youtube.com/watch?v=9QCg5T6iIpM&t=572)。完整 958.380408 秒、三段 OpenAI Audio API gpt-transcribe 與原幀閱讀已在 HW0 完成；本篇沿用該來源並接上 28 頁原作業的 GitHub FAQ。

表單快取、導向與閱讀記錄在同前綴 form-reading.json；原片與三段字幕一併收入可攜包。

## 程式與重算

GNU Bash 5.3 官方 release 的四段原文（Double Quotes、Positional Parameters、Word Splitting、Shell Scripts）沿用 HW0 的完整閱讀。兩個 shell 已從含空白的程式路徑、另一個工作目錄實際執行，輸出 240 列；Python CLI 另以反轉的 240 題驗證 ID 與預測的對應。

數值新增部分包括 16 組逐步手算、16 個主要模型、四個額外學習率實驗、兩次全資料 refit。所有訓練採本篇手寫 full-batch GD，保存各步歷程、首步、中間權重及完整推論。Notebook 從原 CSV 與保存權重重新計算。

獨立計算記錄：

- independent-numerics.json：728 組比較、16 組算例與九個導數差分。
- independent-training.json：22 次 fit、2,488 個首步參數、65,589 個狀態的閉式驗算，以及選模、全部預測和 CSV。
- independent-cli.json：四種真實命令執行、960 個輸出值與 ID。
- independent-content-peer.json：58 節、40 題、16 詳解、27 圖說、28 張原頁及一頁 Report。

這些檔名均以 20261121-ml2016fall-hw1- 開頭，位於本目錄。
