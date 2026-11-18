# 第122批獨立審閱

狀態：**passed**。兩章候選與 Notebook 可交根代理整合，沒有待修項目。

## 審閱內容

| 範圍 | 完成數量 |
|---|---:|
| 官方 PDF 原頁與全文 | 45 頁 |
| PPT 全文與講者備註 | 45 張、24 份 |
| 兩片 ASR | 81＋130＝211 段 |
| 原尺寸影像 | 45 原頁＋4 採用幀＝49 張 |
| 原有正文與題目 | 127 節、72 詳解、48 互動題 |
| 新增內容 | 5 處 append、4 圖說、8 張章內來源卡 |
| 原 Notebook source／文字輸出 | 82 格、40 程式格 |
| 獨立精算 | 22 組、73 個精確值 |
| 第三組 Notebook | 4 格、3 程式格、27 個輸出數字 |

## 內容判讀

2019 的錄影把三支向量改為 (0,−1)、(1,10)、(10,7)，配上係數 −3、4、1 得到 (14,50)。公開 PDF 第7頁保留 (2,8) 的舊例，兩版的向量、逐項計算與來源標示都清楚。

1362 秒的三支箭頭共面，口述指定 xy 平面，正文以第三分量保持0說明。1524 秒把線上與線外目標放在同圖，圖說沒有替未標示的線外箭頭添加座標。PDF 第14／16頁的紅斜線表示反方向命題不成立。

How many solutions 的兩向證明、七組 rank/nullity 與五個教材判斷題，全部已有完整推導。新增來源段正確標出 PDF 第20頁是錄影之外的教材練習。uFu 的 ASR 第128段將 independent 且有解辨成無窮多；第127段和 PDF 第19頁原圖均為唯一解，正文採正確分支。相關觀察已記在來源審閱檔。

## Notebook 實跑

原41格的 source、metadata、outputs 及其他欄位逐格相同；候選新增1格說明與2格程式，合計44格、22個程式格，下載仍指向 notebooks/20261115-span2016.ipynb。

作者預設例算出 (14,50)，第二個係數從4改成5後算出 (15,60)，差值是第二支向量 (1,10)。

獨立改值使用三支三維向量 (2,−3,1)、(−1,4,2)、(5,0,−2)，係數為 1、−2、3。程式實際得到 (19,−11,−9)；第二係數增加1後得到 (18,−7,−7)，增量正好是 (−1,4,2)。獨立 Fraction 計算與27個輸出數字完全吻合。

執行程序：8316effe4c6d45f0899378762040f96f，最終讀取 9a9d76350fd840cc9dd41ddd2b0ad922，exit 0。

## 候選保留與入口

兩章原127節、120題、153張原圖及全部來源卡保留。span 成為62節、72圖、60題、22來源卡；independent 為65節、85圖、60題、25來源卡。

兩列2019官方 HTML 的6個連結已逐一核對，原 PDF 網址沒有頁碼 anchor。新增本地連結與6個 SPA 段落連結均指到現存目標。

候選檢查程序：91c9a8e069be495cbb4346057e71e74d，exit 0。

## 檔案

- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-review.json
- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-source-reading.json
- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-numeric.json
- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-notebook-review.json
- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-notebook-third.ipynb
- 20261118-hundredtwentysecond-la-solution-conditions2019-peer-candidate-review.json

正式整合、下載實點與頁面檢查由根代理接續。


## uFu 3930 秒原幀補記

已原尺寸讀原幀 c042cff199f04ab8819b96e05444eada。YES 的紅圈及兩分支完整：獨立→秩為欄數→零度 0→唯一解；相依→秩小於欄數→零度正值→無限多解。圖說先判斷 b 是否在欄空間，符合原圖。整批已讀原幀增為 5 張，連同 45 張 PDF 原頁共 50 張。數值與 Notebook 結果不變，無待修項。
