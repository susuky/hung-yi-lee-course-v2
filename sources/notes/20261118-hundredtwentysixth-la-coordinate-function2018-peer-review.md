# 第 126 批獨立審閱

結果：**passed**。沒有待修項目。

## 閱讀與比對

- 全文：76 頁 PDF、76 張 PPT、31 份備註、兩片全部 170 段 ASR。
- 原尺寸圖片：76 張官方原頁、2 張採用原幀，共 78 張；逐張 job 記在 peer-source-reading.json。
- 既有內容：兩章 136 節、72 題完整詳解、48 題選擇題，兩本 Notebook 共 86 格的全部 source 與既有文字輸出。
- 新稿：4 處 append、1 段精確 replacement、14 張來源卡、4 個官方課表列的 12 個原始連結。

## 獨立計算

以 Fraction 矩陣乘法、獨立 Gauss–Jordan 消去與符號展開核算 29 項、133 個數值，全部通過。計算未匯入作者函式。

包含固定向量的座標、相依 C 的核與係數族、兩條曲線的代換、鏡射三階段、負尺度、斜交基底表示、三維矩陣換基底，以及由三組輸入輸出恢復標準矩陣。

實跑：4afd54229ae54ec49a9063446ba26aca，exit 0。

## 內容判斷

「可能改變」的修正符合換基底條件；零向量與既有非零向量 (8,4) 在 S、H 兩組基底下同為 (4,4) 的例子均成立。

2190 秒原圖補出完整四格反矩陣，符號和橢圓推導一致。1842 秒的紅筆是斜交 D，中央對角矩陣屬於 C；圖說與既有 D 的非對角表示清楚銜接。

14 個來源卡 read 已採根端修後版本，描述教材內容、頁碼與年度差異。兩年課表的影片、PDF、PPT 連結與存下的官方 HTML 逐項一致。

## 保留結果

| 章節 | 原節數 | 原圖 → 候選圖 | 題數 | 來源卡 |
|---|---:|---:|---:|---:|
| coordinate-system-2016 | 68 | 101 → 102 | 60 | 19 → 26 |
| linear-function-coordinate-2016 | 68 | 80 → 81 | 60 | 15 → 22 |

原有 181 張圖、120 題、34 張來源卡與全部節次資料均保留。正文只套用宣告的 4 處 append 與 1 段 replacement。兩本 Notebook 的 source 和文字輸出已讀；本次沒有新增或修改 Notebook 的儲存格。

候選比對實跑：01e96ce0547746538951c430339d13d6，exit 0。

## 報告

- 20261118-hundredtwentysixth-la-coordinate-function2018-peer-source-reading.json
- 20261118-hundredtwentysixth-la-coordinate-function2018-peer-numeric.json
- 20261118-hundredtwentysixth-la-coordinate-function2018-peer-candidate-review.json
- 20261118-hundredtwentysixth-la-coordinate-function2018-peer-review.json

正式整合、瀏覽器實際操作與課表完成狀態由根代理接續。
