# 第 131 批獨立審閱

狀態：passed。沒有待修項目。

## 範圍

已全文閱讀 45 頁 PDF、45 張 PPT、16 份 notes、兩片 199 段主 ASR，另讀 6 段內嵌英文 Q&A。45 張教材原頁與四張採用原幀均已逐張原尺寸閱讀；每張實際 job 記在 peer-source-reading.json。

兩章原有 83 節、88 題已讀完，PageRank 原 Notebook 的 47 格、23 個程式格、內嵌核心與繪圖程式及文字輸出也已完整閱讀。作者的 34 張接觸表／993 張候選幀選片紀錄另見 author source-reading；本 peer 的原生閱讀數為 49。

## 數學與可改值執行

以 Fraction 自寫列消去、矩陣乘法、排列展開行列式與符號恆等式重算 37 項，124 個數值及 11 個符號結果全部吻合。涵蓋重根分解、兩個三階算子、Markov 冪次、穩定比例、鏡射，以及 PageRank 四頁與五頁例子。

原 Notebook cell 3 的 CORE_SOURCE/google_matrix 已實際呼叫。預設第 3 欄為 (0.03,0.03,0.03,0.88,0.03)。改為 m=0.4、v=(0.1,0.2,0.3,0.15,0.25) 後，第 3 欄為 (0.04,0.08,0.12,0.66,0.1)，整張 25 個值與分數 oracle 最大差 1.11e-16。本批執行範圍為該 Notebook 核心函式，原 47 格整本未重跑，也未修改。

數值 actual 713ee2008c614601975190e865ab732b；最後觀察 8838181844a04cedbbb5f93fe35f0223，exit 0。

## 最終候選

196 項保留與 HTML／來源檢查全部通過；actual eadf0e08b5c9431ca601ec6c2b91424a，exit 0。

| 章節 | 節數 | 圖數 | 題數 | 來源卡 |
|---|---:|---:|---:|---:|
| diagonalization | 23 | 25 | 28 | 12 |
| pagerank-2016 | 60 | 51 | 60 | 12 |

六項 append、四張原幀、八筆章內來源卡及唯一一項年份限定 replacement 均已全文審讀。原 83 節、72 張圖、88 題與舊來源卡保留；兩列官方課表的六個原連結完整。

獨立性段落已清楚分出原片補上的前 k−1 向量獨立條件，以及正文用第一個相依前綴安排條件的說明。三階反例的多重度、Markov 圖中的 A/M 與 FB/IG 名稱對照、PageRank 自迴圈皆與原畫面一致。教材 21–26 頁已標為對角化錄影之外的教材延伸。

完整機讀報告：20261118-hundredthirtyfirst-la-diagonal-pagerank2019-peer-review.json；數值、候選與原生閱讀分別保存在同 BASE 的 peer-numeric、peer-candidate-review、peer-source-reading。
