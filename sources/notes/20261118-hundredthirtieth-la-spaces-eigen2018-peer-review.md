# 第 130 批獨立審閱

狀態：**passed**。沒有待修項目，可交根代理做正式整合與瀏覽器檢查。

## 完整閱讀

- 官方 PDF 41 頁、PPT 41 張及 20 份 notes。
- 兩片完整 ASR：aW0JVmpIxas 46 段、1RyHRIP8QGg 152 段，共 198 段。
- 41 張官方原頁與 4 張採用原幀，共 45 張，均已實際原尺寸顯示並閱讀。
- 既有兩章 61 節、36 題完整詳解、50 題互動題，共 86 題。
- 原三子空間 Notebook 39 格的程式、文字與已保存文字輸出。
- 最終 5 個 append、4 組原幀圖說及 8 張新增來源卡。

## 獨立數值

以 Fraction 自行做列消去、精確矩陣乘法，行列式以排列展開重建；符號化簡用於比較最後的多項式。未引用作者函式。

25 項、153 個數值全部通過。包括兩個三子空間矩陣、欄與列關係、轉置秩、零空間、秩分解、所有原課特徵值算例、實與複數旋轉方向，以及相似公式中多餘 A 對行列式造成的差異。

實跑：`376299069d1d47189859df9cd63a39a9`；結果觀察：`69bae11b8eb24c0997ed822b93a9a60b`；exit 0。

## 候選保留比對

Fresh 比對 185 項通過，實跑 `9d6908e4715d4bfba33a2fabb82c3245`，exit 0。原節、題目、來源卡及舊圖片順序保留；39 格 Notebook 的 source 與已存文字輸出逐格相同。

| 講義 | 節數 | 圖數 | 題數 | 來源卡 |
|---|---:|---:|---:|---:|
| matrix-associated-subspaces-2016 | 40 | 39 | 60 | 15 |
| eigenvalues | 21 | 24 | 26 | 12 |

兩列官方課表的六個原始 PDF／PPT／影片連結均一致。新內容為五段 append、四張影片原幀；本次沒有新增節、題或 Notebook。

作者已實際 render 的 37 組新 KaTeX 全部通過，獨立全文閱讀亦確認公式未改動數學內容。

## 原畫面確認

- associated 第 6 頁的右下角是 −10，對應三個主元、兩個自由變數。
- eigen 第 19 頁原圖顯示 Dependent；文字層的 independent 是被覆蓋的動畫底層。
- 靜態 PDF 第 20、23 頁部分展開式留白，2646、3042 秒原幀保留完整算式。
- 第 25 頁第二行多印一個 A。第 124 段口述（3623.3–3654.02 秒）明說要塗掉，3804 秒原幀可見紅筆更正。最終稿使用 P⁻¹(A−tI)P，並寫明 det(P⁻¹)det(P)=1。
- 3042 秒手繪箭頭、座標與矩陣皆為逆時針九十度；講義沿此方向，並明確說明實數域的特徵值結論。
- 既有全文已包含 det(A−tI) 的 (−1)ⁿ 前導係數與 g≤a 的完整證明。

## 報告

- `20261118-hundredthirtieth-la-spaces-eigen2018-peer-source-reading.json`：完整來源與 45 張原生閱讀紀錄。
- `20261118-hundredthirtieth-la-spaces-eigen2018-peer-numeric.json`：25 項獨立結果。
- `20261118-hundredthirtieth-la-spaces-eigen2018-peer-candidate-review.json`：185 項保留與來源檔案比對。
- `20261118-hundredthirtieth-la-spaces-eigen2018-peer-review.json`：canonical 審閱報告。

正式共享檔未改動。
