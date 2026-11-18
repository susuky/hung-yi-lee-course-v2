# 反矩陣 2016：完整互審通過

- 講義：matrix-inverse-2016
- 審讀：/root/resume_transfer_peer_rl18
- 正文 77 節、24 選擇題、36 題完整演練；Notebook 45 格／22 程式格，全部文字與輸出已讀。
- 最終採用的 39 張原片、25 張實算、2 張官稿，共 66 張正文圖，以及 21 張 Notebook 圖，皆已逐張原尺寸查看。
- 47 頁 PDF、47 張 PPT、17 則實質 notes、210 段主 ASR、86 段補 ASR、9 頁官方問題清單與 3 份 NumPy API 已核讀。
- 獨立數值：934 個保存陣列、40,980 個陣列值；4,236 組比較、44,354 個數值或條件、212 次列運算，最大誤差 0。
- 最後合稿：7 份分稿與題庫一致，66 張圖片的尺寸／alt／清單一致；722 式 KaTeX 零錯零警告，78 個本機連結出現、74 個不同目標皆存在。

## 核對重點

右逆全族與最小範數右逆採同一個課堂矩陣，清楚交代還原到哪一個解。解線的最短點由分數式求得，圖上的取樣呈現形狀。投入產出表使用 3055 秒已修正原片，與現行 PDF 的方向一致；61 項級數、誤差界與投入係數擾動均獨立重算。增廣矩陣的六次列操作、逆向次序、兩個 RHS，以及奇異矩陣的停點逐步核對。

浮點部分按實際存入的數字解釋。float64 的 q=52 例子中，A 保留微小差異而 b 已捨入，保存系統的解是 (2,0)。Notebook 新種子的精確矩陣與自訂需求也全數核算，計算資料保留。

## 已完成修訂

1. 乘積換序圖說改為「換個排列就得到另一個乘積」，吻合仍有相同座標的實際結果。
2. NumPy 範例的殘差與單位矩陣註解改為「接近零／接近單位矩陣」，實際執行確認浮點尾差。
3. 敏感度圖與圖說使用完整 ε=2^{−q} 指數。作者只刷新顯示，修後正文圖與 Notebook 圖已再次原尺寸查看。

## 紀錄

- 完整來源：20261116-thirtyfourth-matrix-inverse2016-peer-source-preparation.json
- 獨立數值：20261116-thirtyfourth-matrix-inverse2016-peer-numerical.json
- 原尺寸圖像：20261116-thirtyfourth-matrix-inverse2016-peer-native-review.json
- 合稿與公式：20261116-thirtyfourth-matrix-inverse2016-peer-final-qa.json、20261116-thirtyfourth-matrix-inverse2016-peer-math-qa.json
- Root 全文複核：20261116-thirtyfourth-matrix-inverse2016-root-content-review.json

作者稿已可正式整合；網站與互動頁的桌面／手機操作由 root 接續。
