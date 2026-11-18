# PageRank HW4 2021：獨立互審

狀態：**passed**。73 節正文、60 題完整解答、24 題選擇題已逐式閱讀；沒有未結案項目。

## 實際重算與執行

四份作者保存數據共 110 packets、1,686 arrays、239,693 值，全部由獨立公式覆算。用 SymPy 重建矩陣與精確固定點，以 scalar math.fsum 迭代、NumPy lstsq 求 300 頁固定點，另獨立重播隨機漫遊和做符號微分；原程序 aa74b82c171e44bb9498a648ef991cde 已親讀 exit 0。

Notebook 24 個控制共 86 個可改欄位全部實際更換並在新 kernel 執行。新增 330 arrays／9,350 值也通過同一套獨立公式。原 982c74d3f098475e8e55e52400f1d3e2 exit 0；格內錯誤與 stderr 均為 0。作者主計算與整本 baseline 保持原結果。

練習另有 61 組精確計算、255 個 scalar 值。刊出的純 Python 解法也實際執行題目指定的一步、兩步例子，分數與排名吻合；原 ff8908e0c8a34110afd1a3d9d78baa46 exit 0。

## 圖面與修正

106 張圖已逐張原尺寸閱讀：26 主圖、27 Notebook 圖、27 改參數圖、20 原片幀、6 官方頁面。動畫狀態與圖說、矩陣／曲線／標籤皆已核對。

先前的 Notebook 暫時開頭格已還原；左右圖文字已同步；零步數收縮圖增加單點標記；單頁排名直接顯示唯一第一名；相鄰 bonus 名次改用獨立表格。沿原控制 08、20、22 局部重新執行，4.273 秒通過，其他案例保留。原 6f82507d28a04792896fdbfff734fccf exit 0。

24 題選項已依最終序列調整，每個答案位置各六題；逐題確認題幹、解說、所有選項文字與正確選項內容保持。Q59 使用相鄰名次的精確敘述。

## 來源狀態

原 HW4 助教 Drive 錄影此次為 HTTP 404，來源維持 partial／source_read_complete=false。完整同課觀念片 8kH2L5xF8vE 的 20 張原幀已採用並註明來源。正式介面與索引整合交由 root。

## 記錄

- 20261117-sixtyfourth-pagerank2021-peer-independent-numerics.json
- 20261117-sixtyfourth-pagerank2021-peer-controls-execution.json
- 20261117-sixtyfourth-pagerank2021-peer-practice-calculations.json
- 20261117-sixtyfourth-pagerank2021-peer-display-refresh.json
- 20261117-sixtyfourth-pagerank2021-peer-native-review.json
- 20261117-sixtyfourth-pagerank2021-peer-content-review.json
