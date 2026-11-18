# 第 87 批獨立同儕審查

**通過。** 36 節新正文、36 題完整詳解、24 題選擇題、三組 Notebook 的文字及圖像均已讀完；一處讀圖方向字樣已修正。

講義：linear-combination-systems-2021  
審查者：/root/continue87_peer  
完成時間：2026-11-17T17:46:06+00:00

## 數學與實際執行

直接使用保存的輸入，以獨立 SymPy RREF、nullspace、gauss_jordan_solve、微分、積分及矩陣公式重建全部答案。未匯入作者計算模組作為答案來源。

| 資料 | 例子 | 陣列 | 精確值 |
|---|---:|---:|---:|
| experiments/output/linear-system-review2022/main/calculations.json | 27 | 988 | 11279 |
| experiments/output/linear-system-review2022/notebook-seed113/calculations.json | 27 | 1010 | 11763 |
| experiments/output/linear-system-review2022/notebook-seed113/editable-controls/calculations.json | 16 | 580 | 8069 |
| experiments/output/linear-system-review2022/author-controls/editable-controls/calculations.json | 16 | 414 | 2718 |
| experiments/output/linear-system-review2022/peer-controls/editable-controls/calculations.json | 16 | 442 | 4278 |

合計 102 組例子、3,434 個陣列、38,107 個精確值，涵蓋 130 次 RREF 與 473 次列運算。每步基本矩陣、其反矩陣、累積左乘、最終 RREF、完整解、欄座標與殘差均已對照。每個保存的 NPZ 陣列也與顯示資料一致。

36 題練習另以題目給定的數字重建 147 個陣列、801 個值。純證明題逐步閱讀；兩段刊出程式從候選 HTML 原文抽出執行，主元欄、rank、nullity、欄重建與零空間結果均吻合。

## Notebook 改參

同儕另外修改 16 個實驗的 48 個欄位，全部與預設不同，每個實驗也與作者的改參例不同。實際執行 17 格程式並產生 16 張圖，Notebook 中沒有 error 或 stderr 輸出。所有文字輸出與圖片已讀完。

改參包含分數與負值、非零偏移、反向／變動積分區間、不同矩陣尺寸、兩個自由參數、非 REF、第一欄為零的主元選取、保留欄空間的右側擾動，以及 rank 2 的七未知數無解系統。

## 圖與內文

逐張顯示並閱讀 107 張原生圖：36 張影片原幀、23 張主圖、預設 16 張、作者改參 16 張、同儕改參 16 張。三組 Notebook 合計 107 格的可見文字內容也已閱讀。全部 59 組新圖說與替代文字均已對照。

新正文的證明涵蓋兩解生成無窮多解、相依關係、rank-nullity、列運算等價、完整解集、左核相容條件、欄對應與基底。24 題 MC 的題幹、四個選項及解析已逐題檢查，正解位置各 6 題。

## 已修正

參數切換圖的 c 是橫軸，r2022-parameter-switch 原文的「上下比較 c」改為「左右比較 c」。raw part3、additions、完整候選 JSON 與 HTML 均已同步。

## 交接

候選講義為 69 節、91 張圖、60 題。沒有待解問題。root 依最新 additions 整合正式檔案並執行建置與瀏覽器檢查。

- 獨立數值：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-independent-numerics.json
- 練習及刊出程式：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-practice-reference.json
- 改參執行：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-controls.json
- 原生圖：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-native-review.json
- 內文：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-content-review.json
- 來源閱讀範圍：sources/notes/20261117-eightyseventh-la-linear-system-review2022-peer-source-reading.json

各原程序的 actual exit code 與完成讀取紀錄保存在同名 canonical JSON。
