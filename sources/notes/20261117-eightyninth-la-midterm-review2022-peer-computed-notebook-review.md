# 第 89 批獨立複核：通過

原題、推導、練習、圖說與三組可改 Notebook 已完成獨立複核，待 root 正式整合。新增 30 主節、4 練習節、24 完整題解及 12 選擇題；完整候選為 99 節、111 圖、96 題，原有 65 節與 60 題保留。

## 計算與 Notebook

直接從題目及參數重建矩陣，以獨立 SymPy 計算比對，未載入作者計算函式。五套資料共 84 組、671 陣列、3,977 數值及 193 個資訊欄位全部相符；第 58 題符號行列式為 4(5a−3)。刊出 HTML 內兩段程式也直接擷取實跑，輸出與講義一致。

| 資料 | 組數 | 陣列 | 數值 |
|---|---:|---:|---:|
| 主圖 | 18 | 146 | 840 |
| Notebook 預設 | 14 | 116 | 714 |
| Notebook 作者變更 | 14 | 116 | 624 |
| Notebook 獨立第三組 | 14 | 113 | 583 |
| 練習 37–60 | 24 | 180 | 1,216 |

Notebook 共 32 格、17 程式格、14 組可改參數，第三組的 35 個欄位全部與預設及作者變更組不同。三組均實際執行完整程式，無 cell errors 或 cell stderr，每組產出 14 圖。第三組涵蓋重合子空間、三維滿秩生成矩陣、奇異替換但目標仍在 span、空核、右乘旋轉核方向及零行列式。

## 原生圖與來源

本 reviewer 逐張原生閱讀全部 33 採用原幀、18 主圖及 42 Notebook 圖，另讀官方 PDF 第 4 頁，共 94 張不同影像。完整 48 頁 PDF 原生閱讀及舊章比較由前一獨立來源 reviewer 完成，紀錄保留於 peer-source-reading；完整 201 cues 影片 ASR 由 root 與作者讀取。本 reviewer 已讀相關記錄及全部新增正文、24 題完整解答、12 MC 與 51 圖說。

## 已修正項目

1. 官方 PDF 與影片的第二個輸入都為 (2,1)。正文與圖說改為原題 k=2、k=1 為新增比較例，兩個標準矩陣的推導保留。
2. 可改 span 矩陣的圖標題改為「主元欄形成的基底」，適用第三組的 rank 3。
3. 新增 MC 第 5 題明問「充要條件」，正答 index 1。
4. 新增 MC 第 10 題錯誤選項改為「Null A 只有零向量」，正答 index 1。
5. 零尺寸矩陣顯示實際 r×c 與「空矩陣」，3×0、0×3、2×0 均逐張核對。
6. 主 07 的表格均在自身 subplot 內；再將橫向留白由約 56.57 px 加大至 129.06 px。主圖及三組 Notebook 的 span 圖已同步並重新原生閱讀。
7. 五處來源圖說對準該張畫面，包含組合單射的中間等式、方陣滿秩條件、初等矩陣分解、刪減／補成基底與乘積秩的中間空間。

## 最後實跑

| 工作 | Process ID | Exit |
|---|---|---:|
| 主圖數值與圖 | 12ac203f61324e62a3e8e5f50e63b370 | 0 |
| 主 07 間距調整 | 4afc9956c3e74899aa393ff126fdf6cf | 0 |
| 預設與作者變更 Notebook | bfe07e30ff954eb29aac497de370d8fd | 0 |
| 第三組 Notebook | 822a28014b2642b9a0a9790cd4a7a597 | 0 |
| 最後候選組裝 | ba2a79651bb64b2f942567fab4209997 | 0 |
| 獨立重算與兩段刊出程式 | 2187a19a846f48e787f25d3e15156d79 | 0 |

主 07 原生 job：45c3bdd8f50a49439a47fea5349dbd2f。三組 span 圖原生 jobs：ba00e91875584dbaaaf208633239fe10、6e0c25e885d04b1b8c2c9bd376be3bc3、20d8618fdc5d48c09cd3b17254177a7e。

## 交接檔

- additions、完整 candidate、draft、selected-assets 均已同步。
- 詳細計算：20261117-eightyninth-la-midterm-review2022-peer-independent-numerics.json
- 原生圖記錄：20261117-eightyninth-la-midterm-review2022-peer-native-reading.json
- 修正紀錄：20261117-eightyninth-la-midterm-review2022-peer-revisions.json
- 結構與保留檢查：20261117-eightyninth-la-midterm-review2022-author-assembly-checks.json

root 接續正式整合與瀏覽器檢查。獨立複核沒有未結事項。
