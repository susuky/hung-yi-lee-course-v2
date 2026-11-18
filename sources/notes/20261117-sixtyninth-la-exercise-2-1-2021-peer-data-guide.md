# Exercise 2.1：作者計算與 Notebook 資料指南

- BASE：20261117-sixtyninth-la-exercise-2-1-2021
- Lesson：matrix-products-exercises-2021
- 作者：/root/resume54_author
- 課表列：la2021-fall-t02-r006
- 原始來源已全部讀完；詳見同 prefix 的 author-source-preparation.json。
- 原片只講 58、60、59、61；PDF 第 5–9 頁的 62、63、64、65、66、68 為明列的官方教材補解。
- Q62 矩陣請依原尺寸 PDF 第 5 頁；文字抽取的順序錯亂，核心 SOURCE_A 已依畫面填入。

## 穩定程式與保存資料

- experiments/matrix_products2021.py
- experiments/matrix_products2021_figures.py
- experiments/output/matrix-products-exercises-2021/main/calculations.json
- experiments/output/matrix-products-exercises-2021/main/figures/manifest.json
- assets/diagrams/matrix-products-exercises-2021/
- notebooks/20261117-matrix-products2021.ipynb
- experiments/output/matrix-products-exercises-2021/notebook-seed89/calculations.json
- experiments/output/matrix-products-exercises-2021/notebook-seed89/editable-controls.json
- experiments/output/matrix-products-exercises-2021/author-controls/editable-controls.json
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-controls-index.json
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-run.json
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-text.json
- .qa/20261117-sixtyninth-la-exercise-2-1-2021-notebook-spec.json

## 原程序

| 工作 | 原 process | 已親讀結果 |
|---|---|---|
| 全來源 checkpoint | 86b932eebed649a699e6a47ce16a50d7 | actual exit 0 |
| main | 2ad97f34c61547d48e0f11cdf0aff106 | actual exit 0；28 packets、360 exact arrays、2,852 values、5 RREF、21 rowops |
| 22 張主圖 | 3311437068044d129f37e343ef04f00f | actual exit 0 |
| 整本 Notebook | 1dc3b97908c74962be19f0dbe1a299bb | actual exit 0；39 cells、19 code、17 PNG，cell errors/stderr 空 |
| 作者改參前 8 格 | 6ddd7a071fd24414accf2bfacd0ad2ee | 8 格各完成 1 PNG、0 warning；driver 在第 9 格發現 B 與預設相同而 exit 1。前 8 格保留，未重跑。 |
| 作者改參第 9–17 格 | 05ee0fcf9ec1428d80f70585ff42f625 | actual exit 0；17 格共 45 欄全部改動，218 exact arrays／1,894 values，0 cell error／warning |

第一個 main 嘗試 4a588f999afc4aa8b21aff2da7f30481 在三角 mask 的 SymPy BooleanTrue 轉 int 處失敗，改為 int(bool(...)) 後由上表 main 完成；無舊 main 結果混用。
Notebook kernel 程序有啟動層的 transport/startup warning；全部 19 個程式格實際執行，格內沒有 stderr 或 error。

## Schema

最外層 lesson、seed、cases、fresh；手改檔只用 cases。
每 packet 有 label、arrays、exact、shapes、info。

- exact：每個值的精確 SymPy 字串，主要為有理數；rotation45 含根式。
- arrays：同值轉成浮點供繪圖，維度以 shapes 為準。
- info.row_reductions：每次 RREF 的初始矩陣、完整 rowop 與 state_arrays。
- product 的 entry_terms：每列對應一個輸出位置 (i,j)，依 row-major 排列；每欄對應 k。
- entry_partial_sums：同一列逐項加總。
- composition 的 entry_terms 仍對應 AB；另外保存 BA、AV、BAV、BV、ABV。
- kernel_product：N 是手動消去所得核基底，C 是可改組合矩陣，B=NC，AB 另存。
- triangle 的 allowed_term_mask 是「由三角結構允許非零」，實際數值為零的項仍可能標 1。
- trace_terms 的列加總等於 diag(AB)，欄加總等於 diag(BA)。
- matrix_unit 的 R、S 採 1 起算；程式內轉成 0 起算。
- polynomial 的 coefficients 從常數項開始；每個冪與加權矩陣另存。

## 已執行 Notebook

17 格共有 45 個可改參數。每格 source 頂端列出參數；索引提供精確格號與欄位。計算與圖程式嵌入 cell 1，cell 3 是整套 seed89 對照資料。獨立互審可沿保存資料覆算，另實際改參數執行各格；不需重跑 baseline。

作者全文與 native 已完成；完整交接見同 prefix 的 handoff.json/.md、author-source-review.json、author-native-review.json、author-qa.json。

## 最終作者交接

46 節（40 正文＋6 練習）、36 全解、24 MC、39 圖。四套資料 1,168 exact arrays／9,220 values。作者已看完 22 main 與 17 改參圖；預設 Notebook 17 圖由 peer native。

矩形 cycle 的 A 明標輸入、不標對角，原 9f35b227752f4ab0b823d02f86d20e56 actual 0；default main/NB 不受影響。composition 圖例移到圖外上方，原 16f784b06bfb4aa1a8544ed55394cd81 actual 0。保存數據與 baseline 保留。

Q66 原頁只問 EB，BE 已明列延伸。root 的第72批後週錄影補充由 root 單獨處理。
