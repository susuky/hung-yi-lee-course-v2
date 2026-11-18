# matrix-rank-transpose-exercises-2021：同儕原尺寸圖面檢查

狀態：passed。

共 116 張：主圖 24、預設 Notebook 22、獨立改參數圖 22、官方 PDF 17、採用原幀 31。

## 修正確認

- 實際列/欄倍率不同，標題仍寫相同倍率 → 左乘縮放各列，右乘縮放各欄；原案例重執與原尺寸閱讀通過。
- 秩零分解係數F為0×2卻被標為空基底 → 通用空尺寸矩陣標示空矩陣；原案例重執與原尺寸閱讀通過。

## 計算圖逐張紀錄

- assets/diagrams/matrix-rank-transpose-exercises-2021/01-left-invertible.png — 三個矩陣的尺寸、乘積與rank2 footer清楚；左乘可逆條件明示。
- assets/diagrams/matrix-rank-transpose-exercises-2021/02-singular-left.png — 奇異P矩陣與rank1保留相符，表格值清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/03-right-invertible.png — 右乘Q與AQ逐欄可讀，rank2保留和4×4 Q尺寸清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/04-zero-rows.png — RB兩非零列而rank1的數字與圖說一致，零列和相依列易辨。
- assets/diagrams/matrix-rank-transpose-exercises-2021/05-product-zero.png — imB與kerA重合在垂直線；右邊兩欄零標記分行可讀，caption明講重合。
- assets/diagrams/matrix-rank-transpose-exercises-2021/06-product-survives.png — imB斜線與kerA垂直線清楚分開；AB保留一非零方向，零欄點與箭頭可辨。
- assets/diagrams/matrix-rank-transpose-exercises-2021/07-rectangular-product.png — 3×4乘4×2得到3×2、各rank2與上界2一致；數字清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/08-transpose-rref.png — A→R→Rᵀ→RREF四格完整，轉置字型與兩標準欄可讀。
- assets/diagrams/matrix-rank-transpose-exercises-2021/09-transpose-nullities.png — 4×2與3×1核基底及4−2/3−2維度對照正確，字型無缺字。
- assets/diagrams/matrix-rank-transpose-exercises-2021/10-prefix.png — 前綴第一欄仍RREF，後綴主元2→1的對照直接且caption吻合。
- assets/diagrams/matrix-rank-transpose-exercises-2021/11-right-inverse-square.png — 轉置增廣、消去結果、X與XB四格完整；逆矩陣/轉置上標清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/12-right-inverse-rectangular.png — 3×5增廣與2×3解的尺寸清楚，右半邊轉置值及乘回值一致。
- assets/diagrams/matrix-rank-transpose-exercises-2021/13-unique-transform.png — A的第2/4欄C、C⁻¹與PA=R均可讀，主元索引1起算寫明。
- assets/diagrams/matrix-rank-transpose-exercises-2021/14-nonunique-transform.png — 零列縮放D、E與DE六格完整，最後列2倍與相同R對應，footer如實可逆且不同。
- assets/diagrams/matrix-rank-transpose-exercises-2021/15-transform-family.png — E,N,H及HNᵀ、P、PA六格數值可讀，自由參數2與可逆結果正確。
- assets/diagrams/matrix-rank-transpose-exercises-2021/16-similarity.png — P⁻¹AP相似變換的A/P/B及相同rank2清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/17-similarity-transpose.png — Q=P⁻ᵀ與Bᵀ=Q⁻¹AᵀQ完整，所有上標與負號可讀。
- assets/diagrams/matrix-rank-transpose-exercises-2021/18-symmetric-noncommuting.png — 對稱A/B與不交換乘積六格，ABᵀ=BA及非零交換差清楚，false結論吻合。
- assets/diagrams/matrix-rank-transpose-exercises-2021/19-symmetric-commuting.png — 原尺寸已讀；矩陣、標題、維度與圖說相符，無遮擋或缺字。
- assets/diagrams/matrix-rank-transpose-exercises-2021/20-row-column-scaling.png — 標題與空矩陣標示局部修後，已 fresh 原尺寸確認。
- assets/diagrams/matrix-rank-transpose-exercises-2021/21-independent-versus-spanning.png — 標題與空矩陣標示局部修後，已 fresh 原尺寸確認。
- assets/diagrams/matrix-rank-transpose-exercises-2021/22-rank-factorization.png — 原尺寸已讀；矩陣、標題、維度與圖說相符，無遮擋或缺字。
- assets/diagrams/matrix-rank-transpose-exercises-2021/23-rectangular-inverse.png — 原尺寸已讀；精確值、圖說、尺寸與標籤清楚。
- assets/diagrams/matrix-rank-transpose-exercises-2021/24-transpose-order.png — 原尺寸已讀；精確值、圖說、尺寸與標籤清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/row_column_scaling.png — 原控制重執數值逐項相同；縮放標題與 0×2 係數矩陣的標示已修正，原尺寸可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/left.png — 新參數原尺寸已讀；可逆/奇異乘法與零列條件標示正確。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/left_singular.png — 新參數原尺寸已讀；可逆/奇異乘法與零列條件標示正確。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/right.png — 新參數原尺寸已讀；可逆/奇異乘法與零列條件標示正確。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/zero_rows.png — 新參數原尺寸已讀；可逆/奇異乘法與零列條件標示正確。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/product_directions.png — 新參數原尺寸已讀；AB=0、矩形乘積、轉置與零矩陣的核維度均清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/rectangular_product.png — 新參數原尺寸已讀；AB=0、矩形乘積、轉置與零矩陣的核維度均清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/transpose.png — 新參數原尺寸已讀；AB=0、矩形乘積、轉置與零矩陣的核維度均清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/transpose_nullity.png — 新參數原尺寸已讀；AB=0、矩形乘積、轉置與零矩陣的核維度均清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/prefix.png — 原尺寸已讀；零欄前綴、含分數的右除、矩形增廣及唯一消去矩陣皆可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/right_solve.png — 原尺寸已讀；零欄前綴、含分數的右除、矩形增廣及唯一消去矩陣皆可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/right_solve_rectangular.png — 原尺寸已讀；零欄前綴、含分數的右除、矩形增廣及唯一消去矩陣皆可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/unique_transform.png — 原尺寸已讀；零欄前綴、含分數的右除、矩形增廣及唯一消去矩陣皆可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/nonunique_transform.png — 原尺寸已讀；零倍率正確標示不可逆、左核解族與相似轉置值清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/transform_family.png — 原尺寸已讀；零倍率正確標示不可逆、左核解族與相似轉置值清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/similarity.png — 原尺寸已讀；零倍率正確標示不可逆、左核解族與相似轉置值清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/similarity_transpose.png — 原尺寸已讀；零倍率正確標示不可逆、左核解族與相似轉置值清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/symmetric_products.png — 原尺寸已讀；對稱乘積、相依欄和矩形單側逆的條件標示清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/basis.png — 原尺寸已讀；對稱乘積、相依欄和矩形單側逆的條件標示清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/rectangular_inverse.png — 原尺寸已讀；對稱乘積、相依欄和矩形單側逆的條件標示清楚。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/rank_factorization.png — 原控制重執數值逐項相同；縮放標題與 0×2 係數矩陣的標示已修正，原尺寸可讀。
- experiments/output/matrix-rank-transpose-exercises-2021/peer-controls/images/transpose_product.png — 1×2乘積轉置相符，尺寸不容許的同向乘法未畫成結果。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-003-01.png — 預設Notebook實際嵌入圖已原尺寸讀取，文字數字完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-005-01.png — 預設Notebook實際嵌入圖已原尺寸讀取，文字數字完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-007-01.png — 實際嵌入圖原尺寸已讀；矩形乘法及零乘積圖文完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-009-01.png — 實際嵌入圖原尺寸已讀；矩形乘法及零乘積圖文完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-011-01.png — 實際嵌入圖原尺寸已讀；矩形乘法及零乘積圖文完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-013-01.png — 實際嵌入圖原尺寸已讀；矩形乘法及零乘積圖文完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-015-01.png — 實際嵌入圖原尺寸已讀；轉置、核維度、前綴與轉置增廣的數字與標籤完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-017-01.png — 實際嵌入圖原尺寸已讀；轉置、核維度、前綴與轉置增廣的數字與標籤完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-019-01.png — 實際嵌入圖原尺寸已讀；轉置、核維度、前綴與轉置增廣的數字與標籤完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-021-01.png — 實際嵌入圖原尺寸已讀；轉置、核維度、前綴與轉置增廣的數字與標籤完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-023-01.png — 實際嵌入圖原尺寸已讀；非連續主元、矩形右除及非唯一解族均完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-025-01.png — 實際嵌入圖原尺寸已讀；非連續主元、矩形右除及非唯一解族均完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-027-01.png — 實際嵌入圖原尺寸已讀；非連續主元、矩形右除及非唯一解族均完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-029-01.png — 實際嵌入圖原尺寸已讀；非連續主元、矩形右除及非唯一解族均完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-031-01.png — 實際嵌入圖原尺寸已讀；相似、轉置與非交換對稱乘積文字完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-033-01.png — 實際嵌入圖原尺寸已讀；相似、轉置與非交換對稱乘積文字完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-035-01.png — 實際嵌入圖原尺寸已讀；相似、轉置與非交換對稱乘積文字完整。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-037-01.png — 新版左右縮放標題已原尺寸確認，倍率與結果相符。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-039-01.png — 新版空矩陣標示已原尺寸確認，欄獨立與生成條件清楚。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-041-01.png — 實際嵌入圖原尺寸已讀；秩分解、矩形乘積和轉置順序正確。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-043-01.png — 實際嵌入圖原尺寸已讀；秩分解、矩形乘積和轉置順序正確。
- sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-rank-transpose-notebook-default-images/cell-045-01.png — 實際嵌入圖原尺寸已讀；秩分解、矩形乘積和轉置順序正確。

來源逐頁及原幀閱讀詳見 sources/notes/20261117-seventyfourth-la-exercise-2-4-4-1-2021-peer-source-reading.json。
