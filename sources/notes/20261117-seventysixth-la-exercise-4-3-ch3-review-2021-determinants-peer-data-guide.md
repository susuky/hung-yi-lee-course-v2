# 76 行列式：獨立互審資料指南

主筆：/root/resume_orthogonal_basis53。Lesson：determinant-exercises-2021。父 claim：20261117-seventysixth-la-exercise-4-3-ch3-review-2021。此篇擁有 F1FctyDLW6U；Chapter 3 內容約 1521.12–3301.55 秒，完整 106 cues 已讀。前段 Q83/84 由第 75 批接入。

## 已保存主資料

Core：experiments/determinant_exercises2021.py

- output/determinant-exercises-2021/main/results.json
- output/determinant-exercises-2021/main/arrays.npz

原執行 d5e41e96fc004aa59cf77c97cc781f53 已親讀 completed / exit 0：40 cases、221 arrays、2,113 精確值。請直接沿用保存資料。

每個 packet 有 kind、info、matrices。JSON 的 matrices[key] 保存 shape、逐列精確分數字串 values、NPZ array 名稱。NPZ 只把同一數值轉為 float；空矩陣保留原 shape。info 中的 SymPy 數值轉成字串，布林值保留 bool。

各函式直接回傳 packet；verify 檢查所用恆等式，save_cases 把各命名 packet 寫入 JSON/NPZ。列運算、消去、區塊相鄰交換保存每一步，不需要執行 main_cases 來看既有結果。

## 圖片

- experiments/determinant_exercises2021_figures.py
- assets/diagrams/determinant-exercises-2021/manifest.json
- 同目錄 25 PNG

原繪圖 74103800e6c34f76b6ff28dc44d40e6c 已親讀 completed / exit 0。load_cases 只讀保存矩陣；from_packet 用於 Notebook。原圖與計算圖分開，原畫面採用 22 張，27 張原尺寸均已讀。

## Notebook

- notebooks/determinant-exercises-2021.ipynb（預設）
- .qa/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-notebook-modified.ipynb（作者全改參數）
- .qa/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-notebook-spec.json（23 控制／43 欄，所有 modified 欄均與預設不同）
- .qa/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-notebook-build-execute.py

兩個原執行均已親讀 completed / exit 0：預設 6a66908db4e44b7085ae13a91c3ad19f；修改 2aa550b71c4e45a4bc3fcd5b077ce41a。兩本均49 cells／24 code全執、24 PNG、cell stderr 0。預設121 arrays／974值；全改43欄後119 arrays／1,095值。報告在 sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-notebook-{default|modified}-run.json，逐格輸出在 -text.json，PNG 在 -images/。

保存數據目錄：experiments/output/determinant-exercises-2021/notebook-{default|modified}/data/{results.json,arrays.npz}；相鄰 controls.json 保存實際參數。Notebook 初始化含 CORE_SOURCE/FIGURE_SOURCE。remember 以完整 packet 名稱替換 ALL_CASES 的一筆，重跑單格保留其他案例。

| cell | control | 可改欄位 |
| --- | --- | --- |
| 3 | area | A |
| 5 | row_operations | A, OPERATIONS |
| 7 | multilinear | TEMPLATE, ROW_INDEX, U, V, ALPHA, BETA |
| 9 | scaling | A, SCALE, ROW_INDEX |
| 11 | triangular | U |
| 13 | elimination | A |
| 15 | cofactor | A, ROW_INDEX |
| 17 | product | A, B |
| 19 | addition | A, B |
| 21 | inverse_power | A, EXPONENT |
| 23 | transpose | A |
| 25 | block_swap | M, N |
| 27 | permutation | ORDER |
| 29 | similarity | A, B |
| 31 | diagonalization | P, DIAGONAL |
| 33 | nilpotent | WEIGHTS |
| 35 | powers | A, STEPS |
| 37 | orthogonal | T, REFLECTION |
| 39 | shear | AMOUNT |
| 41 | skew | A12, A13, A23 |
| 43 | skew_blocks | VALUES |
| 45 | parameter | C |
| 47 | generalized_block | C, D |

row/column 索引為零起算。區塊交換圖的原始列編號從一開始。分數輸入用 '1/2' 字串。square 型控制使用非空方陣；面積與相加交叉項採 2×2；區塊 m,n 正整數且總階數不超過12；反矩陣與相似變換保留可逆前提。冪零控制是加權上移鏈，零權重會縮短最早歸零次方。

## 原始來源

- sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-source-reading.json
- sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-selected-frames.json
- sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-supplement-source-reading.json/.md
- 主 PDF/PPT：la2021-chapter-3-exercises（10頁、49OMML、1note、30原始PPT圖）
- 補充：la2021-det-more-property.pdf／la2021-review-linked-determinants.pptx（16頁、80OMML、3notes）

正文應明確處理：三角矩陣的零對角、行列式對單列線性、相加不是一般公式、區塊換位的 mn 次相鄰交換、故意錯證 det(-A) 的 n 次方、偶數階反對稱可逆和奇異兩例。教學後段無音訊缺口；3413.11秒起是下課靜音。


## 最終稿與局部圖面更新

正式稿已組裝於 sources/notes/20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-lesson.json，56正文＋36全解＋24MC。practice-exact.json 保存84次比較／173值及3段HTML抽取程式的實跑。原程序99f3bcc981de4eb392ad93b05dd81701 actual0。

main15與Notebook cell27的右表標題已明寫「逆序位置配對（從 0 起算）」；main21與cell39的第一欄名稱移到箭頭下方。局部原程序1c9b0f37eb0744278bf797abf22e3182 actual0，兩本embedded同步；只沿保存資料重畫，數值未重建。完整交接見 20261117-seventysixth-la-exercise-4-3-ch3-review-2021-determinants-handoff.json。
