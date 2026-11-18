# 58 期末複習：數據與 Notebook 互審指南

- BASE：20261116-fiftyeighth-final-review2016
- lesson：final-review-2016；官方 la2016-spring-t01-r031，2016/06/15。
- 完整稿：sources/notes/20261116-fiftyeighth-final-review2016-lesson.json。
- 正文：part1/part2/part3，20/20/22 節；60 全解在 practice.json（原分 practice1/2），24 MC 在 mc.json。
- 來源準備：同 BASE-peer-source-preparation.json/.md；15 PDF、13 PPT、1 個實質備註，根代理已完整讀取；作者另逐張 native 讀完 15 頁。此列無影片、0 原幀，成品採 14 張官方題圖。
- 來源已完成的 67 組／165 值：同 BASE-source-exact-checks.json；不要重新下載、重做此套來源計算。

## 程式與原始執行

- experiments/final_review2016.py：20 個可改函式與 8 組 fresh Cayley 矩陣，全部運算均可從參數重建。
- experiments/final_review2016_figures.py：只讀保存陣列畫 20 張圖。
- 主資料原 process 5af6a5cdf11b470586947d4c28cfb7fc，已讀 actual exit 0。
- 主圖原 process 85638d402f594b499ad20239eedcfedd，actual exit 0。
- Notebook notebooks/20261116-final-review2016.ipynb，原 process 1f73ea0a3ed34d67b583bbc7522c6e47，actual exit 0；46 cells、23 code 全部執行、20 PNG，11.043 秒。
- 變參數原 process b41b5833b4364d19ae082fb284d26d38，actual exit 0；20 個既有實驗格全部實際執行，51 個參數賦值全部改動。記錄 BASE-author-controls.json；程式 .qa/BASE-author-controls.py。
- 新題精算原 process e4fbcb90aab94d60a2ae393efc1b0a0c，actual exit 0；117 組／406 比較值、118 arrays／407 保存值。記錄 BASE-author-exact-checks.json。
- 局部圖文刷新原 process f9654d24aadf4c8abf11ec82c972c19c，actual exit 0：圖6圖例移至左上；圖11右側直接畫齊次方程結果零線；實執 Notebook cell15/25 及原 controls 06/11，保留其他 custom packets。20 個不同控制案例，當時合計22次案例執行；其後零多項式控制10刷新，最終共23次。
- 第38題已採實數域的原句判錯、3×3 diag(1,R90) 非真空反例，正文與答案表同步。第46節已明確用 C∞(R)；練習18座標改為 x=5y。

## 保存資料

根目錄 experiments/output/final-review-2016/：

| 子資料夾／檔 | arrays | 保存數值 | exact | float |
| --- | ---: | ---: | ---: | ---: |
| main/arrays.npz + results.json | 315 | 23479 | 275 | 40 |
| notebook-seed79/arrays.npz + results.json | 315 | 23479 | 275 | 40 |
| notebook-seed79/custom-arrays.npz + custom-results.json | 211 | 23007 | 171 | 40 |
| author-controls/custom-arrays.npz + custom-results.json | 200 | 21103 | 160 | 40 |
| practice/arrays.npz + results.json | 118 | 407 | 118 | 0 |

正式主程式與 Notebook build 已完成。互審讀已存資料獨立重算，不再啟動 build。

results.json 的 cases 記錄 kind、parameters、array_keys。exact_arrays 每項有 shape、row-major 字串 values；NumPy 對應浮點表示。float_keys 是曲線取樣、數值特徵值與格點。custom-results.json 的 controls 以函式名稱映射最新參數。修改某格時僅按該案例先前的 array_keys 移除自己的資料，其他案例保持。

core 的 rat 使用 Rational(str(value))，整數與有理參數均以精確式運算。複數旋轉根以實部與虛部分開保存。practice 的複數行列式也分 real/imag；來源第38題額外計算標為 item 0，60 題本身是 item 1–60。

## Notebook 控制格

設定 cell1、載入 cell3；實驗 code cell 為 5,7,…,43。最後 cell45 列已保存控制。

1. eigen_pair：A_LAMBDA、B_LAMBDA、SCALE。
2. nilpotent：N 1–8、WEIGHT。
3. sign_transpose：DIAGONAL 1–5個、SHEAR。
4. similarity：SHEAR、SECOND_SHEAR、LAMBDA、OTHER。兩根相等時改回完整三維特徵空間基底；此分支已實跑通過。
5. multiplicity：LAMBDA、LINK（0讓幾何重數變2）。
6. rotation：SCALE（0是零矩陣）。
7. cayley：A11、A12、A21、A22、MAX_POWER 0–20。
8. closure：N 1–8、SCALAR（N=1奇異集合只有零）。
9. evaluation：S1、S2（相等時一個取值零空間）。
10. integration：COEFFICIENTS 1–8項、A<B。
11. ode：OMEGA>0、C1、C2。
12. skew：三個 COEFFICIENTS。
13. polynomial_kernel：DEGREE 0–8、ROOT（degree0基底1×0）。
14. derivative：DEGREE 0–8、LEADING。
15. exponential：RATE、AMPLITUDE（振幅0是零函數）。
16. coordinate_metric：SHEAR、SCALE≠0。
17. transform_metric：A11、SHEAR、SCALE（可試rank0/1/2）。
18. symmetric_skew：abs(OFF)<2、SKEW。
19. partial_integral：CUTOFF、POWER 1–6、MEASURE_END、DOMAIN_END；0≤兩位置≤終點、終點>0。
20. polynomial_inner：DEGREE 0–6、A<B、COEFFICIENT_SEED。

## 圖與 native 路徑

- 主圖：assets/figures/final-review-2016/manifest.json。
- Notebook 輸出：BASE-notebook-run.json 的 images；同 BASE-notebook-images/cell-005-00.png 至 cell-043-00.png，cell15/25 原路徑已局部刷新。
- 作者變參數圖：BASE-author-controls.json 的 images；同 BASE-author-control-images/01-eigen_pair.png … 20-polynomial_inner.png。
- 來源題圖：assets/slides/la2016-review-final-v2/page-002.webp … page-015.webp。
- 新圖全部由實際保存陣列繪製。作者已逐張 native 讀完 15 官方頁、20 主圖、20 Notebook 圖、20 修改控制圖；完整紀錄在 BASE-author-source-review.json。

只編輯58專屬檔；不要改共用 catalog/routes/docs。不要 hash/commit/push。需要內容修正請傳作者與 root；不要重建已完成數據。

- 最後 caption/零曲線刷新：4ea2a37829284ea99b2430b25724b2bf actual exit 0；最終組裝、公式與結構檢查：1b9225a6f080488a8c053ec76fb72789 actual exit 0。
- 作者交接：同 BASE-handoff.json/.md。獨立 peer 由 /root/resume54_author 進行。
