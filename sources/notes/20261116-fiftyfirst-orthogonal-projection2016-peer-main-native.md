# 正交投影：計算圖逐張閱讀

27 張圖都已用原尺寸讀取，逐張對照獨立計算及圖說。第 12 圖的觀測空間標籤與第 19 圖的負值標籤已重新讀取修訂版本，全部通過。

- 01 complement-and-set：集合與子空間的差別由右側單點集合呈現；S 與 S-perp 無交點。
- 02 r4-complement：兩條方程、RREF 與兩個正交補向量逐項讀取。
- 03 r4-decomposition：四個分量相加重建原向量，平方長度 30=121/7+89/7。
- 04 line-decomposition：原向量、投影與殘差位置對應精確分數。
- 05 closest-point：距離平方曲線在係數 9/5 達最小。
- 06 line-projector：投影矩陣兩欄對應標準基底的投影，單位圓映成線段。
- 07 plane-projection：平面、投影 (0,4,2) 與垂直殘差 (1,-1,2) 可讀。
- 08 plane-gram：三列兩欄 C、二階 Gram 與三階 P 的矩陣尺寸正確。
- 09 basis-invariance：換基底後係數改變，乘回後得到相同投影。
- 10 orthogonal-versus-oblique：正交與斜投影的殘差距離及 P-squared=P 分別呈現。
- 11 redundant-coefficients：三個係數隨自由參數移動，三個輸出分量保持原樣。
- 12 two-geometries：修訂後外側圖例與 y1/y2/y3 軸標籤清楚，兩個觀測幾何可區分。
- 13 coefficient-landscapes：唯一係數對應單一低點，相依欄對應谷底。
- 14 constant-input：相同 x 的共同預測為平均 3，斜率可沿解族改變。
- 15 rod-fit：五筆連桿資料、擬合線與五個殘差一致。
- 16 rod-rounding：精確與顯示係數的預測和 SSE 逐項對照。
- 17 quadratic-fit：二次擬合曲線與五筆殘差對應精確係數。
- 18 degree-and-fit：巢狀設計欄增加時 SSE 不增加，四次插值達零。
- 19 interpolation-family：修訂後三個負預測以白字置於柱內，c=-1,0,1 清楚。
- 20 two-predictors：兩個輸入欄的觀測平面與設計矩陣一致。
- 21 trilobite-plane：原始二十筆三葉蟲資料的額部長、寬與身長標籤正確。
- 22 trilobite-residuals：二十個殘差與 C-transpose e=0 的三個分量相符。
- 23 near-parallel-gram：Gram 捨入與數值秩門檻的位置分別呈現。
- 24 near-parallel-solvers：法方程、QR、lstsq 在 q=27,50,54 的不同結果清楚。
- 25 coefficient-rounding：q=53/54 的係數表示與重建首分量對照。
- 26 fresh-projections：十二個新矩陣的子空間及正交補維度相加為環境維度。
- 27 zero-and-whole：零空間與整個空間的投影矩陣分別為 0 和 I。
