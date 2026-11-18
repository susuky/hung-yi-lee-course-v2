# Linear Function in Coordinate System 2016 — 固定資料入口

- 作者程式：experiments/linear_function_coordinate2016.py
- 固定輸出：experiments/output/linear-function-coordinate-2016/main/{results.json,arrays.npz}
- 唯一主程序：3b8db60d1dd943cd875eb66549083b3f，實際 exit 0。
- seed 44；395 陣列／16,552 保存值；其中 390 個 exact Fraction 陣列、5 個 float64 圓周陣列。
- 35 份逐步列消去、260 個列操作；12 個新矩陣案例、81 個鏡射格點、27 個少一組觀測的映射；0 訓練更新。

## 保存格式

results.json 的 exact_arrays 逐鍵保存完整形狀的分數字串，包含每一個消去停點與左乘矩陣 E。arrays.npz 同鍵是 float64 顯示副本。array_schema 列出每鍵形狀／值數／精確或浮點種類。請以 exact_arrays 做獨立有理數核算，再核 NPZ 副本。

eliminations 的每一筆有 operations、pivot_columns_zero_based、states_key、left_transforms_key。行號從 0 起算，scale factor 與 add factor 均為分數字串；states[0] 是初始矩陣，操作後依序追加；每個狀態都應滿足 state = E @ initial。inverse 的消去是 [B|I]，另保存右半部 inverse。

## 算例與應核數字

1. reflection_*：B=[[2,-1],[1,2]]，J=diag(1,-1)，A=B J B^-1；主輸入 v=(1,3)，輸出 (3,-1)，垂足 (2,1)。C=B diag(2,1/2) 給相同 A。D=B[[1,1],[0,1]] 的表示 M_D=[[1,2],[0,-1]]；Gram=5[[1,1],[1,2]]，保存座標平方和與實體長度。wrong_matrix=B^-1 J B，刻意算錯順序，核它對鏡面方向的實際輸出。
2. reflection_grid*：81 個整數輸入，兩條路徑逐點完全相同；direction_* 是八個非零鏡面方向（含相反方向），精確幾何檢核。circle_* 的 361 點包含重複端點，僅這五鍵為 float 曲線。
3. example2_*：PDF13 的 A/B；M=B^-1AB，三個基底的像 AB 與增廣求解全存。input_coordinates=(1,-1,2)，input=(4,1,0)，output=(12,5,-5)。A 原非零 7 個，M 為 9 個。保存 det/trace、三階特徵多項式係數、0..6 次方與輸出。
4. example3_*：PDF14–15 的三對輸入／輸出，A=C B^-1、M=B^-1C。另直接消去 [B^T|C^T]，其右半為 A^T。
5. partial_*：n=(-1,1,1)，完整家族 A+w n^T。w 選 {-1,0,1}^3 的 27 個點；都保留前兩對輸入輸出，第三輸出隨 w 變。這 27 點是三參數家族的有限採樣。
6. dependent_*：第三輸入=b1+b2，輸出分別採 c1+c2 與 c1+c2+e3；完整增廣 RREF 與違反線性關係的殘差已存。extra_* 是 b4=b1-2b2+b3 的一致／不一致輸出。
7. rectangular_*：R^2→R^3，M=C^-1 A B，輸入／輸出基底不同；完整路徑皆存。
8. composition_*：先原鏡射，再標準 shear E=[[1,1],[0,1]]；B 座標中的矩陣乘積按同順序核。
9. fresh_00..11：維度 2/3/4 重複四次，固定 RNG seed44；每例 A、兩個可逆基底 B/D、兩向座標轉換 P、兩個表示 M_B/M_D、輸入與輸出及 invariant 全存。兩個 basis 都有完整列操作。

## 來源對照

完整原課 PDF/PPT 16/16、實質 notes 7，原片 1694.72 秒的 56 ASR 已全文讀。PDF14 與原片 1520/1528/1600 的兩處文字將第三基底誤印為 b2，正文用 b3；現行 PDF15 已改正。採用公式按原頁與精確計算，不沿 ASR 對書寫乘積順序的轉寫。

root 獨立來源：sources/notes/20261116-fortyfourth-function-coordinate2016-peer-source-preparation.json/.md；
來源數值：同 base-peer-source-calculations.json。

## 已執行 Notebook

notebooks/20261116-linear-function-coordinate2016.ipynb；唯一整本程序 58d353470ec747ce9f2f93d8971ccfdf，actual exit 0，43 格／21 code／19 PNG，0 cell errors。seed73 原輸出 experiments/output/linear-function-coordinate-2016/notebook-seed73/{results.json,arrays.npz}，395 陣列／16,432 值、35份消去255個列操作、12個新例。

custom-results.json 的 exact_arrays 與 custom-arrays.npz 保存七組自訂資料，共43陣列／170值，包含V鏡射、SCALE、COORDS3、W、BAD_SHIFT、FRESH_INDEX、CUSTOM_B/C與QUERY；自訂恢復另有1個列操作。全部主+NB+custom共833陣列／33,154值、516列操作、0訓練。

run/text 為同base-notebook-run.json、-notebook-text.json。cell24/25追加RECOVERY_STEP 0–7，列全部operations並印所選state/E；只讀已保存資料。01/03/06圖局部重繪與cell7/9 PNG、cell25文字顯示已刷新，原數值保留。顯示紀錄同base-display-refresh.json。
