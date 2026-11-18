# RREF 2016 獨立數值入口

- 主程式：experiments/rref_structure2016.py
- 固定主結果：experiments/output/rref-structure-2016/results.json 與 arrays.npz
- 主程式已觀察 exit 0；seed 31，31 個矩陣、425 個 NPZ 陣列／20,239 個值。
- JSON 保存每個數的 Fraction 字串、每步列運算與左乘矩陣 E；NPZ 是 float64 顯示副本。資料不含訓練。
- Notebook 之後使用 seed 73 重算並另存 notebook-seed73；固定後另通知。

## 基本操作

rref(a) 用分數逐欄尋找第一個非零位置，交換、除主元、對其餘每列消去；同步對單位矩陣操作，回傳 R、E、pivot 與逐步紀錄。nullspace(a) 依每個 free variable 設成 1，建立標準自由參數基底。solve(a,b) 對增廣矩陣完整 RREF，以兩個 rank 判有解；若有解，free variables 設 0 取得 particular。

analyze 保存 A、R、E、C（原矩陣主元欄）、H（R 的非零列）、N（右 null basis）、L（左 null basis）、C H、逐步紀錄。每項陣列 NPZ key 是 case_name + "_" + 欄位名。JSON matrices 裡有同名精確資料。

## 必核內容

1. main 是課堂 4×6 全部普通欄矩陣，主元欄 1、3、4；C H 完全重建。N 有 3 欄，L=(3,-2,-1,1)^T。和前一課將第 6 欄當 b 的五未知數問題分開。
2. intuition 四組為原矩陣、換第1/3列、第1列乘2、第3列減第1列，皆保留 a1+a2=a3。T 與 relation 另存。
3. column_subsets 列出全部 64 個欄子集，三欄組合中 14 組 rank3。prefix_ranks 為0,1,1,2,3,3,3。null_samples 為125組整數自由參數。
4. relation_plane A=[[1,2],[2,4]]。原 row 關係(-2,1)在R使用同係數不再歸零；E^T把R的左null vector拉回A的左null vector。column line改方向，row line保留。
5. five_variable_coeff 是 main 前5欄。source RHS=(2,6,3,9)^T，變成(-5,-3,2,0)^T。漏轉換RHS時無解。自設錯符號反例將第二項由−3改為+3，另存 wrong_rhs_particular／original_residual；slide7_wrong_rhs 為既有資料欄名。
6. slide26_printed_coeff 依現行PDF/PPT p26把a15改5：rank4、nullity1；增廣RREF與解(-5-2s,s,-3,2,0)保存。原片2400/2475秒矩陣仍1但上方方程寫5。舊解取x5=1，對新版只在第一條方程有殘差4；新舊皆算，勿把兩版混成rank3。
7. source_span 第4向量依p33原生圖為(1,-2,1)，前三個是(1,0,0),(1,1,0),(1,1,1)。
8. 七種形狀對375個整數目標枚舉。square25/25；tall full-column 19/125；wide full-row25/25；wide leading-zero25/25；tall rank1 1/125；wide rank1 3/25；zero1/25。有限格點比例只用來讀這個網格。
9. wide right inverse（選free=0）與tall left inverse明列；乘積分別I2，反向乘積為投影，未稱對稱或正交。
10. sensor是24×32精確rank3，三個時間模式×32係數。C/H保存168個scalar entries、原768個；主課4×6例卻需30>24，這個差異保留。只改第10列第18欄+1，rank升4。獨立重算不需任何訓練。
11. fresh1–fresh12 由已知RREF經6次可逆列加法生成；每組保存b、particular、25個free-parameter位置及全部輸出。

## 來源口徑

reading-progress.json 已列136主ASR＋41補段、36PDF、36PPT／10notes、全部36PDF原生閱讀。
PDF p7、PPT7及原片均為−3；前次將PDF記為+3是判讀紀錄錯誤，已由原頁重新確認。
PDF p27有紅叉：零row是老師刻意問的判斷題；右下Free Equations依口述應是Free Variables。
p13的row/column關係：same column relations、same row space；column span與row relations可能變動。Full-row-rank時兩個column space皆R^m。
p30是一般矛盾列示意，完整RREF的d會是1且該主元上方全0。

所有主數據已固定；作者後續只畫圖、撰文、執行seed73 Notebook。
