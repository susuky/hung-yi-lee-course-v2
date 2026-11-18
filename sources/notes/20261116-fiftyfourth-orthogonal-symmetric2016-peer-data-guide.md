# B54 獨立數值互審入口

- 作者程式：experiments/orthogonal_symmetric2016.py（264 行）
- 固定主輸出：experiments/output/orthogonal-symmetric-matrices-2016/main/
- 唯一主程序：cd6cf79f57f9410eac0d320738905b87，actual exit 0，6.1219 秒。
- results.json：計算定義、精確字串、列運算、GS、來源／新題與浮點摘要。
- arrays.npz：1,807 陣列／26,551 個保存值；1,713 個精確陣列另在 exact_arrays 保存有理數與根式。
- protocol.json：演算法與環境。沒有訓練。
- 34 次 RREF、197 個非恆等列運算、12 個 seed54 新例。

## 最小讀取

用 numpy.load 讀 arrays.npz；results.json["exact_arrays"][key] 是每格可用 SymPy sympify 讀取的字串矩陣。array_schema 列形狀、dtype、size 及 exact。精確陣列的 NPZ 值是浮點顯示版，精確式以 JSON 為準。

## 要核的完整鏈路

1. orthogonal_cases：原旋轉／反射／投影、兩欄單位但不正交、det=1 卻伸縮、PDF9 Q9、PDF11 Q11 與另一個有效完成、兩種乘積次序、3×2 矩形等距映射。檢查 AᵀA、AAᵀ、所有基底與兩兩和向量的長度平方及輸出。
2. spectral_cases：PDF18 的 A=[[2,-2],[-2,5]]，P=1/√5[[-1,2],[2,1]]，D=diag(6,1)；PDF19 的 3×3 對角4／非對角2；PDF24 的 [[3,-4],[-4,-3]]；歸納新例。核 monic det(tI−A)、每個特徵空間完整消去、Gram–Schmidt、PᵀP／PᵀAP、各 rank1 與按相同特徵值合併的投影，以及 -2,-1,0,1,2,5 次方（特徵值有0則省略負冪）。
3. row_operations：每筆有 input、初始0-based pivots／free_columns、所有 E、E⋯E 累積與 state、最後 RREF/null_basis。採第一個非零主元，縮放至1，消去其他所有列。
4. Gram–Schmidt 投影分母使用前面未正規化 residual 的平方長度；zero residual 省略，保存完整每一項。
5. repeated_*：在 λ=2 的二維特徵空間內，用 [[3/5,-4/5],[4/5,3/5]] 旋轉基底。單一投影改變、兩項和保持。
6. induction_*：先由 (3,4,0)、e1、e3 做 GS 得 B；BᵀAB=diag(-3,S)，S 為上述 PDF18 2×2 矩陣，仍有非零交叉項。C=P2，lift=diag(1,C)，P=B lift。
7. line_reflection0..4：θ=0,π/6,π/4,π/3,π/2；H=P diag(1,-1)Pᵀ=2uuᵀ−I、H²=I、平行／垂直分量及向量(3,4)輸出。two_reflections 為 H45 H30，對應30度旋轉。
8. fresh_cases：12 題，尺寸2/3/4循環，各 Q 是兩個整數方向產生的精確 Householder 矩陣乘積，A=QDQᵀ；保存兩個方向、兩個 H、全部精確特徵鏈。重複特徵值與零特徵值皆有。
9. nonsymmetric_*：[[1,1],[0,2]] 的非正交特徵基底，P⁻¹AP 是對角、PᵀAP 不是。
10. NumPy eigh 僅處理實對稱 A，保存升序值、欄向量、特徵殘差與正交殘差。重根的個別向量不指定唯一方向，核合併投影／殘差。
11. circle_*：361 個0至2π點，直接用保存矩陣作用。
12. rotation_*：實際 float64 Q@v 300 次，起點(3,4)。四版本為 cos/sin(π/4)、.71、.707、把.71版本每欄統一正規化。另保存理想十進制矩陣對應的精確平方倍率 5041/5000、499849/500000 的預測長度；此曲線與實際二進制運算分開。最終長度依序約 5、17.02056489037、4.77852093481、5。

來源完整閱讀報告：sources/notes/20261116-fiftyfourth-orthogonal-symmetric2016-author-source-reading.json。
原課來源 peer/source-calculations 由 root 已保存。此主程序是來源算例與新題的作者計算；請獨立核，不需重跑主程序。
