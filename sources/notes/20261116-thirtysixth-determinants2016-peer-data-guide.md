# Determinants 2016：固定數值入口

- 主程式：experiments/determinants2016.py（299 行）。
- 固定主輸出：experiments/output/determinants-2016/main/results.json、arrays.npz。
- seed 36；原 process f37d839c59104155ae03e474f9d083a4，實際 exit 0，0.0705 秒。
- 共 16 原課／自編矩陣＋12 新種子矩陣；303 個陣列、6,186 個值、59 個精確列運算。這是數學計算，沒有訓練。

## 數值格式

results.json 的分數是字串（例如 "-7/3"）；整數索引維持整數。arrays.npz 全是可直接 allow_pickle=False 開啟的 float64 陣列，唯 rounded_float32_q* 保留 float32。精確內容以 JSON 為準，NPZ 用來畫圖。無窮 logabsdet 在 JSON 記為字串 "-inf"／"inf"，NPZ 仍為 IEEE 值。

matrices、fresh_matrices 每組保存原 A、det、完整 cofactor、adjugate、每個排列的索引／逆序數／符號／積／貢獻、每一列與每一欄的展開結果、Gaussian elimination 每步矩陣／swap 或 add 操作、pivot、rank，非奇異者另有分數 inverse。主 determinant 是逐項 cofactor recursion；Gaussian elimination 為另一個保存的算式，只有 swap 與加列，不做正規化。每次 add 只更新 pivot 欄右側並把該 pivot 欄直接設成精確0。

## 對應章節的檢查重點

1. 方向面積：polygon 是依兩個「欄」向量 u,v 排出的 0,u,u+v,v；shoelace 與 det 同符號。三角形先減基準點，平移不改面積。普通面積採絕對值。
2. 單列線性與整張縮放：row_linear_* 固定第二列；whole_matrix_scaling 第一欄 t、第二欄 det(tA)、第三欄 t²det(A)。
3. mixed_row_operations：從 [[0,2,1],[1,1,0],[2,3,4]] 出發，換列、第二列乘−3、第三列減2倍第一列、第三列加1/6倍第二列。factors_from_start 是累積 determinant 比率。
4. last_zero_diagonal：upper_zero 的最後一個零對角在第2列，依序用第3／4列清掉右側，最後第2列是零列。原 upper_zero rank 並未說成0。
5. 原課 A(c) det=-3c−9；c=-3，非零核向量(-3,-1,1)。
6. 3³展開保存全部27個選擇；6個排列候選。1..9矩陣的6項都非零但總和0；I3只有1個實際非零項。
7. sparse4 僅(3,2,1,4)與(4,3,2,1)貢獻−1／+1。sarrus4_counter 的錯誤環繞式算0、真det=-1。
8. 三對角 D0=1,D1=1,Dn=Dn−1−Dn−2；保存0..1000，D999=-1。M=[[1,-1],[1,0]]，M³=-I，M⁶=I。另三組(a,b,c)為(2,1,1),(3,2,1),(0,1,1)，用 Dn=aD(n−1)−bcD(n−2)，前8個另作分數消去。
9. 所有 A adj(A)=adj(A) A=det(A) I。rank2與rank1的3×3例保留伴隨矩陣的不同；singleton0 的 cofactor 是空矩陣det=1，勿套 n≥2 的直覺誤判。
10. 原稿C33重複錯minor，用I3作反例；C12錯負號用cycle3作反例。entry_cofactor_sensitivity 是45個單元素擾動的精確線性關係。
11. Cramer A=[[2,1,0],[1,3,1],[0,1,2]]，b=(0,-2,4)，det8；三個換欄det為8,-16,24，x=(1,-2,3)。singular_cramer 同時保存相容／矛盾b與增廣rank。
12. algorithm_counts 是本次實際呼叫次數，skip_zero=True，n1..7。dense_theoretical_costs 的四欄為n、n!、Σ(k²)乘減對數、n(n−1)/2除法數，後兩者是完整密集Gaussian計數，不是實際秒數。
13. 浮點縮放：A=2^e I，e=±10，n=1,8,32,128,512；精確det為2^(en)，精確κ₂=1。np.linalg.det/slogdet均實際執行；JSON只保留輸入的n/e與輸出，不保存巨大對角陣列。
14. rounded_input：float32 q=20,23,24,25，float64 q=50,52,53,54。intended_det=2^-q；stored_input_det 由實際輸入轉 Fraction.from_float 後精確計算。兩者分開；slogdet收到已捨入的奇異矩陣仍回0/-inf。

## Notebook

後續會用 seed73 重新執行同一套計算，並新增自訂3×3／單欄需求與方向面積練習；固定後另通知實際路徑。請核保存資料，無需重跑主程式。
