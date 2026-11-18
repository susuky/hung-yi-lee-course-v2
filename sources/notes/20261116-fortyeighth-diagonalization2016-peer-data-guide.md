# 對角化 2016：獨立數值互審入口

- BASE: 20261116-fortyeighth-diagonalization2016
- lesson_id: diagonalization-2016
- 主程式: experiments/diagonalization2016.py
- 固定輸出: experiments/output/diagonalization-2016/main/{results.json,arrays.npz,protocol.json}
- 唯一主執行: 70f3824dd1834a339a89a4801b2ce998，已觀察 completed / actual exit_code 0。
- seed 48；787 陣列／24,226 保存值；763 精確陣列、24 個標記 float64 的計算陣列；69 份消去、365 次列運算、12 個 seed-specific 相似變換案例；0 訓練。

## 保存格式

results.json.exact_arrays 包含每個精確陣列的全部 Fraction 字串；array_shapes 記錄 NPZ shape。arrays.npz 是精確資料的 float64 作圖副本，加上 array_roles="float64" 的近乎相依基底運算結果。精確資料必須先按字串重建，不以 NPZ 作精確來源。

traces 的每份紀錄列出零起算的 pivot 與 operations。陣列 <trace>_input、_states、_E_states、_rref、_E 保存原矩陣、每次列操作後的矩陣及累積左乘 E。kind 為 swap／scale／add；target/source 均零起算，factor 是分數字串。包含 shifted nullspace、合併特徵空間基底及增廣矩陣求逆。全部 69 份都可重播。

characteristic polynomial 一律採 det(t I-A)，係數由最高次至常數；原課部分頁面採 det(A-t I)，相差 (-1)^n。diagnostics 的 split_over_Q 與 diagonalizable_over_Q 明確限定有理數；rotation_90 另以精確實部／虛部展示複數對角化。

## 主線與鍵名前綴

1. source_M、source_N、source_T、speyer_S、identity_2、jordan_1、rotation_90：矩陣、charpoly、每個已知根的 shifted RREF、null basis、合併基底秩。roots 中 algebraic_multiplicity 可對 charpoly 獨立確認。
2. M_P／M_D／M_P_inverse／M_AP／M_PD：原課三階 M 的指定 P；M_input=(2,3,1)，座標 (2,2,1)，輸出 (-2,5,7)。自動 nullspace 的基底可和指定 P 差非零倍數。
3. permutation_0..5、scaled_basis、same_eigenspace_basis、mixed_eigenvalue_basis：六種欄排序、縮放、同一重根空間內換基底，以及跨不同 λ 混合。最後一組表示矩陣仍正確，但不再為對角矩陣。mismatched_* 故意只改 D 排序。
4. projector_3／projector_minus1、M_powers_*、M_power_*：原 M 的兩個投影及 k=0..10 的直接冪次與閉式。jordan_1_powers／_power_formula 保存 (I+N)^k=I+kN。
5. T_Q、T_D、T_Q_inverse、T_powers_direct／closed：Study／FB 欄機率矩陣，k=0..80。T_initial_distributions 是 11 個初始分布；T_trajectories shape (11,81,2,1)，T_total_variation shape (11,81)，最後一組由全 Study 出發，首次嚴格低於 0.01 在第 23 步。T_nonunit_* 保留總量 5 的線性延伸。
6. markov_course／slow／oscillating／one_step／absorbing_study／identity／swap：alpha=Study→FB、beta=FB→Study；第二特徵值 1-alpha-beta。每組 k=0..40。identity 無唯一平穩分布，因此沒有 _stationary；swap 有唯一平穩分布但從全 Study 起點每步交替，converges flag 為 false。
7. speyer_*：PPT notes 所引 David E Speyer (2011) 正值雙隨機矩陣。S²=ones/3、N=S-ones/3 且 N²=0；w=(0,1,-1)，Sw 非零、S²w=0。chain_basis=[ones,Sw,w]，其表示矩陣含 λ=0 的二階鏈；15 個機率格點在第二步完全相同。來源 https://mathoverflow.net/questions/51887/non-diagonalizable-doubly-stochastic-matrices 。
8. complex_rotation_*_real／imag：90°旋轉之複數 P、D、P^-1 與重建的實虛部，所有值皆 0、±1、±1/2，精確可表示。
9. near_q4/12/24/40/52/54：A=[[1,1],[0,1+epsilon]]，epsilon=2^-q；P=[[1,1],[0,epsilon]]。同時保存理想 Fraction A 與實際 float64 輸入轉回的 stored_A_exact。k=10/100 保存理想精確冪次、存入後精確冪次、直接 float matrix_power、P D^k P^-1 路徑。q54 的存入後矩陣成為 Jordan，請分別核輸入捨入與運算路徑。
10. fresh_00..11：n=2/3/4，四組 distinct／repeated／defective／includes_zero。由 seed 48 生成整數可逆 H，保存 generator row additions、H/H^-1、J、A=H J H^-1、所有根空間及 k=0..5 冪次。標量矩陣等例子即使換 H，A 也可保持相同，這是設計的一部分。

## 互審範圍

請以獨立精確消去或符號代數核全部 Fraction 陣列／消去／對角化與冪次；float64 陣列核實際輸入與兩條計算順序，保留真實捨入差。請勿 import 作者演算法或重跑作者主流程。Notebook 將以 seed 73 在獨立目錄執行一次並增加可改參數的自訂例，完成後另行通知。
