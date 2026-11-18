# Coordinate System2016 固定資料入口

- Lesson: coordinate-system-2016
- BASE: 20261116-fortysecond-coordinate2016
- 程式：experiments/coordinate_system2016.py
- 主輸出：experiments/output/coordinate-system-2016/main/{results.json,arrays.npz,protocol.json}
- 主種子42，原 process 234e6b8daf1b47278c2273bbf0f3d79b 已親讀 actual exit 0。
- 共314陣列、9,976保存值；299陣列另有精確符號文字；12個新案例、106次列運算；0訓練更新。
- 第一次啟動在任何計算前遇到括號SyntaxError；修正後上述唯一完整流程已成功，主輸出固定。

## 保存格式

results.json.exact_arrays[key] 是二維字串列表，整數、分數、sqrt(2)、sqrt(3)等都保留；可用獨立SymPy解析。arrays.npz同key是供圖表使用的float64副本。
results.json.array_schema[key] 列shape/dtype/exact/description。15個浮點取樣陣列沒有exact_arrays，從保存的角度／參數和已存精確矩陣重算即可。
全部採column-vector convention：B各欄是依序排列的物理基底，v=B cB；P_target_from_source=target^-1 source。

## 原課各組

1. lecture_B2=[[1,-1],[1,1]]；lecture_v84=(8,4)，座標(6,-2)。
2. lecture_skew_S=[[2,0],[1/2,1/2]]；same tuple(2,3)在標準座標的點(2,3)，經S重建的點(4,5/2)。
3. appendix_H=[[1,1],[0,1]]；點(2,1)對應(1,1)。
4. ordered_* 把B2兩欄交換，同時把座標兩分量交換，重建v不變。
5. metric_*：c=(2,3)、d=(-1,2)，G=S.T*S。metric_table的三列為c長度平方、d長度平方、內積；三欄為座標本身Euclidean值、物理值、Gram計算。這組只檢查內積定義，不做最佳化。
6. lecture_B3=[[1,1,1],[1,-1,2],[1,1,2]]。c=(3,6,-2)→(7,-7,5)；目標(1,-4,4)→座標(-6,4,3)。
7. inverse_trace：初始3×7=[B3 | I3 | target]，只在前3欄選pivot。JSON每步存operation(0起算index)、elementary、state、accumulated。每步state=elementary@前state，P為依序左乘累積；最終[I3 | B3^-1 | coordinates]。同時存每步state與elementary的NPZ。
8. dependent_C=[[1,4,7],[2,5,8],[3,6,9]]，rank2，z=(1,-2,1)，c0=(3,6,-2)。t=-3..3七欄coefficients=c0+t*z，outputs全為(13,20,27)。
9. plane_K=C前兩欄，座標(5,2)。J=[[1,1],[0,1]]，plane_L=K*J，L座標(3,2)。outside=u+z，z.T*outside=6，rank[K|outside]=3。保留原C三係數非唯一與平面兩座標唯一的區分。

## 轉換、曲線

transition_*保存S^-1B、H^-1S、H^-1B及其composition、inverse、v84的座標；wrong_order=B*S^-1，另外保存錯誤結果與其實際重建的world。grid_cB是[-2..2]^2共25欄，所有world及S/H座標全存。
direction_*採同一輸入(8,4)，分別實算Bv與B^-1v。
linearity_*保存2x-3y兩條運算路徑。

Ellipse：
R45=[[sqrt(2)/2,-sqrt(2)/2],[sqrt(2)/2,sqrt(2)/2]]。
D=diag(1/9,1/4)，Q=R45 D R45.T，原座標式13x²-10xy+13y²=72。
wrong_direction_Q=R45.T D R45；cardinal四點的correct/wrong方程值都有保存。
theta=linspace(0,2pi,361)；local=(3cosθ,2sinθ)，world=R45 local；recovered=R45.T world。保存正確及錯式的逐點值。

Hyperbola：
Qh=[[-sqrt(3),1],[1,sqrt(3)]]。
R30.T Qh R30=[[0,2],[2,0]]，故XY=3。
R75.T Qh R75=diag(2,-2)，故U²-V²=6。
hyperbola_substitution_coefficients的三列為原式三項，三欄依序X²,XY,Y²；加總應(0,4,0)。
四個exact local點(1,3),(3,1),(-1,-3),(-3,-1)及world/principal座標都有保存。
浮點t為負分支-geomspace(10,.3,180)與正分支geomspace(.3,10,180)，local=(t,3/t)。360點的原式及主軸式應接近12。

angle_sweep_degrees為0..90共181點；兩組angle_coefficients每列=(q11,2q12,q22)，Qnew=Rθ.T Qworld Rθ。ellipse在45°消去xy；hyperbola在30°消去平方項、75°消去交叉項。

## 十二個新例

fresh_00..11，dimension依序[2,3,4]重複4次。rng=default_rng(seed)，B/D/F各自抽entries -3..3的可逆整數矩陣，cB抽-4..4。
每組保存B/D/F、cB/world/cD/cF、P_D_from_B/P_F_from_D/P_F_from_B、composition、roundtrip_B、B_Gram、rref_augmented、elimination_E、physical_and_Gram_norm2。
results.fresh_cases包含原增廣矩陣、每步精確elementary/state/accumulated及行列式。106次列運算是原B3求逆與12fresh合計，無重訓。

## 浮點取樣實際誤差

- ellipse361點原式最大殘差6.661338147750939e-16，roundtrip8.881784197001252e-16。
- hyperbola360點原式最大殘差4.263256414560601e-14，主軸式5.684341886080802e-14。
- 所有來源係數／矩陣等式與新整數例採精確運算，浮點數據只供幾何取樣。

Notebook尚未執行；會另以seed73完整實算及自訂例保存，完成後補入口。原主資料不再改。
