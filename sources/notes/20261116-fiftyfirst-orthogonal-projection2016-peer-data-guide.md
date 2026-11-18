# 第51批正交投影：固定主資料與獨立互審入口

- 程式：experiments/orthogonal_projection2016.py（379行）
- 固定輸出：experiments/output/orthogonal-projection-2016/main/results.json、arrays.npz、protocol.json
- 成功執行：f5f92a540f294c2bad910b08371fcea6，已親讀 exit 0。
- seed=51；30個精確案例（含12個新矩陣）；3,395陣列／184,736個保存值；3,152個精確陣列；759個列操作；17個浮點近乎平行案例。
- 所有訓練更新數為0。Notebook將另以seed73執行，固定後補入口。

## 讀取格式

results.json.exact_arrays[key] = {shape,values}，values是逐列攤平的Fraction字串。arrays.npz同key是float64顯示值。零基底保留形狀m×0，零子空間投影矩陣為m×m的0。array_schema標明每個key的shape/dtype/exact。

每個cases項目有arrays欄，對應C/v/RREF/原矩陣主元欄basis/Gram/inverse/P/係數/投影/殘差/係數null basis/正交補basis/合併基底等。row_operations中每步記elementary、state、accumulated及0起算列索引。逐步核對E乘前狀態，以及累積矩陣乘原矩陣，無須執行作者演算法。

case的particular coefficients把自由變數設0；minimum_norm_coefficients再減去其在Null(C)的正交投影。兩者都重建同一P v。正交補取Null(Bᵀ)，B為原C主元欄。Gram row operations對[BᵀB | I]完整消去。

## 精確案例

r4沿原課u1=(1,1,-1,4)、u2=(1,-1,1,2)，取v=(1,2,3,4)。
line沿原課v=(4,1)、u=(2,1)。
plane沿原課C=[[1,-2],[1,0],[0,1]],v=(1,3,4)。
plane_changed把C右乘S=[[1,2],[-1,1]]；plane_redundant加c1+c2欄。
zero_space用3×0矩陣；whole_space用I3。
three_points為(0,1),(1,2),(2,2)；constant_x的x全2、y=(1,3,5)。
rod為原5點（所有有限小數視為精確分數）；另存課件四捨五入係數。
quadratic_d0..d5共6種次數，用原5點(0,100),(1,118),(2,92),(3,48),(3.5,7)。
degree5取原自由係數為0的particular；另存p4+c∏(x-xi),c=-1/0/1這三條明確曲線及其x=4值。
multi_small為6×3設計矩陣，用a=(2,3,-1)及Cᵀe=0的已知殘差構造。
trilobite是MacLeod2005印刷46頁的20筆資料，完整表在程式與來源報告。
fresh_00..11由固定rank的I前r欄左乘五個整數列操作；部分追加冗餘欄。保存生成操作。

額外精確陣列包括line201個參數點、redundant61個係數點、oblique反例、normal投影公式、顯示係數與其殘差、插值全族。

## 浮點案例與抽樣

near_parallel使用
C=[[1,1],[0,2^-q],[0,0]],v=(1,1,1)，精確係數=(1-2^q,2^q)，精確fit=(1,1,0)。
保存每組C、Gram、rhs、SVD、QR、QR解、lstsq解及fit；normal equations只在solve實際成功時保存解，失敗時status=singular。
q=[0,10,20,24,25,26,27,30,40,48,49,50,51,52,53,54,60]。
float64 Gram的1+2^-2q從本次q27起變1；數值rank在q49仍2、q50變1；QR與精確係數轉float在q53仍重建(1,1,0)，q54丟掉係數中的常數1，fit變(0,1,0)。
保存exact coefficient的浮點誤差使用Fraction.from_float(float_value)-exact_value；不先把reference轉float。

plot samples：polynomial_sample_x361點（-.25..4.25）、6條多項式、3條插值族；unit_circle181點；plane係數31×31網格；兩個81×81係數SSE網格。按程式中的linspace與固定精確矩陣可獨立重算。

## 來源與固定結果

連桿x=2.65的精確預測7709/3800；課件顯示係數得8121/4000，分別約2.0286842105與2.03025。
三葉蟲R²=.81367239895，SSE=1228.07586114656，Cᵀe精確0。
來源讀稿與原文勘誤見同BASE-author-source-reading與-author-palass-regression4-reading。
首個尚未輸出資料的run遇1×1陣列索引取到整列，已改成[0,0]後執行目前唯一完整保存版本；失敗process43a2c233d71a4d6eb3770bd5f3192806保留在execution紀錄。
