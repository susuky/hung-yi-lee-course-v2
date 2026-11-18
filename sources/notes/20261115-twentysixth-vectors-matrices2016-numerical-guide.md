# 向量與矩陣 2016：獨立數值互審入口

## 檔案與運算

主程式：experiments/vectors_matrices2016.py  
輸出目錄：experiments/output/vectors-matrices-products-2016/  
Notebook：notebooks/20261115-vectors-matrices2016.ipynb

主結果是 results.json、calculations.npz；Notebook 另外保存 notebook-seed73.json 與 notebook-seed73.npz。全部為 float64。這篇使用矩陣乘法、最小平方解與線性求解，沒有梯度訓練。

A=[[1,4],[-3,2]]，x=(-2,.5)，Ax=(0,7)。U、V 是原片 3×2 加減例子；U−V 的第二列第二欄為 +5。Aprime、Adouble 是 3×2、4×2 長方形例子。

## 主檔保存格式

calculations.npz 保留：

- A、x、b、U、V、D、B、w、u、Aprime、Adouble。
- grid：2×6561，由 [-2,2] 的 81×81 方格組成；true_grid_outputs=A@grid。
- 每種設計的 NAME_P、NAME_Y、NAME_fit、NAME_grid_error。五種 NAME 為 basis、diagonal_independent、same_direction、near_parallel_0.01、zero_only。
- deltas：1、.1、.01、.001、1e−4、1e−5、1e−6；deterministic_noise_estimates 為 7×2×2。
- measurement_noise：500×2×2，seed2016，獨立 N(0,.001²)，七種設計共用此陣列。
- random_NAME_estimates：500×2×2；random_NAME_errors：500。NAME 為 basis、diagonal_unit、parallel_1.0、parallel_0.1、parallel_0.01、parallel_0.001、parallel_0.0001。

五組精確量測先算 Y=A@P，再算 Y@pinv(P)。同方向 P 的四欄為 w、2w、−w、3w，w=(1,1)。最小元素平方和的解是 [[2.5,2.5],[-.5,-.5]]；矩陣誤差 √17，對 u=(1,−1) 的輸出誤差 √34。兩欄之和固定時，用 p²+q²=(p+q)²/2+(p−q)²/2 可直接獨立導出。

同方向組的最大探測殘差 3.552713678800501e−15，矩陣誤差 4.123105625617661；方格平均輸出誤差平方 23.233333333333338。全零設計的解為零矩陣，誤差 √30。

## 決定性噪聲

P=[[1,1],[1,1+δ]]；E=[[0,ε],[0,0]]，ε=1e−4。以 solve(P.T,(A@P+E).T).T 取得估計矩陣。

解析上 Â−A=[[-ε/δ,ε/δ],[0,0]]，Frobenius 誤差 √2|ε/δ|；對 u=(1,−1) 第一輸出的誤差為 −2ε/δ。δ=1e−6 時，float64 的 1+δ 相減使係數與十進位理論值出現約 7.99e−9 差距，矩陣誤差範數差約 1.13e−8。已保存實際值，原結果保留。

## 500×7 次隨機重建

每個設計使用相同的 measurement_noise；每次解 Y=A@P+E。basis 是 I；diagonal_unit=[[1,1],[1,−1]]/√2；其餘為前述近乎平行 P。

主結果中位數：

| 設計 | Frobenius 誤差中位數 |
|---|---:|
| basis | 0.001837012945318927 |
| diagonal_unit | 0.001837012945318777 |
| parallel_0.01 | 0.23257781171938985 |
| parallel_0.0001 | 23.218942890793848 |

第 10–90 百分位表示 500 組量測噪聲造成的誤差分布。七種設計共重建 3,500 次。固定的是輸出噪聲尺度，探測向量長度按照各設計。

## Notebook 的新種子

Notebook 35 格／17 code 已完整執行。另用 seed73 產生 300×2×2 的 noise；以七種設計共做 2,100 次重建。

notebook-seed73.npz：
- noise、deltas、noise_estimates。
- estimates_basis、estimates_rotated、estimates_delta=1.0 等七組，每組 300×2×2。
- 對應 errors_* 每組 300。

新種子的 basis 中位數 0.001818799436；δ=.0001 中位數 23.9481565488。Notebook 也逐項驗算矩陣運算、100 組不同尺寸的線性式、標準向量取欄與 F(x)=Ax+d 的三次探測。

## 建議核算順序

1. 直接重算原片逐格例子與橫列／直欄兩種乘法。
2. 用解析式重建同方向與兩個斜方向案例，核五種設計的所有方格誤差。
3. 用顯式 2×2 逆矩陣或逐列消去法核每一個保存的噪聲重建與分位數。
4. 核 Notebook 新種子的相同量測規格、對應數字與 36 題手算解答。
5. 原稿差異見 reading-progress；全部採用圖見 native-review。

主數值及 Notebook 輸出固定，互審直接讀保存檔即可。
