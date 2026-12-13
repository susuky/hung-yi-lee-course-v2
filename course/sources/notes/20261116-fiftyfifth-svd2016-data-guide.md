# SVD 計算與 Notebook 互審資料

BASE：20261116-fiftyfifth-svd2016
講義：singular-value-decomposition-2016
Windows task：0d38fd0995c84251a2830debf2cb5fc6
工作目錄：C:\Users\hpisj\learn_cs\李弘毅class

## 已完成的原始執行

| 工作 | 原始 process | 實際結果 |
|---|---|---|
| main，seed 55 | 420309fe19db420290ea026082c304a4 | exit 0；1116 arrays、372018 values、8 fresh cases |
| 24 張 main 計算圖 | d72524c2defb422d992e9e5f140cc36a | exit 0 |
| 整本 Notebook，seed 75 | 7a9403b9059d4f54adec54077a216168 | exit 0；47 cells、23 code、23 executed、21 PNG、0 errors |
| Notebook 原結果的最終觀察 | d2ec3cff362f4b4dac4d50506a8f03e4（job） | 已讀回原 process 的 completed / exit 0 |

沿用已保存的 main 與 Notebook 資料。需要獨立計算時，另存 peer 路徑。

## 檔案

- 核心：experiments/svd2016.py
- 繪圖：experiments/svd2016_figures.py
- main：experiments/output/singular-value-decomposition-2016/main/arrays.npz、results.json
- main 圖：assets/figures/singular-value-decomposition-2016/01-… 至 24-…；manifest.json 列出順序、圖說、尺寸。
- Notebook：notebooks/20261116-svd2016.ipynb
- Notebook 固定與 fresh 資料：experiments/output/singular-value-decomposition-2016/notebook-seed75/arrays.npz、results.json
- Notebook 控制資料：同目錄 custom-arrays.npz、custom-results.json
- Notebook 執行記錄：sources/notes/20261116-fiftyfifth-svd2016-notebook-run.json
- Notebook 文字輸出：同 BASE-notebook-text.json
- Notebook 圖：同 BASE-notebook-images/；run.json 的 images 列出 21 張的實際路徑與 cell index。
- Notebook 產生稿：.qa/20261116-fiftyfifth-svd2016-notebook-spec.json、-notebook-create.py
- 原來源精算：sources/notes/20261116-fiftyfifth-svd2016-peer-source-calculations.json/.md
- 原始幀：同 BASE-source-assets.json，20 張，最後依 rank 排列。
- 作者已逐張原尺寸通過 20 張原幀、24 張 main 圖與 21 張 Notebook 圖。圖 14 / 19 的字色與標註修正、圖 21 的對數刻度修正均已完成；對應 Notebook cell 25 / 35 / 39 已局部刷新。原 main、seed75 基礎資料與 custom 數值資料保持既有版本。

## 保存格式

results.json 的 cases 為 [{name,kind,parameters,exact}]。exact_arrays 的每個 key 有 shape 與二維字串 values，可用 SymPy 獨立讀取。float_keys 為浮點陣列名稱。所有陣列均在 arrays.npz，key 形式為 case_name + "_" + variable。

固定精算 9 組：main、wide、square_zero、nilpotent、negative、repeated、zero、rankone、image。浮點組：geometry、triplets、projection、repeat_rot、storage、bigimage、cloud_centered、cloud_raw、ls、ill_full、ill_truncated、fresh1–fresh8。

通用 SVD 資料含 A、U、Sigma、V、Vh、s、Gram、left_Gram、UtU、VtV、reconstructed、rank、Ar、residual、energy、error2、retained2、errors2、tail2、part_inner、Z、Ur、Vr、P_selected、Pcol、pseudoinverse、left_projection、right_projection、compact_U、compact_Sigma、compact_Vh、part_1…part_p、rank_0…rank_p。analyze 額外有 r、cutoff、storage、relative_errors。精算 scalar 可能 shape (1,1)，浮點 scalar 為 shape (1,)；比較時保留原 shape。

精算零矩陣的 compact 三因子 shape 是 (3,0)、(0,0)、(0,2)。數值 rank 使用相對門檻 relative_cutoff*s[0]。重建分量仍保存所有 p=min(m,n) 個原始數值奇異值。

custom-results.json 有 controls 字典。每組記下 kind、parameters、array_keys；custom 數值共 1096 arrays、497824 values。remember 依該 control 先前的 array_keys 精確移除自身資料，再保存新值。其他 control 的 key 不會受前綴相同影響。組合控制使用 bundle 子前綴，如 ties_rotated_*、ties_first_*。

## Notebook 控制與圖

cell 為從 0 起算的原始 index。cell 1 是路徑與 import，cell 3 嵌入 CORE_SOURCE / FIGURE_SOURCE、載入 BASE_ARRAYS，並定義 remember / show。整本執行已完成；局部互審可用既有 BASE_ARRAYS，另設 OUT 為 peer 目錄，執行必要控制格。

| 控制 | cell | 參數 | 圖 |
|---|---:|---|---:|
| factors | 5 | A，可改非空矩陣形狀 | 1 |
| geometry | 7 | sigma1、sigma2、input_angle、output_angle | 2 |
| gram | 9 | A，3×2 | 3 |
| parts | 11 | A，3×2 | 5 |
| triplets | 13 | A、permutation（0 起算）、signs（±1） | 6 |
| shapes | 15 | A、relative_cutoff | 7 |
| truncation | 17 | A、r | 10 |
| energy | 19 | A | 11 |
| ties | 21 | angle、scale；rotated / first | 12 |
| gray_reconstruction | 23 | 四個遞減非負 s；Hadamard H | 13 |
| gray_parts | 25 | 四個遞減非負 s，可全零 | 14 |
| gray_energy | 27 | 四個遞減非負 s，至少一項正 | 15 |
| image_reconstruction | 29 | height、width、seed、noise | 16 |
| image_residual | 31 | height、width、seed、noise、r | 17 |
| image_spectrum | 33 | height、width、seed、noise、target_relative_error | 18 |
| storage | 35 | height、width、ranks | 19 |
| reduction | 37 | seed、count、center；保留 2 項 | 20 |
| centering | 39 | seed、count、offset；centered / raw | 21 |
| least_squares | 41 | A、b、relative_cutoff | 22 |
| small_sigma | 43 | epsilon、keep、relative_cutoff、b；full / truncated | 23 |
| wide_rank_one | 45 | 二維 left、三維 right，兩者非零 | 24 |

main 合成灰階為 48×64、seed 55；Notebook 基礎資料為 48×64、seed 75；Notebook 影像控制預設 36×48、seed 75。各組 seed / 大小以保存的 parameters 為準。data_cloud 每欄為資料點，reduction 先選擇置中，再回傳 mean、coordinates、reconstruction、data_residual。

## 可直接獨立核對的精算

A=[[1,-2],[1,0],[0,1]]，AᵀA=[[2,-2],[-2,5]]，奇異值 sqrt(6)、1。
v1=(1,-2)/sqrt(5)，v2=(2,1)/sqrt(5)。
u1=(5,1,-2)/sqrt(30)，u2=(0,2,1)/sqrt(5)，u3=(1,-1,2)/sqrt(6)。
A1=(1/5)[[5,-10],[1,-2],[-2,4]]。
A-A1=(1/5)[[0,0],[4,2],[2,1]]。
總能量 7、留 6、誤差平方 1。
A+=(1/6)[[1,5,2],[-2,2,2]]。
b=(1,3,4) 得 x=(4,2)、Ax=(0,4,2)、殘差=(1,-1,2)。

4×4 合成灰階：
[[180,100,140,60],[100,180,60,140],[140,60,180,100],[60,140,100,180]]
H=(1/2)[[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]。
A=H diag(480,160,80,0) Hᵀ。
總能量 262400；r=0…4 的誤差平方為 262400、32000、6400、0、0；留一、二項的保留比例是 36/41、40/41。
第一項每格 120；第二項正負 40；第三項正負 20。

獨立互審重點：重建、正交性、各 rank 尾端平方和、外積 Frobenius 內積、兩側投影、偽逆與最小平方；重複奇異值可換正交基底，成對改號後的矩陣應相同。局部控制請涵蓋矩陣形狀改動、rank 0 / 全 rank、零矩陣、重複奇異值、灰階全零、置中開關、小奇異值門檻與控制格重跑的資料範圍。

## 作者交接

完整稿：sources/notes/20261116-fiftyfifth-svd2016-lesson.json。54 主節、6 練習群、20 原始幀、24 計算圖、24 MC、36 展開解答。公式渲染 691 式，0 errors / 0 warnings；結構 QA passed，原 process 0c2e58a7b516464fb7d8f99469e12509 actual exit 0。圖 14/19 局部刷新原 process 6729f8fe4a3c4e7dacb2262224343c97 actual 0；圖 21 原 f02fb4f3f4a34e8d807f933c9269409e actual 0。Notebook cell 39 最終圖為 cell-039-01.png；run.json 已同步。

55 peer 變參數補正：圖 18 左側對數刻度改為一般數值標籤，主圖 18 與 Notebook cell 33 局部刷新；原 process 4882f175c6f94a79b9a578c12927b614 actual exit 0。作者 fresh native 通過兩張輸出；NB 最終圖為 cell-033-02.png。數值沿用既有 main、seed75 與 custom。

互審收尾：圖 23／cell43 的兩欄小標已涵蓋 cutoff 與 keep=0；原 29b3df98f3324411ae8d1ca049594a44 actual0，作者與 peer fresh native 通過。NB 最終圖 cell-043-01.png。cell20/21/32/40 邊界文案修正原 04230c6faf884132a0140a22f7a4e2b4 actual0。完整 peer canonical 已保存，無未解 finding。
