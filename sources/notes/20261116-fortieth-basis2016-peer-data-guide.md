# Basis 2016：固定數值互審入口

- 主程式：`experiments/basis2016.py`
- 主資料：`experiments/output/basis-dimension-2016/results.json` 與 `arrays.npz`
- 主 seed：11；12 個 fresh systems。
- 原程序 c9600494655e486c8bceb6afe67f0933 已觀察 completed／exit 0。
- 共 472 個 NPZ 陣列、6,301 個保存數值。主代數使用 Fraction；浮點分支另外明列 float64。
- 不需重跑主流程。直接讀固定資料，另寫獨立算法即可。

## 讀取
```python
import json
import numpy as np
from pathlib import Path
from fractions import Fraction
out = Path("experiments/output/basis-dimension-2016")
r = json.loads((out/"results.json").read_text(encoding="utf-8"))
z = np.load(out/"arrays.npz")
q = lambda name: np.array([[Fraction(v) for v in row]
                           for row in r["exact_arrays"][name]], dtype=object)
print(r["array_count"], r["array_values"], z.files[:12])
```

所有矩陣的精確分數文字保存在 results.exact_arrays；NPZ 為對應數值。空矩陣的維度依 NPZ shape 或來源的 shape 記錄判定。儲存下標、候選欄序與主元均為零起算，正文顯示一開始。

## 主例及可獨立核對的不變量

1. r2_0 至 r2_3：四組二維基底、共同目標 (3,1)，座標依序 (3,1)、(2,1)、(3/5,-4/5)、(5,-2)。det 與 cond_2 在 r2。
2. source_A 為課堂 4×6 的 −6 版本；source_A_plus6 只改第四列第二欄成 +6。rank 分別 3/4，主元 1/3/4 與 1/2/3/4。source_normal=(3,-2,-1,1)，相乘分別全零與第二項 12。
3. correct/plus6_subset_table：64 個欄子集逐一列 mask、count、rank、independent、generates、basis；全部基底分別 14 組與 9 組。欄名以程式 save 呼叫附近為準。
4. reductions：從六欄出發，逆序刪除得到 a1/a3/a4，正序刪除得到 a4/a5/a6。每次嘗試記 trial_rank，rank 維持 3 才刪除。reduction_*_coordinates 應重建原 A。
5. extensions：分別從空集、a2、(a5,a6) 開始，只在 rank 增加時加入欄。最後 basis_indices 分別 [0,2,3]、[1,2,3]、[4,5,0]；保留每個試探的 rank_before/trial_rank/accepted。
6. proof_H 為原 A 的 1/3/4 欄；proof_C=[[1,0,1],[1,1,0],[0,1,1]]，proof_B=HC。驗 C 的逆、目標的兩組座標與四個向量的非零依賴關係。
7. hyperplane_H 與 plane_H/plane_C：逐欄符合原方程、rank 3/2/2。plane_grid_points 是 25 個參數位置。redundant_parameterization 用三欄表示二維平面；redundant_family_* 的七組係數應給相同輸出。
8. page22_B/H：v1+v2+v4=0，三欄獨立，target=(1,1,4,-2)，在 B 下座標為 (2,-1,3)。
9. page23_A/B：rank A=rank B=rank[A B]=3。page23_B_in_A、page23_A_in_B 可雙向重建。page23_outside_candidate 仍三欄獨立，但一欄移出原 V；normal=(-2,1,-3,2) 的殘差清楚揭露。
10. basis_checks：包含、獨立、生成三條件各自記錄，含 empty basis 與 singleton zero 的零空間慣例。用 rank(H)、rank(C)、rank[H C] 核判定。
11. floating_coordinates：Bε=[[1,1],[0,ε]]，ε=2^{-q}，共同目標 (1,1)。精確座標 (1-2^q,2^q)，精確 rank 一直為2。NumPy 預設 matrix_rank 從保存的 q=52 起判1；q=54、60 的 float64 座標相消後重建成 (0,1)，殘差2-norm=1。q=52/53仍可重建(1,1)。以實際 NumPy 2.5.4 及保存 SVD threshold 判讀。
12. fresh_cases：12 個新矩陣，先由全欄 rank 的 [I;random] 做可逆整數列變換，再混入冗餘欄及換欄序。驗每個 RREF、nullspace、基底、五個 target、精確座標、reduction/extension traces。

## 列運算
results.row_operations 每項有來源、保存陣列名與 operation；type 為 swap / scale / add，使用精確 factor 字串。source_A、plus6、page22/23 與 fresh_* 保存逐步矩陣，可用 elementary matrix 或獨立消去核。

## Notebook
後續將用 seed73 呼叫同一實算函式到 notebook-seed73，另保存自訂候選集、座標與重新生成題目。完成實際執行後才加入互審清單。

## 來源口徑
PDF9／PPT9／影片816秒上方集合的 +6 與下方矩陣的 −6 是實際版本差異。正文主線跟下方 A、RREF、課堂三向量答案；+6 另外分析會得到 rank4。PPT21 notes 包含方向 S⊇B 應為 S⊆B。其餘原片動畫進度沿 peer-source-preparation 與作者 native 清單核對。
