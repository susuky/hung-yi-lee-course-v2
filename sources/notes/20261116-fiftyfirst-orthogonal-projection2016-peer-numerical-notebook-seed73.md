# 正交投影：獨立數值互審（notebook-seed73）

結果：passed。

30 個案例、3482 組陣列、185680 個保存數值；3239 組精確有理數、243 組浮點陣列。逐項重算 788 個列運算；完成 28080 組比較、359833 個值。

## 核對方式

- Independent SymPy RREF, null spaces, inverse and constrained minimum-norm solve from source inputs.
- Reconstructed every elementary matrix from its row-operation label; accumulated states and final RREF checked.
- Exact JSON rational values and corresponding saved float64 NPZ entries both checked.
- Fresh cases use stored inputs; generation row operations and prescribed ranks independently checked.
- Near-parallel singular values use 90-digit analytic formula; QR and normal solutions use structured closed form.
- Named NumPy lstsq output independently rerun on its saved input; rank, rounded coefficient errors and fitted errors separately checked.
- All plot coordinate arrays independently regenerated; no author module imported or author build rerun.

## 近平行欄位

q = 27 起，保存的 float64 Gram 矩陣變成奇異；q = 50 起，預設數值秩降為 1；q = 54 起，精確係數轉為 float64 時第一個係數差了 -1，重建第一座標變成 0。這些分支均由精確公式與保存陣列核對。

## 未通過項目

無。
