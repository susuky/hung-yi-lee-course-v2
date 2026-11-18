# 正交投影：Notebook 自訂例子互審

結果：passed。10 個自訂案例、13 組控制紀錄、808 組陣列／9844 個保存數值。逐項核對 172 個列運算，完成 6655 組比較、24587 個值。

- Each custom case independently recomputed with SymPy from the saved control inputs.
- All recorded row-operation matrices reconstructed and final RREF checked.
- Distance sweep, redundant coefficients, new rod prediction, polynomial curve, fresh-case selection and Pythagoras identity separately recomputed.
- Near-parallel exact and floating branches use analytic singular values and structured closed-form QR/normal solutions; NumPy lstsq result rerun independently.
- Every exact JSON entry and NPZ value covered; no author build rerun.

未通過項目：無。
