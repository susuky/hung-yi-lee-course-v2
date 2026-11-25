# NumPy norm 參數對照

來源：https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html

本課核閱範圍：`axis`、`ord` 參數，以及矩陣與向量的 norm 對照表。

- 一維輸入搭配 `ord=2`：向量的 Euclidean norm。
- 二維輸入搭配 `ord=2`、`axis=None`：矩陣最大的 singular value，也就是 spectral norm。
- 二維輸入搭配 `ord="fro"`：每格平方後求和、開根號的 Frobenius norm。
- 把矩陣先攤成一維再計算 Euclidean norm，數值等於矩陣的 Frobenius norm。

作者 `compute_lnsr` 會先保留第零軸、把其餘軸展平，所得陣列是二維；接著呼叫 `np.linalg.norm(..., ord=2)`。因此本課將公開程式的 spectral norm 版本與把各幀特徵攤成向量的 L2 版本分開實算。
