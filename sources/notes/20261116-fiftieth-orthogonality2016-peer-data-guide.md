# 正交性：獨立複算入口

核心：`experiments/orthogonality2016.py`。主程式已於唯一進程 `de6f1ad7aebd4a18b8a0fcb11b254d6b` 以 seed 50 完成，actual exit_code 0。輸出位於 `experiments/output/orthogonality-2016/main/`。

## 儲存方式

`arrays.npz` 共 811 個陣列、5447 個數值。`results.json.exact_arrays` 給出各精確陣列的逐格 SymPy 字串；npz 中相同鍵是其 float64 顯示值。只有 `angle_*` 和四個 `cancellation_*` 浮點鍵列在 `float_keys`。沒有訓練。

## 固定輸入

原課 u=(2,-3,0)、v=(1,2,3)，加權係數 2、3。原課結果包括 dot=-4、uu=13、vv=14、distance²=35、sum²=19、weighted=(7,0,9)、weighted²=130、Gram determinant=166。各 pair 保存分量平方、逐項乘積、和差、長度、Gram、正規化兩向量、正規化和差平方、三角差額與反三角差額。

其餘固定 pair：orthogonal=(3,0),(0,4)；four_dimensional=(1,2,-1,0),(2,0,2,3)，weights=-2,1；same_direction=(1,2),(3,6)；opposite_direction=(1,2),(-3,-6)；zero=(0,0,0),(1,2,3)；independent_nonorthogonal=(1,0),(1,1)；orthogonal_nonzero=(1,2,2),(2,1,-2)，weights=1,-1。

平行四邊形三組：rhombus=(2,1),(1,2)，rectangle=(2,0),(0,1)，parallelogram=(3,0),(1,2)。包含頂點、兩對角線、帶符號面積，並保存完整 pair 結果。多邊形頂點排列為 0,u,u+v,v,0；第二對角線從 v 到 u，向量為 u-v。

矩形 A=[[1,2,-1],[0,3,2]]，x=(2,-1,4)，y=(3,-2)，Ax=(-4,5)、Aᵀy=(3,0,-7)，內積兩路均 -22。

scaling 使用原課 u 與 c=-3,-2,-1,0,1,2,3。rotation 使用 u=(2,1),v=(-1,3)，Q=[[3/5,-4/5],[4/5,3/5]]。orthogonal_family 的欄是三維 e1,e2，coeff=(2,-3)。

## 新案例與浮點曲線

12 組 fresh_00..11 由 Python random.Random(seed) 依核心列出的次序抽維度2/3/4/5、各分量 -5..5、alpha/beta ∈ {-3,-2,-1,1,2,3}，inputs 全寫在 results.json.pairs。先依各保存輸入獨立重算，再核對 seed 抽樣。

angle_sweep：固定兩長度 2、3，361 個角度含 0、180°。dot=6cosθ，sum_norm=sqrt(13+12cosθ)，distance=sqrt(13-12cosθ)，CS squared gap=36-dot²。unit 和差平方用 2±2cosθ。浮點平方根在 roundoff 後用 max(0,·)，其條件與界線明確保留。

cancellation_terms=[1e16,1,-1e16]；left_to_right=(a+b)+c；cancel_first=(a+c)+b；numpy_dot=np.dot(terms,ones(3))。精確總和另存 cancellation_exact_sum=1。以執行輸出為準。

## Notebook

將嵌入同一核心及繪圖函式；seed 73 唯一執行輸出預定 `experiments/output/orthogonality-2016/notebook-seed73/`。各修改參數的結果另存 custom-arrays.npz/custom-results.json，含原始控制值與精確表達式。筆記本完成後提供完整控制與圖檔索引。
