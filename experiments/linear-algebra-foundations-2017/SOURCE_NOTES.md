# 來源、頁碼與條件補充

## 課程位置

2017 Fall 課表：Introduction / Neural Network Basics，2017-09-18／09-21 的 Suggested Readings。

- 課表：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html
- outline ID：mlds2017-fall-original-syllabus-r005
- lesson ID：linear-algebra-foundations-2017

三個正式 material IDs：

| Material ID | 原始來源 | 全讀範圍 |
| --- | --- | --- |
| mlds2017-fall-linear-algebra-html | https://www.deeplearningbook.org/contents/linear_algebra.html | 原書 29–50，共 22 頁 |
| mlds2017-fall-02-linear-algebra-pdf | https://www.deeplearningbook.org/slides/02_linear_algebra.pdf | 1–23，共 23 頁 |
| mlds2017-fall-cs229-linalg-pdf | https://cs229.stanford.edu/section/cs229-linalg.pdf | 1–26，共 26 頁 |

三份文字與每頁原圖都已讀完。原書 HTML 頁碼使用實際書頁 29–50；其第一個 HTML 分頁是書頁 29。原書內容包含 PCA；23 頁投影片停在 trace 與練習提示；CS229 另有矩陣微分。

## 逐段查來源

| 主題 | Deep Learning 書頁 | Slides 頁 | CS229 頁 |
| --- | --- | --- | --- |
| 純量、向量、矩陣、tensor、索引、轉置 | 29–32 | 3–7 | 2–3、8 |
| 乘法四種讀法、廣播、結合律 | 32–33 | 8、23 | 3–7 |
| 單位、對角、反矩陣、線性方程 | 34–36、38–39 | 9–13、16 | 2、8、11–13 |
| span、獨立性、rank、range、nullspace | 35–36 | 10–13 | 11–13 |
| norms、投影、orthonormal、trace | 37–39、44–45 | 14–16、22 | 4、9–13 |
| 行列式、餘因子、adjugate | 45 | — | 14–16、25 |
| eigen、二次式、definiteness、Rayleigh | 40–42 | 17–18 | 17–20、26 |
| SVD、pseudoinverse | 42–44 | 19–21 | 13、24–25 的最小平方關聯 |
| gradient、Hessian、LS、det／logdet 微分 | — | — | 21–26 |
| PCA、固定 D 編碼、trace、top-k | 45–50 | — | 20、26 的 Rayleigh 關聯 |

每頁對應的實際 section IDs 見 `source-coverage.json`。正文以來源註腳指到官方原頁，圖說另交代圖上元素的角色。

## 讀原稿時保留的條件與修正

1. **CS229 p5 左乘索引**：A 為 m×n，x∈R^m。xᵀA 的列線性組合上限是 m，原圖中的 x_n／第 n 列應按尺寸讀為 x_m／第 m 列。
2. **CS229 p6 乘法文字**：末段 rows of A and C 應為 A and B；旁邊 A_{i,:}B 公式正確。
3. **CS229 p11 獨立性**：逐次加入向量的 span 判準需要已有集合獨立。整組定義是 Σα_i x_i=0 只有全零係數；(1,0),(2,0),(0,1) 是末項在 span 外但整組相依的例子。
4. **CS229 p13 正交補**：row space 與 nullspace 的交集為 {0}。u=Aᵀy、Av=0 給 uᵀv=yᵀAv=0，再用 rank–nullity 得維度補足。
5. **CS229 p15 行列式規則**：定義需包含對每一列的可加性。單位值、單列縮放與換列改號三條尚未唯一固定函數。Notebook 用 det(A)(1+cos²θ) 的二維例驗算。
6. **CS229 p15 有向與無向體積**：一列乘 c，det 乘 c；幾何面積／體積乘 |c|。原圖使用 row vectors，原數值矩陣恰好對稱。
7. **CS229 p18 characteristic equation**：要求非平凡 nullspace，亦即有非零本徵向量。
8. **CS229 p19 一般 eigendecomposition**：實矩陣可有複數 eigenpairs，V 可為複數；須有 n 個獨立本徵向量才可 diagonalize。
9. **CS229 p19 rank**：一般矩陣 rank 以非零 singular values 計數。N=[[0,1],[0,0]] rank=1，但兩個 eigenvalues 為 0。可對角化矩陣可使用非零 eigenvalue 計數。
10. **CS229 p19 正交本徵向量**：實對稱矩陣可選 orthonormal eigenbasis；重複本徵值空間中任選的本徵向量未必正交。
11. **Book p42 正負號與正定條件**：單位本徵向量仍有 ± 自由；重複本徵值還有基底選擇。以 eigenvalues 判定 PD／PSD 時保留實對稱前提。一般 A 的 quadratic form 使用 (A+Aᵀ)/2。
12. **Book p44、Slides p20 解的範圍**：A⁺b 是所有 least-squares minimizers 中的最小 L2 norm 解；b∈Col(A) 時殘差為零。寬矩陣也可能不相容。
13. **Slides p11–13 的 unique solution**：可逆性的等價條件是方形滿 rank／每個 b 恰有唯一解；矩形滿欄 rank 仍可能對指定 b 有唯一精確解。
14. **CS229 p22 Hessian 對稱性**：在附近二階偏導連續是充分條件。Notebook 用一個二階不連續的原點例子檢查混合偏導不同。
15. **CS229 p25 det 微分**：先固定沿第 ℓ 欄展開，C_{iℓ} 不依賴該欄元素。Gradient=adj(A)ᵀ 在 singular 也成立；改寫成 det(A)A^{-T} 時要求可逆。
16. **CS229 p25–26 logdet**：一般 det(A)>0 區域的梯度是 A^{-T}；SPD 時簡化成 A^{-1}。共享對稱 off-diagonal 參數需累加兩個矩陣位置的梯度。
17. **CS229 p26 Lagrangian**：使用完整 xᵀAx−λ(xᵀx−1)。原文省去 +λ 對 x 微分相同；對 λ 微分則需完整式還原單位限制。
18. **Book p46 PCA**：orthonormal 欄固定縮放並簡化 code；方向符號與重複本徵空間的自由仍在。
19. **Book p45–50 中心化**：原推導以穿原點線性重建為起點。本篇另推導 affine PCA 的平均移除與加回，並用平移四點比較兩個目標。Top-k 的權重上界與歸納接上 p50 的延伸練習。

## 算例與圖的來源

- 原 CS229 兩條方程、p11 三個相依欄、p14–15 面積矩陣均沿用原數值。
- 2×3／3×2 乘法、3×2 least squares、寬矩陣 min norm、rank 反例、正定條件反例、3×2 SVD、近奇異 ridge、梯度差分與四點 PCA，是本篇用來逐步說明的計算例。
- 二維 SVD 圖用旋轉 30 度、diag(3,1)、旋轉 −20 度；正文另用 3×2 數值例，兩者分別標明。
- 16 張主圖由 `make_figures.py` 讀本次計算資料產生；Notebook 的 120 點 PCA 延伸圖另由該儲存格重畫。
- 函數 f(x,y)=xy(x²−y²)/(x²+y²)、原點定 0，是本篇補充 Hessian 連續性條件的例子。
- 原頁圖、71 頁文字與取得記錄保存在課程專案的 sources／assets；此實算包的原文入口使用官方 URL。

## 數值表示

- Rank cutoff 是相對於最大 singular value；範例也列出固定閾值的數值 rank。
- PCA 回傳的方向可反號，對應 code 一起反號後重建相同。
- 本文 residual 預設 b−Ax；梯度常使用 Ax−b，兩者以明示式子對齊。
- L=½ΣE² 的 gradient 是 XᵀE；mean(E²) 的 gradient 則是 2XᵀE/(B d_out)。
- 圖的數值坐標與標籤由真實運算產生，程式並保存每步 GD 與全部矩陣結果。
