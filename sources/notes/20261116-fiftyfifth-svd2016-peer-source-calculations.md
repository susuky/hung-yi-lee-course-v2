# SVD來源精算

64組、239個比較值全部通過。

原課沒有固定數字矩陣；這份紀錄從前一篇的3×2投影矩陣另寫SVD算例，並包含重複奇異值、零矩陣、非對角化矩陣、灰階矩陣與最小平方的完整精算。

For m-by-n real A, full U is m-by-m, Sigma is m-by-n and V is n-by-n. The recording briefly says m-by-n for U near59seconds; the displayed slide is correct.

Construct V from an orthonormal eigenbasis of A-transpose A. Nonnegative eigenvalues are squared singular values. For each positive sigma, define u_i=A v_i/sigma_i; their inner products give orthonormality, then extend them to a full basis. Zero singular values never require division.

Rank equals the number of positive singular values because multiplying by invertible U and V-transpose preserves rank. Simultaneous permutation or sign changes of paired singular vectors preserve the product.

Sort singular values descending. For rank at most r, A_r=sum_{i<=r} sigma_i u_i v_i-transpose attains squared Frobenius error sum_{i>r} sigma_i^2.

For any competing B with rank at most r, project onto col(B): squared error splits into ||(I-P)A||_F^2+||PA-B||_F^2. Define alpha_i=||P u_i||^2 in[0,1], with sum alpha_i=rank(P)<=r. Captured weighted energy is at most the sum of the first r squared singular values; the tail bound follows.

The truncation theorem is stated for rank at most r. It allows r=0, r>=rank(A), repeated singular values and the zero matrix. A tie across the retained/discarded boundary permits multiple best approximations.

The slide6 displayed norm variable B is corrected orally around977.9–1068seconds; write the optimization and the candidate A_r with consistent notation.

For a grayscale m-by-n image, storing r factor triplets uses r(m+n+1) scalar entries versus mn. With actual file encoding, use measured bytes; the lecture describes factor storage.

For columns that are n data observations in R^m, the reduced coordinates are Z=Sigma_r V_r-transpose of shape r-by-n; reconstruction is U_r Z. Center the columns across observations before this step when the intended geometric object is variation around the mean.

Original course problem list has no7.7 assignment entry; use the lecture image-compression announcement and clearly label new worked exercises.
