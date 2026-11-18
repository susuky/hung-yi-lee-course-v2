# Eigenvalues and Eigenvectors2016: fixed numerical data

Base: 20261116-fortysixth-eigen2016  
Lesson: eigenvalues-eigenvectors-2016  
Author: /root/resume_transfer_peer_rl18

## Actual execution

- Program: experiments/eigen2016.py
- Main output: experiments/output/eigenvalues-eigenvectors-2016/main/{results.json,arrays.npz}
- Seed46, original process 8a860630175f48af98ee82b10ec6b54a, observed completed with exit code0.
- 779 arrays /25,983 saved values;764 exact arrays and15 float arrays.
- 72 elimination traces /415 elementary row operations;12 fresh cases;0 training updates.
- Main output is fixed. Notebook seed73 will be a separately executed run.

## Reading the files

JSON exact_arrays stores every exact array as nested Fraction-compatible strings. NPZ exact-array entries are float64 drawing copies. All vectors are columns, sampled vectors are one vector per column. An empty eigenspace basis is n×0.

JSON eliminations maps a trace name to keys.initial/rref/E/states/Es, pivots and operations. Indices are zero based. states[0] is the input. For every state j, states[j]=Es[j]@initial; E is the final left multiplier. Operations are swap(target,source), scale(target,factor), add(target,source,factor), meaning target += factor*source. Every state and E is saved in the NPZ and exact_arrays.

JSON spaces maps a shifted matrix to lambda, dimension, free_columns, pivots and basis_key. Each trace also saves basis_output=A@basis and basis_residual=(A-lambda I)@basis. Basis vectors are columns. Candidate values with dimension0 are deliberately preserved.

## Exact original and supplementary cases

original_cases gives matrix keys, all tested candidate spaces and known real eigenvalues.

- intro: [[5,2,1],[-2,1,-1],[2,2,4]], original v=(1,-1,1), lambda4; author also solves lambda3.
- minus: [[-1,0,0],[0,1,2],[0,2,1]], eigenvalue−1 has plane (a,b,−b).
- plus: [[3,0,0],[0,1,2],[0,2,1]], eigenvalue3 has plane (a,b,b).
- two: [[0,-2],[-3,1]], eigenvalues3 and−2; rejected candidate1 retained.
- shear: [[1,2],[0,1]]; reflection: [[3/5,4/5],[4/5,−3/5]].
- expansion2I and compressionI/2.
- Authored explicit cases: diag(0,2), rotation90=[[0,-1],[1,0]], rotation180=−I, identityI.
- *_charpoly is one row of descending coefficients of det(tI−A), computed by exact permutation expansion.
- *_eigenbasis_union concatenates all real eigenspace bases known for the case.
- grid_vectors holds80 nonzero integer vectors in [-4,4]^2. For seven matrices, outputs and exact is_eigen flags are saved. grid_*_lambda uses0 as an unused placeholder where the flag is0.
- Grid eigenvector counts in this finite sample: two10, shear8, reflection8, expansion80, zero16, rotation900, rotation18080.

## Families and dynamics

- minus_plane_* and plus_plane_*:25 integer coefficient pairs, complete vectors, outputs, zero residuals and nonzero masks (one zero vector excluded when discussing eigenvectors).
- closure_vectors columns v,u,v+u,v+(-v),0*v with corresponding outputs.
- different_lambda_vectors uses(-2,3),(1,1),(-1,4); the last is their sum. Exact cross products determine proportionality.
- two_P=[[-2,1],[3,1]], its inverse, diagonal matrix, Gram matrix, input(1,2), and its coordinates.
- two_powers, two_power_vectors, two_power_coordinate_vectors: powers0..10.
- shear_powers and shear_power_vectors: same power range applied to(0,1).
- same_space_basis1/basis2/change/image2: two valid bases of the same lambda3 plane.
- rotation90 complex eigenvector(1,−i), eigenvalue+i, stored as separate real/imag arrays.

## Floating studies

All15 float-array keys are exactly the keys absent from exact_arrays.

- direction_angles:361 samples including both0 and2pi; direction_inputs:cos/sin columns.
- For two/shear/reflection/rotation90: outputs, best real lambda=vᵀAv for unit input, and ||Av−lambda v||2. These are drawing samples; exact membership is stored separately above.
- near_lambda_float columns are listed in JSON near_lambda_columns. Candidate lambda=3+2^-q for q4,16,32,48,50,52,54. Preserve the represented float input, determinant, singular values, np.linalg.matrix_rank default result and residual.
- near_lambda_exact, exact_determinants and exact_relative_residual keep the positive Fraction offset and exact determinant/residual. Exact relative infinity residual is delta/(7+delta), since ||A||inf=4 and ||(-2,3)||inf=3.
- residual_scaling uses a non-eigenvector(-2,31/10), lambda3 and scales10^-6,1,10^6. Save absolute and relative infinity residuals without rounding.

## Twelve new cases

fresh_cases defines 2D/3D/4D integer invertible P matrices from seed46. Template types rotate between distinct diagonal, repeated diagonal, one coupled pair and a full coupled chain. The exact A=P*T*P^-1 and the templates are preserved, as are inverse traces and shifted-kernel traces for each diagonal value and rejected99.

Verify all eigenspaces, rank of the concatenated eigenbasis, charpoly, saved vector c, v=P*c, Av and template output T*c. The coupled examples are retained as cases where the available independent eigenvectors have total dimension smaller than n.

## Independent peer scope requested

Please reconstruct calculations without importing the author algorithm: all saved arrays, every elementary row operation/state/E, original examples, exact membership and families, powers, known-template cases, and the explicit floating computations. No model training or author main rerun is needed.

## 已執行 Notebook 與最終互審

Notebook為notebooks/20261116-eigen2016.ipynb，43格、21程式格、18PNG。唯一完整執行process01a0f9bda27f4ab39ac99fa6201d9e98已觀察exit0。seed73主格式在experiments/output/eigenvalues-eigenvectors-2016/notebook-seed73/results.json與arrays.npz，779陣列、26407值、425列操作；custom-results.json與custom-arrays.npz另87陣列、297值。exact_arrays保存分數字串，浮點副本供顯示。所有實際控制分支與原尺寸圖已由獨立互審者核讀。主、NB與自訂總計1645陣列52687值、844列操作；canonical為sources/notes/20261116-fortysixth-eigen2016-peer-numerical.json。顯示與控制紀錄為sources/notes/20261116-fortysixth-eigen2016-peer-computed-notebook-review.json。
