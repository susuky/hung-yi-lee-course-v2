# Linear Independence 2016 — fixed numerical data

Author: /root/resume_sequence_labeling18
Lesson: linear-independence-solutions-2016
Base: 20261116-twentyninth-linear-independence2016

## Entry points

- experiments/linear_independence2016.py
- experiments/output/linear-independence-solutions-2016/results.json
- experiments/output/linear-independence-solutions-2016/arrays.npz

Main execution observed exit 0 on 2026-11-16: 94 arrays, 22,843 numerical values, zero training updates.
No main rerun is needed for peer review. All original integer matrices are in results.matrices.
Original rational RREF/null bases/particular solutions are saved as fraction strings.

## Independent checks

1. Twelve original matrices: pair, three_columns, zero_column; seven rank examples on PDF 13–14; singleton_nonzero and singleton_zero.
   Each saves A, rref, null_basis. Zero nullity is an n×0 array.
   Enumerated column subsets use 1-based column lists; maximum independent subsets include the empty set for the zero matrix.

2. D = [[6,1,7],[3,8,11],[3,3,6]], b = (14,22,12).
   x(t) = (1,1,1) + t(1,1,-1), 241 t values from -3 to 3.
   homogeneous_x is t(1,1,-1); every product equals zero.
   Minimum coefficient norm occurs at t=-1/3, x=(2/3,2/3,4/3), squared norm 8/3.
   family_direction deliberately has the opposite sign to the generic RREF null basis; both span the same line.
   Six affine combinations use alpha -1,0,.4,.6,1,2.
   Left null witness (-1,-1,3) gives zero on b and 3 on (14,22,13).

3. Original rank-one matrix [[1,3,10],[2,6,20],[3,9,30]]:
   target (9,18,27), x=(9-3s-10t,s,t), 25×25 coefficient plane.
   Adding x1=2 leaves x=(2,(7-10t)/3,t).
   Adding x2=-1 selects (2,-1,1).

4. Fifteen systems save exact rank, augmented_rank, status, particular, null_basis.
   D + row(1,1,2), RHS4 is redundant; RHS5 is inconsistent.
   D + row(1,0,0), RHS1 or2 has a unique solution.
   Conflict witness (0,0,-1,3) annihilates the augmented coefficient matrix, but dot RHS=3.
   Include tall independent/unreachable, wide full row rank, and zero-matrix cases.

5. All six column permutations: coefficients are permuted by the same index order, preserving the output.

6. Exact enumeration of all 729 2×3 matrices with entries -1,0,1:
   rank counts {0:1, 1:104, 2:624}; every nullity >=1.
   small_matrix_null_basis_padded stores the first nullity columns as the actual basis.
   The remaining columns are zeros for a rectangular NPZ layout, not additional basis vectors.

## Notebook follow-up

Not yet executed at this guide's creation.
fresh_families(seed=73,count=12) will generate twelve rank-2 3×4 matrices
[u,v,u+v,u-v], known integer particular solutions and 25 pairs (s,t) each.
A fixed null basis is [[-1,-1],[-1,1],[1,0],[0,1]].
All output identities use exact integer arithmetic.
The executed Notebook will save seed73-results.json and seed73-arrays.npz and will be announced separately.
