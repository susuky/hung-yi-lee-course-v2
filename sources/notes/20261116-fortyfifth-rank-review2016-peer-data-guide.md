# Review & Complement 2016 — fixed numerical data

Author: /root/resume_sequence_labeling18
Lesson: rank-review-complement-2016
BASE: 20261116-fortyfifth-rank-review2016

## Actual completed run

- Script: experiments/rank_review2016.py (318 lines)
- Runtime: .qa/torch-env/Scripts/python.exe
- Command: python experiments/rank_review2016.py --out experiments/output/rank-review-complement-2016/main --seed 11
- Process: 0574856f849a425a8a427bf686ff2506
- Observed exit code: 0
- Output: main/results.json, main/arrays.npz, main/protocol.json
- 988 arrays / 56,781 scalar values.
- 81 analyzed matrices; 100 individually saved elementary row operations.
- 9 fixed product cases, 12 fresh product cases, 6,561 enumerated 2×2 matrix pairs.
- No model training.

All numerical matrices are constructed teaching examples. The lecture PDF gives general matrix properties and proofs; this script supplies concrete calculations.

## Storage format

arrays.npz has float64 arrays for plotting and convenient numerical comparisons.
results.json.exact_arrays has every exact value as a rational string, with original nesting.
results.json.array_schema gives each shape and whether an exact counterpart exists. Empty nullspaces retain their dimensions in array_schema.
All stored indices are zero based.

Each analyzed matrix NAME has NAME, NAME_rref, NAME_null, NAME_basis (original pivot columns), and NAME_P with P @ NAME = RREF.
matrix_records lists rank/nullity/pivot columns, nonzero row counts before/after reduction, and operation count.

For every saved row operation, row_operations gives source, stem, and the operation. Arrays STEM_elementary, STEM_state, and STEM_accumulated retain E, current E @ previous_state, and accumulated P. The first accumulated matrix starts from identity.

## Product and intersection calculation

For A:m×n and B:n×k:
- U consists of B's original pivot columns.
- C = null(A @ U), with linearly independent columns.
- U @ C is a basis of im(B) ∩ ker(A).
- product records list rank_A, rank_B, rank_AB, intersection_dimension, lower/upper bounds, and exact full-column/full-row conditions.

Check rank(AB) = rank(B) - intersection_dimension and
max(0,rank(A)+rank(B)-n) ≤ rank(AB) ≤ min(rank(A),rank(B)).

The reduction proof example:
A = [[1,2,1],[2,4,2],[1,2,2]],
B = [[2,0],[-1,0],[0,1]].
A has three nonzero rows and rank two.
RREF(A)=[[1,2,0],[0,0,1],[0,0,0]].
A@B has rank one. reduction_RB and reduction_PAB are separately saved.

full_minimum_but_zero uses A=[1,0], B=[0,1]^T: both are full rank relative to their dimensions; AB=0.
B_full_row and A_full_column include explicit one-sided inverses and equality certificates.
The singular determinant scalar in determinants.singular_det_AB uses the singular reduction A multiplied by I3.

## Exhaustive table and same-shape sums

small_integer_matrices lists all 81 2×2 matrices with entries -1,0,1.
rank_pair_table columns:
index_A, index_B, rank_A, rank_B, rank_AB, lower_bound, upper_bound.
rank_triples counts all 6,561 ordered pairs. Each rank was calculated by the exact 2×2 determinant/zero test.

Four same-shape sum cases save A, B, A+B, [A B], [I;I], and their block product.
Subspace examples save two equal-dimensional planes with equal versus different spans, and exact coordinates for the contained line and identical plane.

## Determinants and rotations

Three elementary matrices cover row exchange, nonzero row scaling, and row addition.
det_prefixj = Ej ... E1; det_productj = det_prefixj @ det_B.
det(E1)=-1, det(E2)=-2, det(E3)=1.
det(A)=2, det(B)=5, det(AB)=10.

transpose_matrix is 4×4. All 24 permutations are paired with their inverse for the transpose; signs and signed products are saved individually. Both determinants are -30.

Rotation R uses cos=3/5, sin=4/5; S uses 5/13,12/13.
RS=SR has cos=-33/65, sin=56/65.
J is the exact 90° rotation; P=diag(1,0).
P R P=(3/5)P, whereas P J P=0.
The target is (1,2), and scale_D=diag(2,1).
Exact arrays include inverses, products, and target images.
Only 361 sampled circle points use floating trigonometric functions.

## Near-kernel finite-precision example

A=diag(1,1,0),
B=[[1,0,0],[0,2^-q,0],[0,1,0]].
For every saved finite q, exact rank(A)=rank(B)=rank(AB)=2.
The exact epsilon and matrices are stored as Fraction strings.
SVD, default matrix_rank, and threshold σmax*max(shape)*eps(float64) use the installed NumPy version recorded in protocol.json.
The scan includes q=49,50,51 explicitly. Exact epsilon=0 is a separate product case, exact_kernel_alignment.

## Fresh cases

Twelve cases use seed 11; the Notebook will use seed 73.
A0 and B0 have prescribed ranks rA,rB,rAB via chosen standard coordinate directions.
A=L A0 Q^-1, B=Q B0 H, with invertible integer L,Q,H.
All mixing matrices and Q^-1 are saved.
expected_ranks are construction targets; the recorded ranks were recalculated by Fraction RREF.
Fresh A and AB row operations are fully saved.

## Independent review priorities

Recompute the exact matrices, every saved row operation, intersection bases, permutation pairing, and rank table with an independent method.
For sampled circle outputs and SVD fields, derive them from stored inputs and the recorded numerical protocol.
Please retain the fixed author outputs and report any discrepancy before changing data.


projected_rotation_circle uses P @ R @ P @ unit_circle. The three saved transformed circle arrays use R, D@R, and P@R@P respectively.
