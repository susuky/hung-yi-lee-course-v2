# Associated subspaces 2016 — numerical review entry
Base: 20261116-fortyfirst-associated-subspaces2016
Lesson: matrix-associated-subspaces-2016

## Fixed main
- Program: experiments/associated_subspaces2016.py
- Output: experiments/output/associated-subspaces2016/{results.json,arrays.npz,protocol.json}
- Actual unique execution: 2487ffce3eaf44269a5381f03d9a3fb5, exit 0.
- Arithmetic: fractions.Fraction for all ranks, RREFs, bases and membership. JSON rational values are strings; NPZ holds float64 drawing copies.
- 203 NPZ arrays; all saved matrix transformations and row operations are available.
- No optimizer updates.

## Source examples
A (official PDF p6/8) =
[[3,1,-2,1,5],[1,0,1,0,1],[-5,-2,5,-5,-3],[-2,-1,3,2,-10]].
rank 3, nullity 2, pivot columns 1/2/4. Four original rows are nonzero.
N columns = (-1,5,1,0,0), (-1,-4,0,2,1).
left null vector = (3,-2,1,1).

B (official PDF p4; also used in preceding Basis lesson) =
[[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]].
rank 3, nullity 3, pivot columns 1/3/4.

A, B and A transpose record 11, 11 and 15 actual row operations plus initial states.
Descriptions save E and inverse E, R=EA, original pivot-column C, nonzero R rows D, CD=A, all kernels and transpose kernels.
All combinations of r original columns are checked: A has 9 of 10 bases; B has 14 of 20.

## Worked extensions
- Replace N by N K, K=[[1,2],[0,1]], keep inverse and recovered N.
- Add N1+N2 as a third generator: same nullspace, three dependent generators.
- 25 exact free-coordinate pairs; every A x is zero.
- Target coordinates (2,-1,3) in C give b=(8,2,-23,3), with 25 inputs differing by kernel vectors.
- Original row dependence (3,-2,1,1); same coefficients after reduction give a different row combination.
- Original A columns satisfy its left-null constraint. RREF pivot columns e1/e2/e3 give (3,-2,1), illustrating why they describe a different column space in this example.
- M=[[0,1],[0,0]]: 25 inputs, row/null parts, mapped outputs.
- Zero, full-column-rank, full-row-rank and invertible edge cases.

## Source-value correction
- source-value-comparison.json/.npz: 8 arrays / 111 saved values.
- The 752-second frame still has +10; the 760-second frame has -10.
- The corrected PDF and final lecture use -10 (rank3/nullity2); +10 is rank4/nullity1.
- The old second null candidate produces last-coordinate residual20 for the +10 matrix.

## Executed Notebook
- notebooks/20261116-associated-subspaces2016.ipynb: 39 cells / 19 code / 16 PNG, zero errors.
- Unique fresh generation: process9a9c7f2441714eabbce71afe42fc48e4, actual exit0.
- Six seed73 matrices: (3,5,2),(4,3,2),(3,3,3),(2,4,0),(2,4,2),(4,2,2).
- notebook-seed73/results.json and arrays.npz: 282 arrays / 2070 saved values.
- notebook-examples.json/.npz: 14 arrays / 107 saved values.
- The variable SEED and output path are declared together in cell1.
- cell9 preserves user coefficients; multiplication reports incompatible dimensions.
- cell23 axes include positive and negative POINT coordinates.
- Display refresh and later control-cell refresh do not generate the six matrices again.
- Main203 + source8 + fresh282 + examples14 = 507 arrays / 4897 saved values.
- Independent canonical: 20261116-fortyfirst-associated-subspaces2016-peer-numerical.json, 1882 groups / 13719 values / 120 row operations, passed.
