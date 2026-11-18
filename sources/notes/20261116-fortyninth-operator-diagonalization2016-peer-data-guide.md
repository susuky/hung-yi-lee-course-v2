# Operator diagonalization 2016: fixed data for independent review

Base: 20261116-fortyninth-operator-diagonalization2016
Lesson: linear-operator-diagonalization-2016
Author: /root/resume_sequence_labeling18

## Entry points

- Program: experiments/linear_operator_diagonalization2016.py (376 lines)
- Main: experiments/output/linear-operator-diagonalization-2016/main/
- Read results.json, arrays.npz, protocol.json.
- Main seed 49; observed actual exit 0, process aabd478e0c554f25b3f0aed391f95fb5.
- 1,076 arrays / 17,939 saved values; 1,025 exact arrays; 189 recorded elementary row operations.
- 12 fresh exact similarity examples, 8 PageRank iteration cases, no training.

Every exact array has shape and flattened Fraction strings in results.exact_arrays.
arrays.npz is the float64 rendering of those values, plus 51 numerical arrays (50 float64 arrays and one int64 step-index array).
Do not infer exact fractions from the NPZ. Coefficients of q(t)=det(A-tI) are in ascending powers.

## Core original examples

A = [[8,9,0],[-6,-7,0],[3,3,-1]]
B = [[-1,1,2],[1,-1,0],[0,0,0]]
P = [[-1,0,3],[1,0,-2],[0,1,1]]
D = diag(-1,-1,2)
P inverse = [[2,3,0],[-1,-1,1],[1,1,0]]

The original A and B cases include every permutation term of det(A-tI),
each shifted matrix, exact RREF, null-space basis, residual, and row-operation
elementary/state/accumulated matrices. The labels are zero-based.
The P inverse calculation is a separate complete [P|I] row-operation audit.

Input v=(1,2,4), P^-1 v=(8,1,3), D P^-1 v=(-8,-1,6),
P D P^-1 v=(26,-20,5)=Av.

All six column permutations of P have correspondingly permuted D.
The scaled/within_repeated_space/across_eigenspaces changes retain their new
basis, inverse, coordinates, representation and image.
The across-eigenspaces representation is deliberately nondiagonal.
wrong_D keeps P fixed while permuting eigenvalues, and deliberately changes the operator.

E_minus=(2I-A)/3 and E_two=(A+I)/3 are oblique complementary projectors.
A powers k=-3..12 are stored both directly and by
(-1)^k E_minus + 2^k E_two.
Float64 normalized A^k v / 2^k and a pure -1-space orbit are saved for k=0..20.

For B: u=(-1,1,0), z=(1,1,0), w=(1,0,1).
Q=[u,z,w], J=Q^-1 BQ=[[-2,0,0],[0,0,1],[0,0,0]].
Bw=z, Bz=0. B powers k=0..8, ranks, and images are recorded.
E=B^2/4, N=B+2E, N^2=0, and B^k=(-2)^k E for k>=2.

## Fresh cases

12 cases are built from specified rational diagonal/Jordan blocks and a
seeded integer unimodular basis. Each retains the construction elementary
operations, P/J/P^-1, transformed operator, exact eigenspaces and all their
row operations, input/coordinates/output, and k=0..6 direct versus
coordinate-route powers. Both diagonalizable and defective cases are present.
These are authored exercises rather than additional original-course examples.

## PageRank supplement

Bryan-Leise 2006 Eq2 uses H, columns = source pages:
[[0,0,1,1/2],
 [1/3,0,0,0],
 [1/3,1/2,0,1/2],
 [1/3,1/2,0,0]].

Cases:
- web4_raw alpha=1
- web4_a50 alpha=1/2
- web4_a85 alpha=17/20
- web4_a95 alpha=19/20
- web4_dangling: remove source page 3's single outgoing link, alpha=17/20
- two_pages_periodic: swap matrix, alpha=1, x0=(1,0), 20 steps
- two_pages_teleport: swap matrix, alpha=17/20, x0=(1,0), 60 steps
- exercise16: original Bryan-Leise Exercise16 link matrix with alpha=17/20,
  x0=(1,0,0), 60 steps.

All others use 60 steps and uniform x0. Uniform v is used.
d_j=1 exactly for a zero column; S=H+v d^T; G=alpha S+(1-alpha) v 1^T.
Main nomenclature uses alpha = probability of following links.
Bryan-Leise m is teleport probability, m=1-alpha.
Survey equations use row distributions and transposed matrices.

Matrices and stationary probability vectors are exact, found from
[G-I; 1^T] q = [0; 1]. Complete row-operation audits are saved for
web4_raw, web4_a85, web4_dangling, and exercise16; all other cases retain
augmented matrices and final RREFs. First four iterations are exact.

Full float64 dense and implicit histories, mass, L1 error and residual are
saved for all eight cases. Implicit evaluation is
alpha Hx + [alpha d^T x+(1-alpha) 1^T x]v,
so the expression remains algebraically equivalent even if the stored
float64 state has a tiny mass drift. In the probability simplex 1^T x=1.
For alpha<1, residual/(1-alpha) is also saved; the mathematical bound is
for probability vectors, with observed floating roundoff retained.

exercise16_spectrum explicitly checks eigenvalues 1 and -17/40, whose
geometric multiplicities sum to 2. It has a unique stationary vector and
convergent iterates while lacking a full eigenbasis.
The raw dangling history deliberately loses probability mass.
A relabeling similarity and five exact zero-sum contraction samples are saved.

## Source scope

9 PDF / 9 PPT / 0 notes, all 38 ASR cues, all 5 contacts read by author.
Both PageRank papers completely read by author: survey 27 pages,
Bryan-Leise 13 pages. The original video only previews PageRank in its final
997.78–1108.48 seconds; all worked PageRank content is a paper supplement.

Author source reading: sources/notes/20261116-fortyninth-operator-diagonalization2016-author-source-reading.json
Root source report: same base-peer-source-preparation.json.
Bryan independent source report: same base-peer-pagerank-bryan-leise2006.json.
