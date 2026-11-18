# Characteristic Polynomial 2016 — independent numerical review entry

- BASE: 20261116-fortyseventh-characteristic2016
- Lesson: characteristic-polynomial-2016
- Author script: experiments/characteristic_polynomial2016.py
- Fixed main output: experiments/output/characteristic-polynomial-2016/main/
- Actual run: d2945bbb59fa4e3b9e45baadc3084321, exit 0.
- Main seed 11; Python 3.12.14; NumPy 2.5.4; 0 training updates.
- 767 arrays / 12,077 scalar values; 747 exact rational arrays.
- 130 elementary row operations. 11 source/supplement cases, 12 fresh similarity cases.
- 81 two-by-two integer matrices; 16 near-repeated-root floating cases.

## Read without executing the author algorithm

Load results.json, protocol.json and arrays.npz (allow_pickle=False). Every key is
listed in array_schema with shape/dtype/size/exact. For exact keys,
results.exact_arrays[key] stores shape and flattened Fraction strings. The NPZ
version is their float64 conversion. Complex arrays occur only in the saved
NumPy eig comparison; exact complex examples store real/imaginary parts.

The original six matrices are D (PDF5), H (PDF7), J (PDF8), A/B/C (PDF14/15/16).
The other fixed cases are reflection diag(1,-1), its RREF I, the zero matrix,
a dense three-by-three matrix and D in a shear basis.

## Polynomial and eigenspace conventions

q_A(t)=det(A-tI). q_coefficients are ASCENDING powers, including all n+1 terms.
p_A(t)=det(tI-A)=(-1)^n q_A(t); monic_coefficients use the same order.
Every polynomial_terms record lists the one-based permutation, sign and all
ascending coefficients of its signed product. The author uses Fraction and
explicit permutation multiplication; independent symbolic determinants or
another exact algorithm are appropriate.

Each case's eigenspaces list rational lambda, algebraic multiplicity from
repeated exact division, geometric multiplicity, zero-based pivot indices,
shift A-lambda I, RREF, a column null basis and the zero residual.
Each row_operations item identifies elementary/state/accumulated arrays.
state=E_k...E_1 shift, accumulated=E_k...E_1, and each elementary left-multiplies
the preceding state. The row operation labels use zero-based indices.

combined_eigenbasis concatenates all the listed null bases; combined_rank
checks their joint independence. basis_inverse and diagonal_representation
are present only if the concatenation is square and full rank. The generic
dense matrix has no supplied roots; J's complex eigenspaces are stored
separately, so their eigenspaces lists are intentionally empty.

## Source examples and exact additions

D=[[-4,-3],[3,6]], q=t^2-2t-15, eigenvalues -3 and 5.
D_original_eigenvectors uses columns (-3,1), (1,-3) as in the spoken derivation.
H=[[-1,0,0],[2,-1,-1],[0,0,-1]], q=-(t+1)^3, dim E_-1=2.
H_plus_I_squared is zero.

A=[[-1,0,0],[0,1,2],[0,2,1]], q=-(t+1)^2(t-3);
B=[[3,0,0],[0,1,2],[0,2,1]], q=-(t+1)(t-3)^2;
C=[[-1,0,0],[0,3,1],[0,0,3]], same q as B.
Their geometric multiplicities at (-1,3) are respectively (2,1), (1,2), (1,1).

J=[[0,-1],[1,0]] has eigenvalues +i,-i and vector columns (1,-i),(1,i).
J_residual_real/imag contain exact zero matrices. Complex signs are in the
separate J_values_real/imag arrays.

similarity_P=[[1,1],[0,1]]; changed_D=P^-1 D P=[[-7,-16],[3,9]].
Vectors also transform by P^-1. block_representation_B has top-left 3I_2 and
bottom-right -1; block_representation_C has top-left scalar 3 and a remaining
two-by-two block still containing eigenvalue 3. These are concrete versions
of the basis-extension proof of geometric <= algebraic multiplicity.

powers_B/C save k=0..8 inclusive. scaled_power_*_e3 are (matrix^k e3)/3^k.
For C this equals (0,k/3,1); for B the last two entries are
(1-(-1/3)^k)/2 and (1+(-1/3)^k)/2.

## Enumeration

enumeration_matrices lists all product([-1,0,1],repeat=4) row-major.
enumeration_q contains q's ascending coefficients.
enumeration_discriminant is trace^2-4 det.
enumeration_info columns: trace, det, distinct real eigenvalues, distinct
complex eigenvalues, sum of geometric dimensions over C.
Counts: 48 with two distinct real roots, 19 with a repeated real root,
14 with a complex-conjugate pair. A repeated root's geometric multiplicity
is 2-rank(A-lambda I), equal to two only for a scalar matrix.

## Fresh cases

fresh01..12 use n=2,3,4. The saved construction is diagonal with specified
unit superdiagonal connections. A=P construction P^-1; P is an integer
unimodular matrix formed by elementary additions (P_operations).
All rational roots, multiplicities, bases and every row-operation state
are saved in the same format as the original examples.
Seed 73 in the forthcoming Notebook will change these P matrices.

## Epsilon family and numerical comparison

Exact family0..4: Q=[[3,1],[epsilon,3]], epsilon=-1,-1/4,0,1/4,1.
The roots (listed with algebraic repetition) are 3+-sqrt(epsilon), with
vectors (1,lambda-3). At epsilon=0 these two saved columns coincide; the
family metadata correctly records one distinct value and geometric
dimension one. Separate real/imaginary residuals are exact zeros.

near_repeated_root: epsilon=2^(-2q), q in
[2,8,16,20,24,25,26,32,40,48,50,51,52,53,54,60].
Original matrix entries retain epsilon exactly in float64. Exact roots are
3+-2^-q; exact monic coefficients are [1,-6,9-epsilon] (DESCENDING here,
to match numpy.roots). The q_coefficients arrays elsewhere are ascending.

near_direct_eigenvalues/vectors are numpy.linalg.eig(Q), sorted by real and
imaginary parts with the vector columns reordered identically.
near_coefficient_roots are numpy.roots([1,-6,float(Fraction(9)-epsilon)]),
sorted the same way. near_direct_residuals=Q V-V diag(w).
Error uses Fraction.from_float(real_part)-exact_root before converting
to float, plus the imaginary part via hypot. Thus q>=52 root errors
remain visible even when floating construction of the reference 3+-2^-q
would round to 3.

At sampled q=25 the constant coefficient rounds to 9. The saved
numpy.roots output is approximately 3+-3.72529e-8 i; the direct eig call
still returns the exact dyadic roots through q=51. q=52 begins a root
representation limit in this run. This is a recorded comparison with
explicit input and algorithm scope, not a general solver accuracy bound.
No timing or random retraining is needed for review.

## Plot grids

circle_angles: 181 inclusive points from 0 to 2pi; unit_circle=[cos;sin].
shift_circle_minus4/minus3/0/5/6=(D-tI) unit_circle.
polynomial_grid: 241 points from -5 to 7; *_curve evaluates q in ascending
coefficient convention. All other plot data are exact arrays above.

## Sources already read by the author

19 PDF pages, 19 PPT slides and all 10 nonempty notes (9 substantive);
90 full ASR cues; 12 contact sheets / 356 candidate frames; 19 PDF native.
25 adopted original frames are copied and awaiting individual native QA.
NumPy official eig, roots, matrix_rank API pages were opened and read.
No independent source or numerical peer report has been overwritten.
