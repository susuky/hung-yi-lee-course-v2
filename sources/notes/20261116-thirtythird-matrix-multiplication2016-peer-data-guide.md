# Matrix Multiplication 2016: fixed numerical data

Base: 20261116-thirtythird-matrix-multiplication2016
Lesson: matrix-multiplication-2016
Author: /root/resume_sequence_labeling18
Main program: experiments/matrix_multiplication2016.py
Output: experiments/output/matrix-multiplication-2016/main
Observed main process: aa990e8f061d474384be7141711e9cad, completed, exit 0.
Seed 33; NumPy int64 for exact small products; Fraction elimination only for ranks.
307 arrays, 1,014,619 values. No training and no optimization updates.
Notebook seed73 will use the same run function in a separate output directory.

## Entry points

Read results.json and arrays.npz. All arrays use numerical dtypes, no pickled objects.
Four_views uses independent scalar integer products saved as terms[i,j,k] and partial cumulative sums, columns as weighted A columns, rows as weighted B rows, and outer_terms[k,i,j]. Product equality can be checked with a separate exact integer implementation.

## Groups

- source_*: original A = [[1,2],[3,4],[5,6]], B = [[-1,1],[3,2]]. AB = [[5,5],[9,11],[13,17]]. 12 scalar multiplications and 6 additions. Both outer terms rank 1; sum rank 2.
- input_grid and composition_*: all 25 integer inputs in {-2,-1,0,1,2}², arranged as columns; B acts first, then A.
- standard_basis, basis_after_B/A: recovery of product columns.
- noncomm_*: original PDF11 two 2×2 factors. geometry_* includes original 180° rotation/reflection which commute, and a separately authored 90° example whose order matters.
- rectangular_*: both products exist for a 2×3 and 3×2 pair, with distinct output shapes.
- identity/scalar/distribute/transpose_*: exact properties. transpose_wrong_order deliberately multiplies AᵀBᵀ for the noncommuting pair.
- diagonal/symmetric/gram_*: embedded source examples; AAT rank 2 in 3×3, ATA rank 2 in 2×2. quadratic form equals squared output norm.
- block_*: original 3×4 times 4×3. Row partition (2,1), shared inner partition (2,2), column partition (2,1); four result blocks contain eight multiplication terms.
- power_*: K=[[I,0],[G,5I]], G=[[6,8],[-7,9]]. K^k lower-left = ((5^k−1)/4)G for k=0..8. All integers.
- outer_* and annihilation_*: nonzero rank-one term, zero-vector term, cancellation, and nonzero factors with zero product.
- chain_*: original dimension example (1,1000,1,1000) with fresh seed33 integer inputs. CP is 1000×1000, AC is 1×1. Their storage counts are 1,000,000 vs 1 scalar; multiplication counts 2,000,000 vs 2,000. Times are separate actual benchmark data, not inferred from these counts.
- plan_*: five matrices with dimensions (12,80,4,50,3,20), all 14 parenthesizations; saved outputs, costs, and each multiplication event. Min cost 5,160, max 118,200.
- precision_float32/64_*: M=2^24 or 2^53; A=[[M,1]], B=[[1,-1],[1,0]], C=[[1],[1]]. Exact integer product is 1 through both paths. The saved floating-point products are 0 through (AB)C and 1 through A(BC); M+1 is the first rounded sum.
- numpy_*: @ versus elementwise *, vector shape (2,) versus (2,1), and three input columns in a 2×3 batch.
- fresh_00..11_*: 12 independently generated compatible triples, dimensions 2..6, integer entries −3..3. Four views, both associations, transpose reversal and ranks are preserved.

## Files still to come

CPU benchmark uses this machine, i9-13900KF; original GPU query returned NVML Unknown Error. A separate isolated CuPy environment is being installed, but new GPU timings will only be included if a real device run succeeds. No source timing will be relabeled as a current result.
Source supplemental ASR is running on CPU after the GPU process was cancelled without output.
