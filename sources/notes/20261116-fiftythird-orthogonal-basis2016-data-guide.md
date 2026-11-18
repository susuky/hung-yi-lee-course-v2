# Orthogonal Basis 2016 — calculation data guide

## Files and conventions

- Core: experiments/orthogonal_basis2016.py
- Figures: experiments/orthogonal_basis2016_figures.py
- Main: experiments/output/orthogonal-basis-2016/main/{arrays.npz,results.json}
- Notebook seed 73: experiments/output/orthogonal-basis-2016/notebook-seed73/{arrays.npz,results.json}
- Notebook controls: same directory / custom-arrays.npz and custom-results.json
- Notebook: notebooks/20261116-orthogonal-basis2016.ipynb
- Figures: assets/figures/orthogonal-basis-2016/manifest.json

Each metadata vectors list contains column vectors. U stacks those columns. SymPy exact arrays are saved in JSON as nested strings; NPZ stores matching float64 arrays. No training occurs. Main uses seed 53, Notebook uses seed 73, each with 8 fresh independent 4-by-3 integer cases.

## Exact reconstruction

For each case kind orthogonal_coordinates, recompute Gram, reciprocal diagonal D, dots, coefficients, each component, normalized columns Q, orthonormal coefficients, P, projection, residual, residual inner products, and all squared norms/energy terms.

For gram_schmidt_projection:
- Process each input in order using exact rational/surd arithmetic.
- Subtract the sum of projections onto nonzero residuals accepted earlier.
- Record every residual, including zeros; accept precisely nonzero residuals.
- projection_coefficients row uses the original input index of the accepted residual, not its packed V index.
- accepted_indices is one-based.
- At each prefix save projector, prefix rank, and P_j U_prefix - U_prefix.
- V contains only nonzero residuals; Q normalizes V.
- T = diag(1/||v_i||²) V.T U, U=VT.
- R = Q.T U, U=QR.
- P = QQ.T, with P²=P and P.T=P.
- Project x and calculate its V coordinates, Q coordinates, residual dot products with original U, and energy split.

## Main source cases

SOURCE3 columns (1,2,3), (1,1,-1), (5,-4,1), x=(3,2,1).
SOURCE4 columns (1,1,1,1), (2,1,0,1), (1,1,2,1), x=(2,3,-1,5).
The fixed cases include a 2D example, a 3D example, dependent third input, leading zero and duplicate directions, reverse order, nonzero rescaling, exact near-dependent cases for p=2,4,8,12, and 8 random cases.

## Floating arrays

stability() uses A = vertical_stack(ones(3), epsilon*I_3), epsilon=10**(-p).
Methods cgs and mgs are explicitly implemented; qr calls numpy.linalg.qr(mode="reduced").
Every method saves A, Q, R, Gram, reconstructed A, and two errors.
Summary columns: p, method index (0 CGS, 1 MGS, 2 NumPy QR), epsilon, ||Q.TQ-I||_F, ||QR-A||_F/||A||_F.
Exponents are 2,4,6,8,10,12,14,16. The exact near-dependent cases remain separate from float results.

## Notebook controls

custom-results.json controls maps each name to kind and parameters. There are 19 names.
- coordinates, partial, rescaled_coordinates: orthogonal_coordinates. Parameters include vectors, x; rescaled_coordinates also records scales.
- plane, second_step, third_step, gram, prefixes, normalization, triangular, qr, projector, new_vector, energy, dependent, redundancy, normalization_alone: gram_schmidt_projection. Parameters include vectors, x; dependent also records a,b used to generate the third vector.
- order_changes: order_rescaling. Parameters vectors,x,scales. Values are prefixed original_, reversed_, scaled_, each containing a full independent project() result; the outer Store name adds order_changes_.
- floating: floating_stability, exact=False. Parameters exponents and methods, output is stability().

Every code experiment places editable inputs before calculation. Each show() overlays these calculated arrays on the matching figure prefix. Main arrays supply unrelated keys only. All 19 controls write the matching exact/float arrays before plotting.

## Observed execution

Main original process 1edb38d6cf2846539633b37ab269dcbf completed exit 0: 1,221 arrays, 7,933 values.
Notebook initial process d39c1387c3e04532b929be1228ef71a0 completed exit 0: 43 cells, all 21 code cells executed, 19 PNG outputs, no cell errors. The saved seed-73 data is retained.
Author visual review requested only three figure corrections: figure 4 camera angle, figure 7 title spacing, figure 23 scientific tick labels. Notebook visual refresh reuses the saved seed-73 data and preserves its existing custom arrays.
