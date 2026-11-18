# Subspace 2016 independent numerical review
Base: 20261116-thirtyninth-subspace2016
Lesson: subspace-2016

## Fixed files
- Main: experiments/subspace2016.py
- Figures: experiments/subspace2016_figures.py
- Main output: experiments/output/subspace2016/results.json, arrays.npz, protocol.json
- Notebook: notebooks/20261116-subspace2016.ipynb
- Notebook execution: sources/notes/20261116-thirtyninth-subspace2016-notebook-run.json
- Complete source and text outputs: sources/notes/20261116-thirtyninth-subspace2016-notebook-text.json
- New exact cases: experiments/output/subspace2016/notebook-seed73/results.json and arrays.npz
- Notebook controls/examples: same directory notebook-examples.json and notebook-examples.npz

The unique Notebook process 99c625c7d9e04e328b3925830b1cda1e completed with exit 0: 39 cells, 19 code, 17 PNG, no cell errors, 4.55 seconds. Six new matrices use seed 73. No optimizer updates occur in this lesson.

## Main scope
All decisions use fractions.Fraction. JSON fractions are strings; NPZ float64 conversion is for plotting.
Main 36 arrays and the original exact computations have already passed Transfer's independent SymPy review in -peer-numerical-main.json.
A = [[1,2,1,-1],[2,4,0,-8],[0,0,2,6]], B = [[1,-1,2],[-1,1,-3]].
The same A connects null/column/row spaces, row reduction R=EA, rank factorization A=CD, u=(2,1,1) inconsistent, v=(2,1,3) consistent.
The left-normal is (-2,1,1); 25 of the 343 integer targets in [-3,3]^3 satisfy its homogeneous equation.

## New seed 73 cases
run_fresh produces A=UV with full-rank factors under specified (m,n,r):
(2,3,1), (2,3,2), (3,4,2), (3,4,3), (4,3,3), (3,4,0).
Sampling rejects factors of insufficient rank. Zero-rank A is constructed explicitly.
Each JSON case records U,V, exact matrix/RREF/E/E_inverse, all bases, operation trace, rank factorization, chosen input x, b=Ax, the complete affine solution, injectivity and surjectivity.
Each case's arrays include A, R, E, null basis columns, input, target; total 36 NPZ arrays.
No claim that the six matrices form a statistical benchmark.

## Notebook computations
Cells 3/5/7 recompute closure and counterexamples using editable Fraction parameters.
Cell 9 recomputes the B target and affine fiber.
Cells 11–29 explicitly recompute A, E, C,D, membership, solution directions, row-null inner products, intersections and full-row-rank counterexamples.
Cell 31 generates the six fresh matrices; cell 33 inspects CASE=2.
Cell 35 uses B_CHECK=[2,1,2] and the 343-target exact grid.
Cell 37 uses NEW_COORDINATES=[2,-1], giving target (1,4,-2), then alters the input by null directions.
notebook-examples.json records all relevant controls and exact results. notebook-examples.npz records seven array objects.
Please independently check the new exact cases and saved notebook examples, then read the actual source/text outputs. No rerun of author computations is needed for review.
