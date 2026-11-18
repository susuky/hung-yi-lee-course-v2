# 81 — Independent peer guide

## Stable numerical deliverables
- Claim: 20261117-eightyfirst-la-exercise-7-4-7-5-2021; no child claim.
- Lesson: orthogonal-operators-positive-definite-exercises-2021
- Core: experiments/orthogonal_positive2021.py
- Renderers: experiments/orthogonal_positive2021_figures.py
- Main: output/orthogonal-operators-positive-definite-exercises-2021/main/results.json, arrays.npz, counts.json
- Main actual process: 743d196d21a649c0afa4161cc20825f3, completed / exit 0. 43 cases, 539 arrays, 2,305 values.
- Initial 6b0170b23de545308e0471147410a2e2 exited 1 while serializing a Rational fact; that fact now serializes to its exact string. No initial numerical package was saved. Use the completed package above.
- Main figures: assets/diagrams/orthogonal-operators-positive-definite-exercises-2021/manifest.json (32 PNG), actual 5675c8387cd441a4b15bb30e3c0103c5 / exit 0.
- Default notebook: notebooks/orthogonal-operators-positive-definite-exercises-2021.ipynb
- Default data: experiments/output/orthogonal-operators-positive-definite-exercises-2021/notebook-default/data/
- Default original: 98816545eb3045c3b4356dc2ad2b320d / actual exit 0.
- Modified notebook: .qa/20261117-eightyfirst-la-exercise-7-4-7-5-2021-notebook-modified.ipynb
- Modified data: experiments/output/orthogonal-operators-positive-definite-exercises-2021/notebook-modified/data/
- Modified original: 40bccf622f754b5d9a8fd853009de5d9 / actual exit 0.
- Both have 47 cells / 23 code cells / 22 parameter cells, 58 editable fields, 25 actual PNG.
- Default 22 cases / 281 arrays / 1,314 values. Modified 22 / 277 / 1,235; all 58 declared fields changed.
- Three packages total: 87 cases / 1,097 arrays / 4,854 values.
- Cell errors and cell stderr are empty in both actual runs.
- The launcher's IPKernelApp warnings are retained in original process output; no source or calculation change was made for them.

## Schema
results.json has schema=1, cases[name]={kind,settings,facts,matrices}.
Each matrices[key]={shape:[rows,cols],data:[[exact SymPy expression strings]]}.
NPZ key is case_name + "__" + matrix_key. Arrays are floating approximations of the same exact matrix; eigenvalue arrays for rotations / nonsymmetric examples can be complex128.
Empty kernel bases retain n×0 shape. They are empty matrices.
All other matrices used by geometric plots are real. Fractions and radicals remain exact in JSON.
Functions return an in-memory packet with SymPy matrices; core.save serializes packets; core.load restores them.
FUNCTIONS has the 22 supported experiment functions. No main/build rerun is needed.

## Notebook controls
Spec: .qa/20261117-eightyfirst-la-exercise-7-4-7-5-2021-notebook-spec.json
Builder: .qa/20261117-eightyfirst-la-exercise-7-4-7-5-2021-notebook-build-execute.py
Setup is cell 1, and editable code cells are 3,5,...,45. Notebook metadata.lesson.controls maps each cell to kind and parameter variables.
Setup embeds CORE_SOURCE and FIGURE_SOURCE, creates PACKETS / CONTROLS, and sets OUT to a local experiment directory.
remember replaces one named packet and writes the current packets. Names have no prefix-deletion logic.
For peer execution, use a separate OUT and notebook copy; run setup and the intended changed cells.
Three controls show two figures: symmetric_parts, gram, spectral. Others show one.
Saved report: sources/notes/20261117-eightyfirst-la-exercise-7-4-7-5-2021-notebook-{default,modified}-run.json
Saved text: same prefix -notebook-{default,modified}-text.json
PNG: same prefix -notebook-{default,modified}-images/cell-NNN-XX.png

## Mathematical contracts
- Scalars are finite real numbers, including exact fraction / radical strings.
- orthogonal(Q,x,y) accepts any real square Q and reports whether it is orthogonal.
- norm_tests(A) checks e_i and every e_i+e_j against AᵀA.
- reflection(W,x): W has independent columns; [] means the zero subspace in the dimension of x. Full space is allowed.
- rotation(a,b,x): a,b not both zero; Q uses rational circle parametrization.
- basis_map(V,W,x) requires both bases orthonormal; basis_images(T,V) allows arbitrary square T and orthonormal V.
- coordinate_orthogonality(Q,B): Q orthogonal, B any invertible basis; preserve MᵀGM=G.
- symmetric_parts(C,x) accepts a real square C. C may be nonsymmetric; the signature belongs to S=(C+Cᵀ)/2.
- quadratic(A,x) uses a real symmetric A. Classifications include positive/negative definite, positive/negative semidefinite, indefinite, and zero.
- quadratic_family(a,b,c,x) uses A=[[a,b],[b,c]]. Complete-square branch needs a≠0; a=0 still computes the quadratic and spectrum.
- congruence(B,S,x) requires B positive definite. S may be singular; classify SBSᵀ accordingly.
- inverse_pd / weighted_norm require positive definite symmetric A.
- gram(A,x,y): A is m×n; x in R^n, y in R^m. Separate full-column and full-row conditions.
- gram_regularized accepts alpha≥0.
- spectral* use an orthonormal U and real values. Power is a nonnegative integer; power 0 is I including zero eigenvalues.
- spectral_root uses real_root(value,3), including negatives and zero.
- polynomial coefficients are ordered highest degree to constant; one coefficient produces a₀I.
- spectral_characteristic uses det(A-tI).
- repeated_projectors accepts any orthogonal H, reporting whether H commutes with D and whether the operator is unchanged.
- unit_projection accepts any nonzero u; P=uuᵀ/(uᵀu).

## Source reading and provenance
sources/notes/20261117-eightyfirst-la-exercise-7-4-7-5-2021-author-source-reading.json (19 PDF native, 50 embedded PNG native, 19 PPT / 132 OMML / 1 substantive note).
sources/notes/20261117-eightyfirst-la-exercise-7-4-7-5-2021-author-source-semantics.json has complete text and formula semantics.
sources/notes/20261117-eightyfirst-la-exercise-7-4-7-5-2021-root-source-preparation.json and -root-official-numerics.json.
PDF/PPT IDs la2021-7-4 and la2021-7-5.
Selected official pages: sources/notes/20261117-eightyfirst-la-exercise-7-4-7-5-2021-selected-pages.json (17 non-title pages).
Primary recording legacy-la2021-fall-t02-r025-1 is blocked (official Drive viewer/download HTTP404); completed_video_ids must remain [].
QW6uINn7uGk is the existing gradient-optimization application lesson and must not be counted again.
Q53(e) on 7.4 page 6 uses W⊥, restored in original PDF red handwriting.
The ±1 restriction is for real eigenvalues.
The 7.5 page 2 example [[1,1],[-1,1]] has quadratic x²+y² but is nonsymmetric.
The [[1,4],[0,2]] positive-eigenvalue counterexample is an added calculation answering page 5's question.
