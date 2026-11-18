# Matrix inverse 2016 — fixed data entry

Author script: experiments/matrix_inverse2016.py
Main output: experiments/output/matrix-inverse-2016/main/results.json and arrays.npz
Main invocation used seed 34. Process 8752c346e4804f86bd5d977bf7420835 was observed completed, exit 0.
457 arrays / 20,304 scalar values; 103 saved row operations. There is no training or benchmark in this run.
Read saved outputs; do not rerun the author main for an independent review.

## Representation and independent checks

Most mechanisms use Python Fraction from exact integers or decimal strings, stored in results.json.exact as strings. NPZ is the corresponding numeric display data. Real float32/float64 experiments retain their dtype and record the exact rational interpretation of the stored values.
The exact reducer scans only the original coefficient columns; it carries the entire RHS and P along. P accumulates by left multiplication. Nullspace bases use one unit free coordinate at a time.
Row operation indexes in JSON are zero-based. states include the initial augmented matrix. P_states include the identity. The elementary array has one E per operation.
A zero-length list of operations is valid for identity / zero matrices.

## Original source mechanisms

basic: A=[[1,2],[3,5]], inverse=[[-5,2],[3,-1]], b=(4,7), x=(-6,5). Grids are mapped and recovered.
rectangular: A=[[1,1,0],[1,2,1]], C0=[[2,1],[-1,-1],[0,2]], z=(1,-1,1).
Cmin=A^T(AA^T)^-1=[[1,-1/3],[0,1/3],[-1,2/3]].
The 25 right inverses are C0+z(alpha,beta), alpha,beta=-2,-1,0,1,2. Check AC=I2, CA idempotent, (CA)z=0.
For b=(1,2), x0=(4,-3,4), x(t)=x0+t z, norm squared=3t^2+22t+41.
Analytic minimum t=-11/3, xmin=(1/3,2/3,1/3), norm squared=2/3. The separate 161-point plotting grid does not contain the exact minimizer.
Projection probes are fixed four columns. The Cmin projection is symmetric; C0's need not be.

product: A=basic A, B=[[1,1],[0,1]]. Compare inverse(AB)=Binv Ainv with wrong order Ainv Binv. Also inverse-transpose.
elementary: source 3x2 G=[[1,4],[2,5],[3,6]], E1 swaps rows 2/3, E2 scales row2 by -4, E3 adds 2 row1 to row3.
P=E3 E2 E1, inverse P=E1inv E2inv E3inv. Save original and undone matrices.
source43: A=[[1,2,3],[2,5,6],[3,4,8]], exact six operations:
r2-=2r1; r3-=3r1; r3+=2r2; r3*=-1; r1-=3r3; r1-=2r2.
The PDF displays five arrows: its six states correspond to saved indexes [0,2,3,4,5,6].
Ainv=[[-16,4,3],[-2,1,0],[7,-2,-1]].
multiple_rhs applies the same six operations to G above, final X=[[1,-26],[0,-3],[0,12]].
source3 automatic RREF has a different valid ordering from source43; both reach the same inverse.
source_singular3=[[1,1,2],[2,1,1],[1,0,-1]] reaches rank2, with RREF rows (1,0,-1),(0,1,3),(0,0,0).

## Fresh and exhaustive cases

12 seed-dependent matrices: n=2,3,4, four of each. Start at identity and apply saved elementary operations; for j=3 replace the last row by sum of the others. Three random RHS columns are carried. Each construction is explicitly saved.
Other exact cases: source2/source3/source_singular3/identity3/zero3/swap2 and the rectangular classification.
625 2x2 matrices exhaust entries -2,-1,0,1,2. Rank counts: 1 rank0, 128 rank1, 496 rank2.
small2_inverses_with_zero_placeholder is meaningful only where small2_invertible is true; singular entries are placeholders, not purported inverses.
Check the adjugate product exactly for all 625.

## Leontief

C rows are resources consumed, columns are products:
[[.1,.2,.1],[.2,.4,.2],[.3,.1,.1]]
The visible table whose rows are produced products is C^T.
Original video before the break used the untransposed table; the video recap at 3055 seconds already fixes it, consistent with current PDF10.
x_initial=(100,150,80), Cx=(48,96,53), net=(52,54,27).
d=(90,80,60), solution=(170,240,150), consumption=(80,160,90).
L=(I-C)^-1=[[1.3,.475,.25],[.6,1.95,.5],[.5,.375,1.25]].
Unit food response=(1.3,.6,.5). Series sums k=0..60 of C^k d and C^k e1 are computed as Fractions.
Infinity norm bound uses ||C||inf=.8: ||tail after k||inf <= .8^(k+1)/(1-.8) ||rhs||inf.
Plot error_inf_exact is converted from the exact Fraction error ||x*−s_k||inf, not subtraction of rounded approximations. residual_exact separately stores d−(I−C)s_k.
Five shocks and corresponding L responses are saved.
Changing C[0,1] from .2 to .25 yields x=(18050/97,24000/97,15150/97).
First-order delta is (.05*x_old[1]) L e1=(15.6,7.2,6). This is an author extension.
The alternate interpretation using C^T is saved solely to explain the old table mismatch.

## Conditioning / represented values

A_epsilon=[[1,1],[1,1+epsilon]], exact b=(2,2+epsilon), intended x=(1,1).
epsilon=2^-q for q=0,2,4,8,12,16,20,24,28,40,52,54.
Exact kappa_inf=(2+epsilon)^2/epsilon.
For delta b=(0,10^-6), exact changed solution=(1-10^-6/epsilon,1+10^-6/epsilon).
alpha I with alpha=2^-20 has tiny determinant but kappa_inf=1.
For each actual float32/64 A and b, Fraction.from_float records their exact represented values and exact rank / solution first.
Then actual np.linalg.solve and np.linalg.inv(A)@b are called; exceptions are retained as LinAlgError.
At float64 q52, represented A is full-rank but b rounds to (2,2); both methods return (2,0), zero residual for the represented problem, intended-solution error 1.
At float32 q24 and float64 q54, represented A has rank1 and both calls raise singular-matrix errors.
No timing or speed claim is made. The arrays preserve the actual numeric API outputs.

Notebook will use seed73 in a separate directory. Its fixed output path will be supplied after the executed notebook is observed complete.
