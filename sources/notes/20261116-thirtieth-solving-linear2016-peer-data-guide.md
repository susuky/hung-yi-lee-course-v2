# LA30 independent numerical entry
Base: 20261116-thirtieth-solving-linear2016
Lesson: solving-linear-equations-2016
Author: /root/resume_sequence_labeling18

## Fixed main results
Program: experiments/solving_linear2016.py
Output: experiments/output/solving-linear-equations-2016/results.json and arrays.npz
Observed original process 3212e321420341f7aed4844fe8af76ec exit 0.
16 input matrices, 79 generic exact row operations; 11 additional operations follow PDF19–25 order.
96 saved arrays / 12,618 values. 169 parameter pairs, 10 coordinate choices (5 valid), 52 floating calculations.
Notebook seed73 fresh cases will be reported separately after actual execution.

## Exact representation
All row operations use fractions.Fraction; exact matrices and each before/after snapshot are strings in JSON.
Each snapshot also saves the coefficients E expressing current rows as combinations of original rows.
An elementary operation is {kind:swap|scale|add,row:0-based,other:0-based,factor:rational string,phase:forward|backward}.
Undo is swap, reciprocal scaling, or negative row addition; each saved step records whether exact undo and E M match.
NPZ arrays are float64 representations of the exact JSON, except the explicitly named floating experiment.

## Main source matrices
small is PDF8; unique PDF18/29; main PDF14/19–26; infinite PDF13/16; inconsistent PDF17 (last column treated as RHS);
dependent PDF31/32; nine_chapters PDF2 plus cited Grcar p783;
stacked and block are PDF27 and28 (pure matrices, no inferred augmented RHS);
ppt34 is an extra matrix in PPT34 absent from PDF.
ref_sample/not_ref are PDF10/11; ref_variant1..3 PDF29; zero is the author's zero-matrix boundary example.

## Important checks
- Manual main trace matches pages19,20,21,22,23,24,25; step6 is REF, step11 RREF.
- General algorithm chooses first, last or largest nonzero remaining pivot within the column; all three routes on main/unique/nine_chapters.
- Solutions are parameterized by nonpivot columns; inconsistent row checked before giving a family.
- main particular (-5,0,-3,2,0), N columns (-2,1,0,0,0),(1,0,0,-1,1).
- Alternate free coordinates x1,x5 give particular (0,-5/2,-3,2,0) and columns (1,-1/2,0,0,0),(0,1/2,0,-1,1).
- 169 integer grid pairs -6..6: exact same x after coordinate mapping; all original equations satisfied.
- Every 2-coordinate choice is tested by determinant of corresponding 2x2 rows of N. Valid: (1,2),(1,4),(1,5),(2,4),(2,5).
- PDF32 has two wrong printed expressions; current PPT32 was corrected. The true family is t*(-2,1,1,0).
- PDF28 diag(R,R) has an intermediate zero row. Moving row order [1,2,3,5,6,7,4,8] gives the actual RREF.
- Coefficient-only row operation example: [1,1|3;1,-1|1], good second row [0,-2|-2], bad [0,-2|1].
- Zero scaling example drops a constraint; (0,10) then passes the retained equation but original second residual is -30.

## Floating experiment
A=[[epsilon,1],[1,1]], b=[1+epsilon,2], true x=(1,1).
epsilon=10^-k for k=2..14; float32 and float64; first pivot vs partial pivot.
Both arithmetic arrays are explicitly cast to the chosen dtype.
Report solution error against (1,1); residual recomputed in float64 against original A,b; condition number in float64.
Floating cancellation examples are author experiments. No theorem about universal numerical stability is inferred.

## Source reading and exports
Full ASR82 cues and supplement41 cues; official PDF33 pages; PPT34 slides/13 substantive notes.
Official text: sources/text/la2016-solving-linear-v2.json and -pptx.json (math_text added).
PPT32 and34 native: assets/slides/la2016-solving-linear-v2-pptx/page-032.png and page-034.png.
All33PDF pages, both PPT exports, Grcar p2 and8 already native read by author.
