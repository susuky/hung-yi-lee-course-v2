# 正交投影：來源閱讀與作者交接

31頁PDF、31張PPT與9則非空備註（8則實質內容）已全文閱讀。161段ASR涵蓋整段83分46秒影片；630候選幀、21張接觸表及16張原尺寸關鍵幀已核讀。原始下載、取幀與轉錄均已取得實際退出碼0。

## 必須在正文講清楚的步驟

### arbitrary-set-intersection

For arbitrary nonempty S the source claims S intersect S-perp={0}; the exact general identity is S intersect S-perp=S intersect {0}. A set excluding zero has empty intersection.

State {0} for subspace W, or explicitly assume zero belongs to S. Give S={(1,0)} as a small example.

### complement-definition

To identify a plane's complement, both subset directions are shown. The converse uses e1,e2 to force the first two coordinates to zero.

Show why checking a basis is enough through dot-product linearity.

### r4-example

u1=(1,1,-1,4),u2=(1,-1,1,2); complement parameters x3(0,1,1,0)+x4(-3,-1,0,1).

Show row reduction, two free variables, basis independence and dot-product verification; exact reference report includes projectors and decomposition.

### dimension-and-union-proof

Use Row(A)-perp=Null(A) and rank-nullity. Oral argument that each z_i separately lies outside W does not establish independence of the whole union.

For a linear combination of both bases equal to zero, place the two sums in W intersect W-perp, force both to zero, then use each basis's independence. Count n vectors and derive existence and uniqueness.

### closest-point-proof

The lecturer corrects the left norm to u-wprime. The final strict inequality requires wprime != w.

Write ||u-wprime||²=||u-w||²+||w-wprime||²; equality iff wprime=w. Explain the right triangle and distance.

### projection-linearity

Complete linearity proof is in PPT notes using uniqueness of W/W-perp decomposition.

Write addition and scalar multiplication separately before introducing its matrix.

### line-projection

The original video derives c=(v dot u)/||u||². Numerical v=(4,1),u=(2,1) and distance2/sqrt5 are in PDF/PPT notes. The generic diagram shows v above the line, but those numerical coordinates put v below it.

Keep original schematic as the symbolic derivation; draw the actual coordinate calculation with w=(18/5,9/5),z=(2/5,-4/5). Identify the numerical example as slide/note material.

### rectangular-c-and-dimensions

C is n by k, usually rectangular. The source class discussion rejects cancelling it using a two-sided C inverse.

Label coefficient vector Rk, projected vector Rn, Gram k by k and projector n by n; derive from normal equations.

### general-projection-proof

C^T(u-Ca)=0 gives C^TCa=C^Tu and P=C(C^TC)^-1C^T.

Include each implication and then show P²=P, P^T=P, imageW and kernelW-perp.

### gram-invertibility

For independent columns C, a^TC^TCa=||Ca||² forces a=0 when C^TCa=0.

Complete the proof before applying the inverse. State independent-column condition exactly.

### plane-example

Plane x1-x2+2x3=0 has basis(1,1,0),(-2,0,1). P=(1/6)[[5,1,-2],[1,5,2],[-2,2,2]] maps(1,3,4)to(0,4,2).

Work out Gram, inverse, projected point, residual(1,-1,2), distance sqrt6 and a second derivation using the normal.

### least-squares-geometry

Closest fitted vector Az is unique in Col(A); coefficients are unique exactly when columns are independent. OLS residuals are vertical in the x-y plot; orthogonality lives in observation space.

Show all minimizers a0+Null(A) for rank deficiency and distinguish the two geometric pictures by clear diagrams.

### constant-input-condition

For C=[1,x], rank drops when all x values are identical. The y values need not agree, although the oral explanation says all data are the same.

Use the precise all-x-equal condition, derive fitted mean y and nonunique intercept/slope relation.

### connecting-rod-example

Source finite decimal data x=[2.60,2.72,2.75,2.67,2.68],y=[2,2.1,2.1,2.03,2.04],pounds. Exact coefficients897/16150 and481/646. Atx2.65 exact fitted value7709/3800≈2.0286842105; rounded source coefficients.056+.745x give2.03025 (slide2.030).

Show data, Gram, rhs, coefficient solve, fitted values, residual orthogonality, SSE4891/6460000 and the effect of rounding. Do not force the exact calculation to equal the slide's rounded path.

### quadratic-example

Five points(0,100),(1,118),(2,92),(3,48),(3.5,7). Exact coefficients[127364,37535,-20310]/1261; SSE46486/1261.

Build columns1,x,x² and show their values; compare exact and displayed101.00+29.77x-16.11x² with roundedSSE5898601/160000.

### degree-and-physics

Lecturer motivates degree2 with projectile motion and measurement error. Higher-degree interpolation fits the observations more tightly, while prediction depends on the chosen model.

Show the concrete quadratic versus interpolation example without turning an illustrative motion model into a claim about unidentified real data; state d+1 distinct inputs for rank of degree-d polynomial columns.

### multivariable-target

Model yA=a0+a1xA+a2xB. The final spoken projection target sounds like xA, but displayed model and derivation require the response vector yA.

Use C=[1,xA,xB] and project yA; add a small fully calculated example.

### backtracking-and-asr

The51 chapter entries contain repeated jumps, including matrix formula before line derivation. ASR has garbled formula tokens, repeated a1 sequence and invented speaker labels.

Select frames by native visual state, not chapter label alone. Reconstruct mathematical prose from source equations and verified derivations.

## 指定作業

官方題單第7頁§7.3：29、31、58、59、62、64、65、66、67、70、71、72、73、74、75、77(c)、79、83；§7.4列None。第1頁要求所有True–False題。舊課程頁記錄5/19公布第三次作業，頁面沒有公開附件。

## 獨立計算

47組、229個值全部通過，精確分數、投影矩陣、連桿回歸與二次回歸的中間結果在`sources/notes/20261116-fiftyfirst-orthogonal-projection2016-peer-source-calculations.json`。原影片數值的四捨五入路徑單獨保留。

## 來源圖的外部連結

原課舊連結回傳404；作者已於Palaeontological Association官方Newsletter58取得MacLeod2005〈Regression4:GoingMultivariate〉印刷44–53頁。作者完整讀10頁文字並逐頁查看10張原尺寸頁，核定課件p31圖來自原文p47 Figure2，20筆資料已精確重算。作者閱讀與勘誤紀錄在同BASE-author-palass-regression4-reading.json/.md；本報告原有root閱讀範圍保留。

## 作者追加：quadratic-column-last-exponent

作者原尺寸核到PDF第29頁v3末項印為x_n^n，二次設計矩陣應為x_n²。此項依作者新核讀記錄，未新增root原尺寸閱讀聲明。
