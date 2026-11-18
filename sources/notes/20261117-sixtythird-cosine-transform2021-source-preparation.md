# Cosine Transform 2021 — source handoff

The primary lecture, all 34 PDF/PPT pages and notes, both original code files, their data and six output/input images, and the teacher-linked Computerphile supplement have been read. Detailed machine-readable evidence is in the sibling source-preparation.json.

## Starting point

Build a lesson the reader can use to make freq.png, f1.png, f3.png and reconstructed.png. Start with those outcomes, then explain the operations that produce them. Use natural Taiwan Traditional Chinese, the mandatory im-human/video-to-illustrated-lesson skills already applied, complete worked answers and a genuinely executed editable notebook. Preserve original source versions and distinguish original examples from new teaching examples. Do not touch shared catalog/routes/docs. Do not add any hashes or integrity mechanisms.

Primary ID: cosine-transform-homework-2021. Claim BASE: 20261117-sixtythird-cosine-transform2021. Course row la2021-fall-t12-r005, 2021/11/05, TA 林冠廷.

## Sources and exact records

- Main video EoG-PiHAhHI: 2215.230 s, 1280×720. Full 69-cue local ASR at sources/transcripts/EoG-PiHAhHI.local-asr-medium.json. Speech begins 80.05 and ends 2185.58; opening/closing are setup and farewell. 278 candidates, 10 contacts, 31 selected original frames all read at native resolution.
- Main selected frame list: sources/notes/20261117-sixtythird-cosine-transform2021-selected-frames.json. Assets are assets/frames/EoG-PiHAhHI/t<seconds*1000>.png. Seconds: 96,184,296,424,576,760,832,904,1008,1056,1104,1152,1176,1208,1248,1320,1360,1456,1608,1656,1688,1720,1760,1808,1840,1864,1896,2000,2048,2088,2128.
- 34-page sources/pdf/la2021-cosine-transform.pdf; 34-slide sources/pptx/la2021-cosine-transform.pptx. All text/notes in sources/text/la2021-cosine-transform.json and -pptx.json. All native pages in assets/slides/la2021-cosine-transform/page-001.webp through page-034.webp, 1920×1080. 20 nonempty notes comprise 19 page-number placeholders and one substantive p7 note: orthogonality gives inverse=transpose.
- Exact real repository appears in the video at 2048/2128 s: https://github.com/DanielLin94144/Linear_Algebra_2021fall_Hw3. All 10 current files are under sources/code/la2021-cosine-transform-official/. Its current README says 2023 Fall; the repository identity and the displayed output are directly confirmed in the 2021 recording.
- The unrelated older LinearAlgebraLee/HW3 is preserved separately as sources/code/la-cosine-transform-legacy-hw3. Its two-component example helps identify the stale p14 screenshot; never label that code the 2021 starter.
- Primary numerical report: sources/notes/20261117-sixtythird-cosine-transform2021-source-exact.json, 18 groups, actual process 07c749aa81bf458890990e9371b39c7d exit 0. It includes the original full image's first 8×8 block and coefficients.
- Completed original starter copies are in .qa/20261117-sixtythird-cosine-transform2021-official-completed/{p1.py,p2.py}; both CLI runs actual 0. source-arrays.npz contains signal, coefficients, selected indices, f1/f3, image, full float reconstruction, generated and expected PNG arrays, Q_table. All four generated PNGs were read natively.
- Original Colab file 1T-kFh-myo282WfRaELWb0RSajtI8zWph: direct download 404 and browser ERR_BLOCKED_BY_CLIENT. Its demo and repository were recovered from the video, but the full ipynb file is unavailable. Keep that precise source status.

## What the primary sources actually say

PDF p3 signal→sampled vector; p4 basis coefficients; p5–6 Fourier intuition; p7 DCT-II orthonormal basis; p8 frequency columns; p9 coefficient mask; p10 filtering/energy compaction; p11 two problems; p12 code/data; p14 input; p15 TODO; p16 spectrum; p17 f1/f3; p18 CLI; p19 scoring; p21–23 2D transform; p24 JPEG pipeline; p25 TODO; p26 starter-code scope; p27 reconstruction; p28 CLI; p29 scoring; p30 NumPy; p31 historical deadline; p32 plotting utilities; p33 magnitude FAQ; p34 Q&A.

At 1987–2140 s the TA additionally demonstrates mounting Drive, changing into drive/MyDrive, cloning the repository, changing into its folder, editing p1.py, running both commands and saving edits. The source-program printout at 2088 s is exactly 0.15071487426757812, reproduced locally.

Main basis: B[n,0]=1/sqrt(N); B[n,k]=sqrt(2/N)*cos(pi*(n+.5)*k/N) for k>0. n is row/time; k is column/frequency. x=B a, a=B.T x. In 2D with rows M and columns N: A=B_M.T X B_N; X=B_M A B_N.T. For square images both B are identical. Source 1D function signatures are CosineTrans(x,B), InvCosineTrans(a,B); 2D uses B FIRST: CosineTrans2d(B,I), InvCosineTrans2d(B,a).

The original test.txt has 1000 points beginning 5.0,1.88255336516431,0.6488714368949845,2.1409423945426465. It numerically equals the sum of ordinary cosines with discrete Fourier bins [40,67,102,280,355]. The p14 input screenshot begins 2.0,1.8070437228,... and exactly matches the older TWO-component cosines (10 and 100); the lecture's actual five-component input is the current repository file and p16 figure.

Following the assignment's rule, find five largest absolute DCT coefficients, then sort their INDICES:
indices [80,134,204,560,711];
signed coefficients [22.184359136160737,21.867164810529793,21.222434973812803,14.253233715671486,-12.816871485214154].
Use indices 80 and 204 for f1 and f3, respectively, and retain the signs when masking. Ordinary zero-phase sampled cosines and the DCT half-grid basis distribute energy differently; the high-frequency source component at Fourier bin 355 gives its largest DCT coordinate at 711. Make that distinction through an actual worked example, not a vague warning. A fresh exactly-on-basis example can show perfect coordinate recovery separately.

The original 512×512 gray image is processed in 8×8 blocks. Subtract 128, apply DCT, quantize with np.around(DCT/Q), dequantize by multiplying the SAME Q, inverse transform, add 128. Original QF=70 and source scale=(200-2*QF)/100=0.6. The printed 0.15071487426757812 is the fraction of nonzero coefficients. Record file bytes separately if discussing file size. Both expected/current reconstructed PNGs differ at most 2 intensity levels.

Actual Windows execution findings: NumPy 2.5.4 has no np.float; only the runnable copy changes .astype(np.float) to .astype(float). OpenCV failed on the Chinese absolute input path; project-relative paths work with original starter code. cv2.imwrite warns about converting float depth to 8-bit; teach explicit final rounding/clipping/casting when writing the reader's solution, and keep the original copy's warning in evidence. The source CLI expects p1.py input.txt output_dir and p2.py input.png output_dir.

Historical deadline: original video 1840 s says 2021/11/19; current PDF p31 says 2021/11/26. The later Q&A discusses a possible one-week extension. Use the current PDF date when documenting historical submission info, with the source version clear.

## Teacher-linked Computerphile supplement

TA explicitly recommends Q2aEzeMDHMA on p24 and at 1456 s. Full creator captions: sources/transcripts/Q2aEzeMDHMA.en.json, 192 cues, 0.22–911.24 s. Original media 911.406 s, 1920×1080. 115 candidates and 4 contacts fully read. Eight original native frames at 216,336,376,432,600,624,680,720 s have been copied to assets/frames/Q2aEzeMDHMA/tXXXXXX.jpg. List: sibling -computerphile-selected-frames.json.

Full supplement numerical reconstruction: sibling -computerphile-source-exact.json; executable .qa/20261117-sixtythird-cosine-transform2021-computerphile-source-exact.py; actual process 6cb5f07b4e284f3bbdfe68aa09b5646c exit 0.

This source has its own 8×8 input, read exactly from native 336 s. The report preserves all 64 input numbers, centered values, basis, DCT, quantization table, nine nonzero quantized values, dequantized matrix, reconstructed floats/rounded pixels, and zigzag order. Its mean is 81.796875; centered DC=-369.625. Reconstructed first row is [67,62,55,50,47,48,51,53], exactly matching the visible output. MSE after rounding is 10.078125.

Crucial source detail: Computerphile's displayed quantization table is the TRANSPOSE of the layout in the TA's p2.py. Use the source's own table for this worked example. Its quantized top-left 4×3 block is [[-23,-2,0],[-21,4,2],[6,1,0],[1,-1,0]] and all other entries zero. Dequantized top-left includes -368,-24 / -231,48,26 / 60,14 / 16,-19. The zigzag begins [-23,-2,-21,6,4,0,0,2,1]. This fully reproduces the shown source, so no need to estimate pixel tables visually.

Useful supplement teaching links: RGB→YCbCr and optional chroma subsampling; 64 spatial basis patterns; subtract/add 128; DC/AC; quantization as divide-and-round; changing table scale; zigzag exposes zero runs; decode with stored quantization tables; images whose detail is text/checkerboard concentrate more useful energy at high frequencies. Explain the operations with their effects. Keep DCT and quantization causal roles explicit through equations and calculations.

## Suggested mathematical/teaching coverage

Use actual worked N=2 and N=4 transforms, finite-sum orthogonality (not the continuous-integral shortcut in p7), Parseval, DC/mean, coefficient sign and amplitude normalization, frequency in cycles/sample (Hz only after giving sample rate), mask/projection and reconstruction error, exact sparse fresh signals and off-grid leakage, transpose/broadcast direction, 2D row/column order with a rectangular example, outer-product basis images, 8×8 full quantization, table scale vs quality, loss concentrated at quantization, signed numeric type and final pixel encoding, original command-line outputs, and an image/text counterexample.

The generated notebook and figures should let the learner vary N, selected indices, signed weights, off-grid frequency, image/block content, masks, and quantization scale and see numerical consequences. Reuse existing source reports instead of rerunning download/ASR/source preparation. Root handles shared integration and browser work.
