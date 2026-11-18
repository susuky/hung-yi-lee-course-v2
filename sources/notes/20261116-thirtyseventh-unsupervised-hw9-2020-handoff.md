# HW9 Unsupervised Learning — author handoff

- Draft: sources/notes/20261116-thirtyseventh-unsupervised-hw9-2020-lesson.json
- Scope: 64 sections, 24 interactive questions, 48 worked open questions.
- Assets: 39 distinct body images — 13 original frames, 2 official pages, 1 paper crop, 22 computed figures, 1 dataset panel.
- Notebook: notebooks/20261116-unsupervised-hw9-2020.ipynb — 43 cells, 21 code cells, 17 actual PNG outputs, 0 errors.
- Training: 4 original models / 6,384 updates; 2 Notebook models / 798 updates. All original runs retained.
- Independent numerical peer: 4,842 groups / 189,413,711 values, passed.
- Author QA: 99 formulas with 0 KaTeX errors or warnings; 67 local references, 18 focusable tables; parts and asset captions aligned.

## Teaching sequence

Original assignment and data → encoder/decoder shapes and real 4,096-dimensional code → MSE reductions and saved checkpoints → centered Kernel PCA and new-point projection → t-SNE probabilities/gradient → mini-batch KMeans and label alignment → clean/denoising paired models → checkpoint and fixed-latent variability → train-fit mapping → reconstruction-preserving channel scaling → full 8,500-image CSV and executable Notebook.

## Results to preserve

The wide lr 1e-4 model selects epoch 11 with 391/500 correct, then ends at 361/500 despite lower MSE. Fixed-latent ten-seed readouts range 70.6–78.6%. Positive channel scaling changes 391 to 382 while reconstruction differs by at most 1.11e-6. Full original train clustering has 4,058/4,442 members. New seed 73 clean/denoise models select epoch 1 with 54.2%/53.8%; epoch 3 gives 51.2%/50.4%.

## Source coverage

Full 469.174-second recording and 16 ASR cues; 14 PDF pages; 14 PPT slides with 0 substantive notes; all 33 original Colab cells; 4 primary papers totaling 58 pages; 6 official API documents. The report-template short URL is unavailable; accessible PDF report requirements are read completely. Original video and current PDF/file version differences are explicit.

## Peer and handoff

- 20261116-thirtyseventh-unsupervised-hw9-2020-peer-numerical.json: passed.
- 20261116-thirtyseventh-unsupervised-hw9-2020-peer-source-review.json: passed.
- /root/resume_sequence_labeling18 owns fresh content peer and final Notebook 5/11 parameter-control improvements. These run only the tiny scatter/t-SNE examples and preserve the training cell.
- Root owns formal integration and UI.
- Use the JSON handoff for all exact paths and source/native records.
- Do not rerun the author assembly script over fresh peer edits.


## 獨立內容互審完成

完整64節／72題、原Colab與新Notebook、兩個可調小例及99公式已通過。Canonical：sources/notes/20261116-thirtyseventh-unsupervised-hw9-2020-peer-review.json。模型與訓練輸出保持；待root正式整合與UI。
