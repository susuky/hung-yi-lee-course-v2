# 機器學習導論 2017：作者交接

已完成兩支原片、75 節、27 題互動題、48 題開放題與76張正文圖。Notebook44格22程式格、16圖全數執行；40主模型191,000次更新，另兩個fresh模型1,500次更新。

- 草稿：sources/notes/20261115-twentyfourth-ml-introduction2017-lesson.json
- 閱讀：sources/notes/20261115-twentyfourth-ml-introduction2017-reading-progress.json
- 圖像：sources/notes/20261115-twentyfourth-ml-introduction2017-native-review.json
- 數值：experiments/output/machine-learning-introduction-2017
- Notebook：notebooks/20261115-machine-learning-introduction2017.ipynb
- 作者 QA：sources/notes/20261115-twentyfourth-ml-introduction2017-author-qa.json

## 互審重點

- 2017 upload/deck match; recording dates unknown. Official row has two videos, both fully covered.
- Month split occurs before window construction; each month supplies only the first20 contiguous days, no crossing months/splits. Five-hour variants share nine-hour target timestamps.
- NR occurs in rainfall and becomes0; original negative numbers retained. Original TA parser reconstructed915624 input values exactly.
- SSE-to-MSE lambda relation uses N=3768. Raw-unit penalty includes bias via A; do not confuse it with standardized-coefficient ridge.
- The ALL9 lambdaMSE=.1 run retains a final objective gap4.93939; selected-checkpoint test and final-objective gap are different recorded quantities.
- All three main MLPs and freshseed73 lose to linear and persistence here; keep those results.
- Nearest-neighbor training RMSE sqrt(9/3768) comes from one identical-input/different-label tie, not a perfect zero.
- Random-split nearest-neighbor RMSE9.88512 is worse than future-month9.11096, despite942/942 overlap and936 target-time overlap; retain the actual direction.
- Logistic labels>=30 are an authored teaching threshold; confusion708/37/56/141 and CE are saved.
- Short ASR misses model/loss words; burned captions at48/50 seconds were read.
- Original report formula is an image containing SSE; original Adagrad gradient constant2 cancels under stated conditions.
- All76 adopted figures and16 notebook outputs individually read; metadata image dimensions resolved from actual files.
- Do not rebuild after peer edits. Synchronize draft,9parts,metadata,selected and exercise source as needed.
