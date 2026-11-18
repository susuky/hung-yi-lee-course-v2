# Structured Prediction / Gibbs 2017 作者交接

- Draft: sources/notes/20261115-twentyfifth-structured-gibbs2017-lesson.json
- Reading: sources/notes/20261115-twentyfifth-structured-gibbs2017-reading.json
- Notebook: notebooks/20261115-structured-gibbs2017.ipynb
- Native: sources/notes/20261115-twentyfifth-structured-gibbs2017-native-review.json
- QA: sources/notes/20261115-twentyfifth-structured-gibbs2017-author-qa.json
- Independent numerical peer: sources/notes/20261115-twentyfifth-structured-gibbs2017-peer-numerical.json

90 節；24 MC＋48 開放題；87 張正文圖（57 原幀、24 實算、6 官方／論文）；Notebook 41 格／20 code／14 PNG。
來源：兩片 7,372.568 秒、251 段全文；119 頁官方 PDF、66 PPT 與 30 notes；4 篇原論文 57 頁。
12 次實際訓練（9 主＋3 Notebook）、20 組選模估計、54,987 次非零更新。9,499 組／51,008,696 值獨立核算通過。

## 互審重點

- 原片 w=0 投影片把分數寫成特徵為零；正文依內積修正。
- Perceptron 的 cosine 下界隨更新次數上升，實際夾角不必逐步縮小；保留 51 步反例。
- 固定順序 sweep 保留目標分布但不需 detailed balance；全部依舊值同時更新的穩態 TV=0.351367。
- Metropolis 拒絕步重複計入；接受序列的 jump chain 另乘狀態離開率。
- Karpathy 實際為 Metropolis，接受式對應 J/2、Jb/2；原頁名稱與完整係數式分開說明。
- 主長鏈以整輪 K 的累積機率取下一狀態；Notebook 另逐座標保存 6000 sweeps。
- 五種權重估計共用 test 精確推論；原／平均參數共用訓練軌跡。
- 保留 Notebook seed73 Gibbs 平均權重像素 68.826% 低於輸入 69.857% 的負結果。
- 數值 peer 對兩個未選中 epoch 的數學平手另以整數分子及原 BLAS 次序核對，既有結果全保留。

## 整合

- 正式 lesson 與共享 catalog/routes 尚未修改；root 互審後整合。
- 第一支是 2017 春 Structured 課；Gibbs 原錄製日期未確認，標示為 2017 春課程採用錄影。
- 官方課表未列此列專屬作業；72 題與實驗是本篇設計。
- 官方圖清單包含 3 張 PDF 原頁與 3 張原論文局部圖，請一併納入官方／原始資料圖統計。
- Karpathy 文章沒有確認公開年份，source 不填年份。
