# 對稱矩陣與二次型：整合摘要

日期：2026-11-10  
作者：math_lessons  
專案：C:\Users\hpisj\learn_cs\李弘毅class

## 已完成的講義

- ID：symmetric-quadratic-forms
- 標題：對稱矩陣與二次型：找到主方向，讀懂正定性與曲率
- 檔案：content/lessons/symmetric-quadratic-forms.json
- 狀態：ready
- SHA-256：4ca65581801aa3cab6b516312368888f2b1060d3fc9d55d67d548eae5b0a9fcd
- 內容：13 節、10 題附解析、17 張原片關鍵幀、2 張依公式生成的圖。
- 前置：eigenvalues、diagonalization、orthogonal-projection。
- 路線：foundations、linear-algebra；適合接在 diagonalization 之後，PCA/SVD 之前。
- related：eigenvalues、diagonalization、pca、svd-low-rank、gradient-optimization、phoneme-classification-workshop。

從 2x₁²−4x₁x₂+5x₂² 算出主方向，再完整走過實特徵值、相異特徵向量正交、逐塊構造正交對角化、重複根 Gram–Schmidt、座標轉換與譜投影。後半用同一矩陣說明橢圓、PD/PSD 判定、Cholesky、梯度下降步長，最後銜接完整 Hessian 與 Gram/Gauss–Newton 的秩。

## 來源與讀取完成度

官方影片 APYOT2BiQ9c，2021 線代 symmetric matrix，後續年度沿用。全片 3834.102125 秒；本機 ASR 132 段，0.08–3832.75 秒，全段已讀。最後一段為結語，距片尾約 1.35 秒。字幕 metadata 已 reviewed=true 並指向全文閱讀紀錄。

官方 Special Matrix PDF 共 30 頁全文已讀。目錄 ID 沿用 la2023-special-matrix，實際官方 PDF 為 LA_2021/pdf/special matrix.pdf；source/acquisition 保留其年度脈絡。

33 張候選幀，採用 17 張全部以原尺寸個別查看。採用時間：180、420、600、1005、1320、1500、1918、2040、2400、2510、2708、2915、3000、3120、3350、3675、3796 秒。3700 秒已切到下一頁，替換為完整顯示投影關係的 3675 秒。

## 驗證結果

- 數值程式全斷言通過：正交對角化、GS、q=14、投影重建、PD/PSD 端點、GD 三個步長、完整雙線性 Hessian／有限差分、6×128 Gram 秩。
- 427 個數學式以本機 KaTeX 實際渲染通過，HTML 保留完整，62 個本機參照存在。
- root 全文與 10 題數學覆核通過。
- learning_methods 全文、10 題、完整 221 行程式、指定數值、17 原幀與 2 圖覆核通過。
- 10 題答案位置分散為 [1,3,0,2,2,1,3,0,2,1]；逐題正解文字及選項集合不變，解析保留。
- 已查本輪另外 6 篇數學講義，其答案位置原本已分散，未修改。

## 整合入口

| 用途 | 路徑 |
|---|---|
| 作者 production | sources/production/author-math-symmetric-20261110.json |
| 影片／PDF acquisition | sources/notes/author-symmetric-acquisition.json |
| 來源全文讀取與影像紀錄 | sources/notes/author-math-symmetric-20261110.md |
| 數值程式 | experiments/math_symmetric_quadratic.py |
| 數值輸出 | experiments/output/math-symmetric/results.json |
| 原片 | sources/video/APYOT2BiQ9c.mp4 |
| ASR JSON | sources/transcripts/APYOT2BiQ9c.asr.json |
| PDF | sources/pdf/la2023-special-matrix.pdf |
| PDF 文字 | sources/text/la2023-special-matrix.json |
| PDF 圖 | assets/slides/la2023-special-matrix/page-001.webp 至 page-030.webp |
| 原幀 manifest | sources/frames/APYOT2BiQ9c.json |
| 採用原幀 | assets/frames/APYOT2BiQ9c/frame-SSSSSS.webp |
| 橢圓與主方向 | assets/diagrams/symmetric-quadratic-ellipse.svg |
| 正定／半正定／不定圖 | assets/diagrams/symmetric-quadratic-signs.svg |
| 公式與參照稽核 | sources/notes/author-math-symmetric-render-check.json |
| 選項重排逐題紀錄 | sources/notes/author-math-quiz-positions-20261110.json |
| 完整 peer | .qa/learning-methods-symmetric-review-20261110.json |
| 擷取腳本 | scripts/author_acquire_math_symmetric.py |

production SHA-256：5e002e3279a2dd6851e6325bb563535458b34c0ec9110f3adc121a8164264f39。  
peer SHA-256：2654a9b96fb2eab855ff16ba9bc78d449bbaf7d6b8c91609d58047c8f7d243ba。

## 同輪交付的交叉校閱

- MAML：sources/notes/math-cross-meta-learning-20261110.md，18 節與 10 題數學全文、程式／數值核對完成；final 的 anchors 由 root 保留舊路由，正文推導不變。
- Compression：sources/notes/math-cross-compression-20261110.md，19 節、6 題、程式／數值與 16 原幀加 3 PDF 圖核對完成。
- HW2 Hessian：sources/notes/math-cross-phoneme-hessian-20261110.md，指定 6 節、題 7–12、完整 notebook/package/實驗與 5 張相關原幀核對完成。
