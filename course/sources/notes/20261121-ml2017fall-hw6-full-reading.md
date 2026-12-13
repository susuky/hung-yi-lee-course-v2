# HW6 原題與閱讀路線

本篇對應李宏毅 ML2017 Fall 的 HW6「Unsupervised Learning & Dimension Reduction」。內容按人臉 PCA、中文詞向量、圖片分群三部分安排，接原題介面、報告、評分，再以 16 組小算例與可執行 Notebook 展開。

## 原作業來源

| 來源 | 實讀範圍 | 本地檔案 |
|---|---|---|
| 官方作業頁 | 全文及更新紀錄、所有連結盤點 | ../html/ml2017-fall-hw6-page.html |
| 現行 Google 簡報 | 34 頁全文、全部圖像 contact sheets、19 頁逐張原尺寸（18 張採用圖及第 4 頁）；全部 PPTX notes 與超連結 | ../pdf/ml2017-fall-hw6-slides.pdf；../pptx/ml2017-fall-hw6-slides.pptx |
| 2017 保存 PPTX | 34 頁逐頁文字比對；六頁差異全文 | ../pptx/ml2017-fall-hw6-thtang.pptx |
| 官方 Notebook | 全 7 格程式及 50 輪已保存訓練輸出 | ../code/ml2017-fall-hw6/HW6.ipynb |
| README／parser.py | 兩份全文；parser 作來源閱讀 | ../code/ml2017-fall-hw6/ |
| Report Template | 全 1 頁文字與原圖，A4＋B3＋C3 共十題 | ../pdf/ml2017-fall-hw6-report.pdf |

官方入口：https://ntumlta.github.io/2017fall-ml-hw6/  
課表：https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML17_2.html  
官方程式：https://github.com/ntumlta/2017fall-ml-hw6

本列公開教學來源是投影片與 Notebook。課表／作業頁未列出對應 TA 錄影，因此本篇來源映射以頁碼、附註和程式格為準。

## 2017 版與現行版

現行 Google Slides 的第 23、25、28、30、33、34 頁行政文字有後續學期修改。2017 保存版：
https://github.com/thtang/ML2017FALL/blob/master/hw6/ML2017Fall_HW6.pptx

兩版其餘頁的正規化文字一致。講義沿 2017 版的 ML2017/hw6、hw6.sh、[HW6]、ntu.mlta@gmail.com 與原表單；現行原圖保持本來畫面。第 29 頁唯一非空 notes 為「4->分類問題」，保留於逐頁資料。

TA hours 另外一份 Google 簡報入口為 https://docs.google.com/presentation/d/1TBFjWJcOecIt29vZLUKOYm5me7ZmfeOl9tYh3xWV9Kw/edit 。本次 PDF／PPTX 匯出均回 HTTP 401，閱讀紀錄將它列為獨立來源入口，正文依上表已讀檔案撰寫。

## 三部分資料

### A：原人臉

使用原簡報內實際超連結取得的 Aberdeen.tar.gz，共 415 張 600×600×3 圖片，數字檔名 0–414；原檔全數保留。投影片可見文字中的舊 Drive ID 和實際 hyperlink 不同，取得紀錄兩者都有保存。

- 實際下載連結：https://drive.google.com/file/d/1IfPN_emmgGKZVqACjNj8fymDqwsDECyJ/view
- 來源資料夾：sources/data/ml2017-fall-hw6/faces/Aberdeen/
- 全原始像素的獨立比較發現 0.jpg／64.jpg、137.jpg／352.jpg 兩對完全相同；維持 415 列計算，中心化矩陣秩為 412。
- 前四方向的 EVR、全部 scores、六組重建及尾端零方向精度均有保存。

### B：原語料

原題由 TV Conversation、Chinese QA、Listen & Translate 的訓練文字整理 578,810 句。讀入全部句子，以繁體 jieba 詞典斷出 3,996,053 tokens，min_count=5 得 31,428 詞，從頭訓練五輪 SGNS。

- 原 all_sents.txt：https://drive.google.com/open?id=1E5lElPutaWqKYPhSYLmVfw6olHjKDgdK
- 繁體詞典：https://github.com/fxsjy/jieba/raw/master/extra_dict/dict.txt.big
- 保存每句斷詞、詞頻、模型兩張表、21 組近鄰、7 種投影與固定 1,024 組診斷。
- gensim 的訓練 log 是累計監看值；固定診斷則以初始／最終向量計算同一批問題。

### C：原題與公開教學實驗

原題 image.npy 有 140,000×784，test_case.csv 有 1,980,000 組配對，visualization.npy 有 10,000×784。原題檔案、F1、原 Notebook 的 split／KMeans 資料流、報告與 shell 介面均逐項保留。

本次 Kaggle metadata 確認競賽 ID 8082；資料清單端點回 HTTP 401。本篇實算採公開 MNIST 與 Fashion-MNIST：120,000 張 train pool，110,000 fit＋10,000 validation，另 10,000 test heldout。固定抽取 20,000 組非自身配對。fit 不讀來源或配對標籤。完整原始 IDX、教學 split、訓練順序、權重、首步與預測都收入實作包。

MNIST 原入口：http://yann.lecun.com/exdb/mnist/  
本次沿用已保存的原始 train/test images IDX gzip，讀取兩份完整圖片陣列；來源紀錄見 20261121-ml2017fall-hw6-full-mnist-source.json。

Fashion-MNIST 作者來源：https://github.com/zalandoresearch/fashion-mnist  
原題檔案可直接交給 cluster_pipeline.py 的 fit／predict，依同份圖片的保存 transform 作答。

## 延伸原典與文件

| 原典 | 本篇實讀範圍與用途 |
|---|---|
| Mikolov 等，Distributed Representations of Words and Phrases and their Compositionality，2013 arXiv v1 | PDF 1–4；skip-gram、Eq4 negative sampling、p4 的 unigram^0.75 與 subsampling。包內 tf2017-word2vec-negative-sampling.pdf。 |
| van der Maaten／Hinton，Visualizing Data using t-SNE，2008 | PDF 1–8；條件機率、perplexity、對稱 P、Student-t Q、crowding、KL 與梯度。包內 ml2023-hw11-tsne2008.pdf。 |
| NumPy SVD 文件 | U／s／Vh 形狀、full_matrices、奇異值平方與共變異數特徵值。 |
| gensim Word2Vec 文件與實際 4.4 模型 | SGNS、window、min_count、negative、ns_exponent、sample、shrink_windows、保存模型。 |
| scikit-learn TSNE／KMeans 文件 | perplexity、初始化、learning_rate、迭代；KMeans 的初始化次數、inertia、predict。 |

原論文完整檔案隨包供延伸閱讀，上表精確列本篇使用範圍。所有公式以相應頁碼或本篇可執行小算例連回來源。

## 獨立覆核與使用

四份數值報告分別核人臉、完整語料、16 組手算與教學分群，均由另一位審閱者另寫計算式。內容報告核全部 78 節、40 題與 32 張採用圖。Notebook 另有完整執行紀錄及獨立可攜執行報告。

開始操作請讀 assets/labs/hw6-2017fall/README.md；所有教學圖與完整題解也在 lesson.html。
