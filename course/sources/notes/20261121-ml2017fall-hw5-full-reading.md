# 2017 Fall HW5 來源閱讀與版本

## 正式入口

- 課程：[2017 Fall Machine Learning](https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML17_2.html)。保存頁面 sources/html/20261115-twentyfourth-ml-introduction2017-legacy2017.html 第204行記錄 2017/12/08 HW5；第228行另列12/15手把手排程。
- 作業：[NTUMLTA/2017fall-ml-hw5](https://github.com/NTUMLTA/2017fall-ml-hw5)，本篇完整讀 master index 的正文、公告、所有連結；2017/12/14 公告提供 TA code 投影片。
- 本篇 lesson ID：ml2017-fall-hw5-recommendation；主作業 row 提案：ml2017-fall-original-hw5。12/15 手把手排程保留為獨立歷史列。

## 本篇實際閱讀

| 來源 | 實讀範圍 | 本地原檔 |
|---|---|---|
| 原作業 Google Slides | 全36頁文字、36張原頁；PPTX全36張正文／外連與3份非空附註（7、17、29） | sources/pdf/ml2017fall-hw5-recommendation.pdf；sources/pptx/同base.pptx |
| 2017保存版PPTX | 全36張正文／附註與目前匯出逐頁比對；去除空白後一致 | sources/pptx/ml2017fall-hw5-recommendation-archived.pptx |
| TA Hour | 全16頁文字及原頁；第11–15頁嵌入程式逐行讀取；PPTX無非空附註及外連 | sources/pdf/ml2017-fall-hw5-ta.pdf；sources/pptx/同base.pptx |
| Report模板 | 全1頁六題與所有Collaborators欄 | sources/pdf/ml2017-fall-hw5-report-template.pdf |
| 模型上傳教學 | 全文與11張原截圖；GitHub Release、Dropbox兩條流程 | sources/html/20261121-ml2017fall-hw5-full/upload-model.html |
| t-SNE 原論文 | PDF第2–9頁：conditional affinity、熵／perplexity、symmetric P、crowding、Student-t Q、KL梯度與Algorithm1 | sources/pdf/root-tsne-original-paper.pdf |
| Keras 2.0.8 | Embedding、Add、Concatenate、Dot、Flatten、Dense、RandomNormal、Glorot uniform、SGD的對應class／函式；逐檔行範圍在source-reading.json | sources/code/20261121-ml2017fall-hw5-full/ 及另列的原版本檔 |
| scikit-learn TSNE | n_components、perplexity、init、learning_rate、max_iter、random_state定義 | 原始官方文件連結列於講義來源 |

原指定 Medium t-SNE 文章的網址保留在 acquisition 記錄；本次回應狀態為410／403，正文的t-SNE公式與實作解說引用上表實讀的原論文與官方文件。

## TA 程式

- ta-models-keras208.py：第11頁 MF、第12頁 DNN 的程式轉寫，另補必要 import 及函式名稱。
- ta-embedding-and-tsne-original.py：第13頁取權重與 np.save；第14頁 bh_sne；第15頁 sklearn TSNE。
- 原 MF latent_dim=6666，DNN=7777；這是原碼實際預設。七筆實驗明列改為 d=2。
- 原 MF 無顯式全域平均，含 user/movie bias；原 DNN 為 concat→150→50→1，無另外的 user/movie bias。
- Keras 2.0.8 的 SGD 預設學習率0.01、momentum0；原碼 random_normal 向量採標準差0.05。Dense 使用原預設 Glorot uniform、bias0。
- 本篇 tiny 採現代 PyTorch 的浮點64抽樣與SGD重現上述操作；完整資料沿用另有固定配置的 PyTorch 模型。兩者的架構、初始化與輸出各自記錄。

## 原圖中的幾個讀法

1. 主稿第6頁上式以電影向量作列，因此寫 UVᵀ；下方網路圖把右矩陣畫成 d×電影數。講義固定列／欄形狀再推乘法。
2. 第7頁的 loss 只加第5頁七個有評分的位置，五個缺值保留缺值。
3. 第19頁使用「準確率」一詞，第17頁明定實際指標為 RMSE。
4. 第29頁指向DNN／作圖的舊頁碼，在此36頁匯出版實際為31／32頁。
5. 取 embedding 的 squeeze 在單一列／單一維時會壓掉軸；正文與小例直接列shape。
6. 主投影片要求中文 Report；原模板允許中英文並強烈建議中文，本篇範例採繁體中文。
7. 第23／36頁指向標作ML-HW3的模型上傳教學，這裡沿原連結解釋相同檔案分發步驟。
8. 原官方 index 的 HTML comment 留有HW4 sentiment RNN連結；已讀該頁16個code blocks，按實際內容記作HW4歷史連結。

## 資料與實驗

原課 train/test 保存來源為 machineCYC/2017MLSpring_Hung-yi-Lee 的 HW5/01-Data/。其資料筆數、欄位及主投影片日期對應2017 Fall。課程資料與上游 MovieLens 各自保留自己的 UserID；不跨版本合併使用者索引。

- 課程已公布 train.csv：899,873筆評分；本次固定719,898／89,987／89,988。
- 原作業 test.csv：100,336筆，依原順序和 TestDataID 寫出預測。
- movies.csv／users.csv：保留雙冒號、Latin-1文字與ZIP字串。
- MovieLens原始檔來自 https://files.grouplens.org/datasets/movielens/ml-1m.zip。
- 既有39組完整資料訓練共136,380次更新。沿用 sources/notes/20261115-twentyfifth-matrix-factorization2017-peer-review.json 的獨立結果；本篇新增 NumPy reader 重推39×2個 selected/final test。
- 新增16組手算：sources/notes/20261121-hw5fall-independent-numerics.json 已逐數值、梯度核對。
- 新增七筆 MF／DNN 各2,000步，保存初始／首步／最後權重、所有逐步loss、首步梯度及完整12格預測。
- 電影投影：原32維向量、MovieID、標籤、600點二維座標與每筆鄰居保留率都保留在 movie-projection.npz／json。

## 交付與對照

完整逐頁與段落對應見同prefix的 coverage.json；所有入文圖見 figures.json。source-reading.json 記精確閱讀範圍與原尺寸圖；author-readback.json 記正文、題目、Notebook與Report讀回。

Notebook預設51格／25code／11圖，會重新推論與產生圖。六題已填範例為 assets/labs/hw5-2017fall/Report.pdf。程式、資料、原頁與講義在完整ZIP中維持目錄關係。
