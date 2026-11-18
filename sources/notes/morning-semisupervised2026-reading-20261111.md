# 半監督學習三篇：閱讀與製作紀錄

日期：2026-11-11  
作者：phoneme_workshop  
來源影片：ML Lecture 12: Semi-supervised（fX_guE7JNnY，2016）

## 三篇怎麼分工

- semi-supervised：從兩個標籤與未標註資料的幾何出發，推到 Gaussian Bayes、EM 的責任、平均、covariance 和觀測似然。保留四點手算，再接同一輸入的左右／上下兩種題目。
- pseudo-labeling：從 (0.7,0.3) 追硬目標、固定軟目標與熵的微分路徑；用實跑的逐輪名單與索引 100，說明錯誤如何被加深。
- graph-label-propagation：從中間樣本、近鄰與 RBF 到四節點 W/D/L/P；接固定答案、直接解、隨機漫步、月牙建圖與有限步誤差。

舊稿 9／8／10 個 section IDs 全部保留。新稿為 20／20／24 節，題目 22／24／26 題；每題都有解釋。

## 實際讀到哪裡

作者繁中字幕共 1,255 段，00:02.98–59:59.20，已逐批讀完，包括口頭修正與問答。影片檔原生 960×720，長約 59:58.54；本輪從原 MP4 擷取 45 張原生幀，逐張檢視。沒有用既有放大的 1280×960 幀取代原生畫面。

原投影片 31 頁全文已讀完，六張接觸表涵蓋所有頁面；推導與動畫的關鍵處另以原片整幀核對。既有檔名 ml2020-semi-v3 沿用專案命名，來源仍是 ML_2016/Lecture/semi (v3).pdf。

補充論文讀取範圍：

- Grandvalet & Bengio（2004）：第 1–4 頁，全文共 8 頁。用於條件模型的未標註似然、熵目標及平滑性。第 2 頁公式另看完整頁面。
- Zhu, Ghahramani & Lafferty（2003）：第 1–3 頁，全文共 8 頁。用於 harmonic 系統、固定邊界、連通條件和隨機漫步。第 2 頁公式另看完整頁面。

三篇舊稿與所有舊題已讀；另完整讀 domain-adaptation 15 節、self-supervised 39 節、autoencoder-anomaly 25 節、regularization-dropout 29 節，安排交叉連結。

官方 2016、2017、2019、2020 課程頁均已開啟閱讀。同片在四年度續用。2016 官方定位為 ml2016-fall-t01-r015，日期 2016/11/11；2019 的 Semi 連結位於 4/11 Review Topic。catalog 的某筆 playlist 衍生 context 帶入 Why deep 2016/11/04，本輪採官方課表定位，沒有改 catalog。

## 原片與公式的幾個具體修正

1. EM 均值合併已標註與未標註的加權位置，再除以總有效人數。0、2 與權重 0.5 的位置 4，平均是 1.6。
2. 已標註 likelihood 使用 p(x,y)，依老師口頭補正；未知類別先加總來源，再取 log。
3. Self-training 畫面末行 unlabelled 誤植，選出資料帶偽標籤進訓練集；PDF 已寫 labelled。
4. 軟目標畫面中 30% 那列應為 Class 2，PDF 已正確。
5. RBF 依公式命名；字幕中的 RBM 與相似度誤轉已依上下文處理。
6. 圖能量統一為每條無向邊一次，和對稱 W 的一半雙重求和、fᵀLf 相同。原圖兩配置在此尺度下是 1 與 6。
7. 當下複製同輸入、同參數的固定軟目標，梯度為 0；教師、時點或輸入變化不同時，直接由 p−q 判斷更新方向。

## CPU 實驗讀法

程式：experiments/morning-semisupervised2026-examples.py  
結果：experiments/output/morning-semisupervised2026/results.json  
陣列：experiments/output/morning-semisupervised2026/data-and-models.npz

執行成功，exit 0。fit 與 evaluate 約 0.48 秒，繪圖另計。seed=20161111、CPU float64。

左右群：L=2、U=400、獨立 T=1,000。fit 函式只接 XL/yL/XU；U 的 oracle 真值與 T 的真值在訓練後評分。兩個語意世界共享同一份模型，沒有依測試分數挑 seed 或 checkpoint。

| 方法 | 左右題目 | 上下題目 |
| --- | ---: | ---: |
| 監督 | 89.0% | 60.8% |
| hard | 98.3% | 51.5% |
| entropy | 100.0% | 49.8% |
| EM | 100.0% | 49.8% |
| 圖直接解＋新點延伸 | 100.0% | 49.8% |

三個 logistic 分支共用 200 步起點，再各走 300 步；hard 每 30 步刷新 0.9 門檻與硬答案，entropy 每步使用全部 U。未標註項與監督項各自平均，λ=1。EM 固定 30 輪，保存 31 個狀態；四點手算起始 variance=4，二維實驗起始 covariance=2I。

索引 100 的點在上下題目答錯，信心由 92.4883% 變為 hard 99.5217%、entropy 99.9678%。末輪 hard 高信心 346 點中有 134 點上下題目答錯；entropy 400 點中有 188 點。預測類別數量仍接近平衡，錯誤來自學到左右規則。

月牙圖：L=4、U=300、T=1,000。k=8、σ=0.25 的圖有兩區、1,430 邊、無跨類邊，T=100%；k=80、σ=1.0 有 14,065 邊，其中 3,362 跨類，佔總權重 20.56%，T=93.3%。兩參數同時改變，正文按整組設定比較。

分類成績使用直接 harmonic 解。另存的 1,000 步迭代與直接解最大差為：左右群 0.403072、局部月牙 0.172824、寬廣月牙 0.000002671。零初始化的中途列和可能小於 1，正文按有限步已命中標註的累積分數解釋。

## 圖文與交叉閱讀

45 張原幀和 8 張實跑圖都已實看。根代理完整讀三篇 64 節、72 題與各 5 個來源，並讀完整程式、31 個 EM 狀態、三組各 11 個 checkpoint、三張圖的迭代紀錄。八張實驗圖也逐張檢視。

已修正兩張圖的 X／星號圖說：EM 的叉號為初始標註中心、星號為最後均值；決策界線圖的人工答案為叉號。P@f 的文字採「節點取鄰居分數的權重」；迭代差距與線性方程殘差分開命名。

## 交接

三份隔離稿已 ready。正式 lesson、production、catalog、app.js 與 build 由根代理整合；本輪沒有修改這些檔。使用網站 UI 的公式、圖片、手機表格與題目檢視由根代理完成。

詳細清單：

- morning-semisupervised2026-source-review-20261111.json
- morning-semisupervised2026-visual-review-20261111.json
- morning-semisupervised2026-integration-20261111.json
