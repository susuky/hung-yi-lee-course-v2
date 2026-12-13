# 數學講義：來源閱讀與圖文覆核

更新：2026-11-10  
作者：math_lessons  
專案：C:\Users\hpisj\learn_cs\李弘毅class

## 交付內容

| lesson id | 節數 | 題數 | 內文原片幀 |
|---|---:|---:|---:|
| eigenvalues | 9 | 6 | 14 |
| diagonalization | 9 | 6 | 15 |
| pca | 9 | 6 | 19 |
| svd-low-rank | 9 | 6 | 13 |
| matrix-factorization | 7 | 6 | 12 |
| 合計 | 43 | 30 | 73 |

擷取 101 張候選原片幀，全部逐張以接觸表檢視；內文採用其中 73 張。每張內文圖有具體因果圖說、原圖連結與帶秒數的 YouTube 返回連結。內文沒有以封面或 PDF 頁面代替原片關鍵幀。

兩個互動元件在 assets/ui/math-labs.js，註冊名為 pca-direction、svd-rank。數值計算在 experiments/math_decompositions.py，輸出為 experiments/output/math-decompositions/results.json。

## 已全文閱讀的影片來源

### 5qsOtqBcjSw — Eigenvalue and Eigenvector（45:22）

來源：https://www.youtube.com/watch?v=5qsOtqBcjSw  
轉錄：sources/transcripts/5qsOtqBcjSw.asr.json  
讀取：96/96 段，1.49–2716.69 秒；ASR 已處理完整 2722 秒來源。

涵蓋內容：找好座標的動機；Av＝λv；排除零向量；方形條件；剪切、斜鏡射、均勻縮放、旋轉；同一倍率的向量集合與 eigenspace；解 Null(A−λI)；確認候選倍率；兩個三維／二維例子；從非零解到 determinant＝0 的等價推導；−3、5 的二維例子。

候選幀 15 張，逐圖覆核檔：.qa/contact-sheets/5qsOtqBcjSw-1.jpg、-2.jpg。  
內文採用 9 張：510、835、929、1065、1820、2070、2220、2518、2625 秒。

課堂的動畫作品故事與班級互動不進入正文；幾何例子與方程前後文全部保留。口頭將 invertible 說成 non-invertible 的自我修正，依 2518 秒畫面與 PDF 第 20 頁寫成「不可逆」。

### ZisK7SKbqyY — Characteristic Polynomial（27:44）

來源：https://www.youtube.com/watch?v=ZisK7SKbqyY  
轉錄：sources/transcripts/ZisK7SKbqyY.asr.json  
讀取：58/58 段，0–1663.45 秒；ASR 完整。

涵蓋內容：三重根 −1；90° 旋轉的 t²＋1；實根／複根；特徵多項式與方程；RREF 改變特徵值的鏡射例子；相似矩陣保留特徵多項式的 determinant 推導；換座標的意義；次數 n；不同根與重根；幾何多重度不超過代數多重度；上下三角矩陣。

候選幀 8 張，逐圖覆核檔：.qa/contact-sheets/ZisK7SKbqyY-1.jpg。  
內文採用 5 張：280、630、1060、1470、1650 秒。

ASR 約 1041–1070 秒重複「一根負一」；以相似變換畫面與 PDF 第 26 頁核對概念。矩陣 [[0,−1],[1,0]] 按實際座標計算寫成逆時針 90°，與 (x,y)→(−y,x) 一致。

### Z8xlOeT2mGo — Diagonalization（22:48）

來源：https://www.youtube.com/watch?v=Z8xlOeT2mGo  
轉錄：sources/transcripts/Z8xlOeT2mGo.asr.json  
讀取：48/48 段，1.20–1360.91 秒；ASR 完整。

涵蓋內容：PDP⁻¹ 定義；非零 nilpotent 矩陣 N²＝0 的反例；AP＝PD 逐欄推到特徵向量／值；n 個獨立特徵向量等於完整基底；不同特徵值方向獨立的歸納證明與相減技巧。

候選幀 8 張，逐圖覆核檔：.qa/contact-sheets/Z8xlOeT2mGo-1.jpg。  
內文採用 4 張：330、610、760、1187 秒。

### xjqJgfAiCsg — Diagonalization 2（38:04）

來源：https://www.youtube.com/watch?v=xjqJgfAiCsg  
轉錄：sources/transcripts/xjqJgfAiCsg.asr.json  
讀取：79/79 段，1.84–2278.77 秒；ASR 完整。

涵蓋內容：收集各 eigenspace 基底；重根但可對角化的三維例；特徵多項式完全分裂與幾何多重度條件；Aᵐ＝PDᵐP⁻¹；讀書／IG 狀態箭頭與矩陣；0.82、1 的分解；極限 1/6、5/6 與初始條件；可／不可對角化的三維算子；斜鏡射基底；以特徵向量選座標。

候選幀 13 張，逐圖覆核檔：.qa/contact-sheets/xjqJgfAiCsg-1.jpg、-2.jpg。  
內文採用 11 張：340、660、870、1160、1280、1375、1468、1785、1918、2108、2260 秒。

Markov 範例的欄代表來源、列代表目的地；用每欄和為 1 核對。ASR 口頭 row/column 混淆處依原片矩陣與實算整理。完整數值與冪次公式已用 NumPy 交叉驗算。

### _9sfpGa3eQA — SVD（49:04）

來源：https://www.youtube.com/watch?v=_9sfpGa3eQA  
轉錄：sources/transcripts/_9sfpGa3eQA.asr.json  
讀取：98/98 段，1.01–2941.26 秒；ASR 完整。

涵蓋內容：任意 m×n 的完整 SVD；正交 U/V、非負有序奇異值；正奇異值數與 rank；縮減精確分解；捨去正奇異值的低秩近似；Frobenius 距離；影像儲存量與動畫；Avᵢ＝σᵢuᵢ；AᵀA 對稱、正半定、相同 kernel/rank；由特徵向量建立 V；σ＝sqrt(λ)；建立 U 並驗證正交單位；補齊基底；最後同學問「為什麼要開根號」的回答。

候選幀 18 張，逐圖覆核檔：.qa/contact-sheets/_9sfpGa3eQA-1.jpg、-2.jpg。  
內文採用 13 張：330、680、865、1080、1288、1390、1435、1765、1905、2240、2400、2655、2805 秒。

1390 秒是 rank 1 的重建／誤差狀態；1435 秒已增加許多成分，重建與誤差圖明顯改變。1470 秒動畫重播回 rank 1，因此不再重複插入。1390 與 1470 原圖另有單張放大檢視。約 1498–1592 秒為課堂播放的 SVD 歌曲片段，正文整理其中已由前後講解給出的數學性質，未轉載歌詞。

ASR 約 320、2151、2524 秒有字詞重複；有關奇異值排序、PSD 與正／零特徵值的內容，逐一對照 330、2180、2240、2655 秒畫面與官方 PDF 第 3、11、12 頁。原 ASR 檔保留原始輸出，未偽裝成逐字校訂字幕。

### iwh5o_M4BNU — Unsupervised Learning: Linear Methods（100:20）

來源：https://www.youtube.com/watch?v=iwh5o_M4BNU  
轉錄：sources/transcripts/iwh5o_M4BNU.zh-TW.json（作者繁中字幕，1994 段）  
讀取：1994/1994 段，0–6020 秒；分五段完整讀取（1–400、401–800、801–1200、1201–1600、1601–1994）。

PCA 篇涵蓋：
- 00:00–15:50：無監督學習、K-means、HAC、分散式表示、流形與特徵選擇。
- 15:53–39:17：單位投影最大變異、共變異矩陣、Lagrange 推導、正交第二軸、decorrelation。
- 40:44–60:40：成分重建、整批矩陣式、SVD、線性 autoencoder 與自由基底的問答。
- 60:42–74:26：分類／彎曲流形、Pokémon 變異比例與 loadings、eigen-digits、eigenfaces。
- 98:00–100:14：MDS、PPCA、Kernel PCA、CCA、ICA、linear discriminant analysis 的用途地圖。

matrix-factorization 篇涵蓋：
- 74:26–77:42：PCA 的正負成分、NMF 非負係數與部件圖。
- 77:46–86:32：使用者／物品潛在因子與矩陣形狀。
- 86:34–94:09：只對觀測格求損失、梯度更新、補缺值、偏差項與正則化。
- 94:11–98:00：詞文件矩陣、TF–IDF、LSA、PLSA 與 latent Dirichlet allocation 的點名。

候選幀 39 張，逐圖覆核檔：.qa/contact-sheets/iwh5o_M4BNU-1.jpg 至 -5.jpg。  
PCA 內文採用 19 張；matrix-factorization 採用 12 張，合計 31 張。採用清單由對應 JSON 的 img src 與 production 檔記錄。

影片的資料常以一欄一筆排列；本文統一為一列一筆，明寫 Xc∈R^(n×d)、W∈R^(d×k)、Z＝XcW。PCA/SVD 對應的 U、V 隨轉置改變，圖說已就近說明。影片中的矩陣維度口頭修正已依相乘形狀整理。

## 已全文閱讀的官方 PDF

| id | 頁數 | 閱讀範圍 |
|---|---:|---|
| la2021-eigen | 30 | 1–30 頁全文 |
| la2021-diagonalization | 26 | 1–26 頁全文 |
| la2021-svd | 14 | 1–14 頁全文 |
| ml2020-pca-v3 | 34 | 1–34 頁全文 |

合計 104 頁。PDF、每頁文字與全部渲染頁分別保存在 sources/pdf、sources/text、assets/slides。關鍵頁另做接觸表，已視覺檢視 eigen 第 5、7、8、14、17、18、21、23、26、28、29 頁；diagonalization 第 5、6、12、17–20、22、23 頁；SVD 第 3–7、10–12 頁；PCA 第 3–8 頁。其他 PCA 推導與例子由全文文字及原片幀核對。

PDF 版本含 PCA 34 頁，影片後半的 NMF／推薦系統／LSA 另外由完整作者字幕與原片幀補齊，因而新增 matrix-factorization 篇。

## 新增的教學補算與來源分界

講義沿用課堂的定義、例子結構與推導順序關係，將以下內容重新手算或補成可執行形式：
- A＝[[2,1],[1,2]] 的兩方向與 A⁵e₁＝(122,121)。
- 原課程二維 eigen 例子的全部 eigenspace 與乘回檢查。
- 原課程 Markov 矩陣封閉式、各步機率、固定流量平衡。
- PCA 四點資料：C＝[[2.5,2],[2,2.5]]、λ＝4.5/0.5、SSE＝2、90%。
- SVD 3×3、3×2 手算、截斷尾和與奇異值譜比較。
- 譜範數輸出誤差、PCA 與 latent attention 的連結為教學延伸。
- NMF 三像素相加例；推薦系統三人四物的遮罩梯度實驗。
- 訓練／驗證資料沿用同一 PCA 座標、NaN 遮罩處理、偏差項中的全體平均值、物品新進時的起點為實作補充。

## 實跑與初檢

experiments/math_decompositions.py 已 exit 0：
- PCA SSE＝2.0；角度 0/45/90/135/180 與 20−4×variance 一致。
- SVD rank 1 SSE＝5.0；各秩均等於尾端奇異值平方和。
- Markov 的矩陣冪次與封閉式在 0、1、2、10、30、50 步相同。
- 缺值矩陣分解觀測 MSE＝4.672601267291836e−30，隱藏格預測 3.0000000000000075。
- 變換因子座標後 PQᵀ 不變；鏡射矩陣、矩形 SVD 與 nilpotent 例子核對通過。

node --check assets/ui/math-labs.js 已 exit 0。  
sources/notes/author-math-static-check.json：5 篇 JSON 可讀、73 個圖檔存在、站內連結與前置／相關講義存在、30 題答案索引有效。

Browser 的 400px 與鍵盤驗收由 root 在原生瀏覽器完成；本 agent 未對其瀏覽器分頁或 viewport 操作。獨立頁 .qa/math-labs-smoke.html 可用來載入兩個元件。

## 交叉審閱

learning_methods 已全文審閱 pca 與 matrix-factorization，確認核心推導與數字。兩個回饋已修正：
1. 聯合高斯下不相關推出獨立，改成充分條件敘述。
2. 遮罩的未知評分先放有限值；NaN 使用填值或布林索引。

learning_methods 另核對 SVD 手算、平坦譜與影像儲存四組數字。root 接續全文與網站整合驗收。

## 取得媒體的狀態

scripts/author_acquire_math.py 使用既有 yt-dlp／collect_sources 流程；有完整媒體即跳過重新下載。SVD 合併串流來源第一次中斷，改為分離視訊＋音訊後成功，結果在 sources/notes/author-math-svd-acquisition.json。最終整合資料在 sources/notes/author-math-video-acquisition.json。

五支無公開字幕的來源使用單一 CPU ASR、threads＝3。五支完成後，停止佇列中 PCA 的重複轉錄，PCA 採已有的作者字幕。其餘 agents 的 ASR 與程序未改動。

補充覆核：root 已全文審閱 eigenvalues、diagonalization；learning_methods 已全文審閱 SVD，並逐張完成 13 張引用原圖的交叉檢查。SVD 補入 AAᵀ／AᵀA 的左右方向對照，對應 3×2 例子的 16、4、0 與 16、4。5 篇均加入中英文 keywords。

## 最後的 metadata 與元件靜態核對

五支本地 ASR 的 reviewed 均已設為 true，review_path 指向本紀錄，review_scope 明寫全文閱讀與公式／影像核對，原 ASR 字詞保留。PCA 使用作者字幕。

五篇 routes 已加 linear-algebra；數學區段中的小於／大於號轉為 HTML entities。BeautifulSoup 解析後，各節 inline 與 display 數學括號均成對，結果在 author-math-render-check.json。

math-labs.js 的 range／select 使用原生鍵盤互動，input/change 事件即時計算。共用 mount 以遞增序號產生 lab-N，三個控制 id 分別加 angle、spectrum、rank，label 對應一致。PCA 使用 SVG 的 400×400 viewBox、100% 寬度；向量圖隨容器與像素密度顯示。SVD 使用現有 minmax(0,1fr) 格線和表格；結果文字可換行。400px 實際畫面由 root 接續驗收。

learning_methods 最終覆核：SVD 9 節、6 題、13 張採用原幀及新增 AAᵀ 段全部通過，圖說與畫面相符。
