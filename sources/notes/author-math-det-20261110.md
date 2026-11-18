# 行列式講義：來源閱讀與圖文覆核

日期：2026-11-10
講義：content/lessons/determinants.json
作者：math_lessons

## 官方課程脈絡

2018 線性代數的 Determinant（2018/10/30）將兩支影片並列；2019 課表將同一組影片列為 Formulas of Determinant（10/30）及 Properties of Determinant（11/01）。本篇整併兩支影片與同組投影片，接在幾何投影之後、特徵值之前。

- 7fXtSUrKND0：Linear Algebra Lecture 23: Formulas of Determinant，原片 1622 秒。
- 005nG8ZZVDE：Linear Algebra Lecture 24: Properties of Determinant，原片 2917 秒。
- sources/catalog.json 保留各年度課表的原始出現位置；本作者未修改共用 catalog。

## 全文讀過的來源

### Formulas of Determinant

- 原片：sources/video/7fXtSUrKND0.mp4。
- 全片本機 ASR：sources/transcripts/7fXtSUrKND0.asr.json，faster-whisper small，CPU int8，threads=2。
- 全讀 54 段，0.37–1572.40 秒；轉錄輸入長度 1622.37825 秒。第 54 段為助教作業 3 交接，1600 秒仍是下一節 Properties 標題。尾段音量亦與講解段比較，1572 秒之後未產生後續字幕。
- 1–9 段：二階、三階與四階斜線推廣問題。
- 10–21 段：子矩陣、餘因子、任意 row／column 展開與遞迴終點。
- 22–32 段：二階公式回推，三階矩陣沿第二個 row 展開。
- 33–51 段：三對角矩陣、兩個非零項、子矩陣再展開、六項週期。
- 52–54 段：幾何預告、課程交接。
- 第 42 段（1204.30–1238.72）講者口頭修正刪除位置；正文把剩下的子矩陣完整寫出，沿第一個 column 展開，核對得到前兩階的行列式。
- 第 50 段 ASR 出現重複數字；已用 1480 秒原幀與 PDF 第 13 頁核對序列 1、0、−1、−1、0、1，原 ASR 保留不改。

### Properties of Determinant

- 原片：sources/video/005nG8ZZVDE.mp4。
- 全片本機 ASR：sources/transcripts/005nG8ZZVDE.asr.json，faster-whisper small，CPU int8，threads=2。
- 全讀 100 段，0.00–2916.78 秒；輸入長度 2916.774625 秒。讀取分成 1–50、51–100；工具合併輸出截斷區已另讀 49–57 段補齊。
- 1–18 段：面積／體積絕對值、三條基本性質、交換奇偶。
- 19–34 段：重複 row、單一 row 縮放、整體縮放 t^n、零 row。
- 35–48 段：固定其他 row 的線性性、整張矩陣相加的交叉項、加倍數不變。
- 49–57 段：上三角矩陣的對角乘積。
- 58–71 段：可逆性、RREF、參數 c 題。
- 72–77 段：乘積、逆矩陣、冪、轉置，性質移到 column。
- 78–89 段：伴隨矩陣、二階與三階反矩陣公式、實際計算方法。
- 90–96 段：AC^T 的對角與非對角項。
- 97–100 段：Cramer's rule、以 b 取代 column、課末計算建議。
- 第 56、70 段 ASR 有重複字串；三角矩陣與 −3c−9 的值由原幀 1620、2050 秒和 PDF 核對。
- 上三角推導在正文另用第一個 column 展開，涵蓋零對角元素；圖說交代課堂消去上三角的操作條件。

### 投影片與程式文件

- sources/text/la2018-det-v5.json：41 頁全文，正文與附錄都已讀；原 PDF sources/pdf/la2018-det-v5.pdf。
- sources/text/la2019-det.json：40 頁全文，與 2018 版本對照；原 PDF sources/pdf/la2019-det.pdf。
- 2018 第 15 頁以原圖確認 row 向量的幾何畫法；其餘重要公式以相應原片影格核對。
- NumPy 官方 numpy.linalg.det 文件：參數、回傳值與 Notes，確認 LU 分解實作；https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html。

## 採用的原片畫面

以下 21 張全部以原尺寸逐張檢視，公式、圖說與前後文核對完成。原幀未裁切、未改寫；候選影格與接觸表由既有 scripts/extract_keyframes.py 產生。

- assets/frames/005nG8ZZVDE/frame-000130.webp：130 秒，area-volume。
- assets/frames/7fXtSUrKND0/frame-000300.webp：300 秒，cofactor。
- assets/frames/7fXtSUrKND0/frame-000540.webp：540 秒，cofactor。
- assets/frames/7fXtSUrKND0/frame-000820.webp：820 秒，cofactor。
- assets/frames/7fXtSUrKND0/frame-000940.webp：940 秒，cofactor。
- assets/frames/005nG8ZZVDE/frame-000500.webp：500 秒，swap-scale。
- assets/frames/005nG8ZZVDE/frame-000720.webp：720 秒，swap-scale。
- assets/frames/005nG8ZZVDE/frame-000880.webp：880 秒，swap-scale。
- assets/frames/005nG8ZZVDE/frame-001240.webp：1240 秒，row-addition。
- assets/frames/005nG8ZZVDE/frame-000640.webp：640 秒，row-addition。
- assets/frames/005nG8ZZVDE/frame-001360.webp：1360 秒，row-addition。
- assets/frames/005nG8ZZVDE/frame-001620.webp：1620 秒，elimination。
- assets/frames/005nG8ZZVDE/frame-001860.webp：1860 秒，invertibility。
- assets/frames/005nG8ZZVDE/frame-002050.webp：2050 秒，invertibility。
- assets/frames/005nG8ZZVDE/frame-002220.webp：2220 秒，products-eigenvalues。
- assets/frames/005nG8ZZVDE/frame-002495.webp：2495 秒，inverse-cramer。
- assets/frames/005nG8ZZVDE/frame-002795.webp：2795 秒，inverse-cramer。
- assets/frames/005nG8ZZVDE/frame-002890.webp：2890 秒，inverse-cramer。
- assets/frames/7fXtSUrKND0/frame-001000.webp：1000 秒，tridiagonal。
- assets/frames/7fXtSUrKND0/frame-001400.webp：1400 秒，tridiagonal。
- assets/frames/7fXtSUrKND0/frame-001480.webp：1480 秒，tridiagonal。

停在推導一半的候選畫面，已改用完整狀態：三階餘因子使用 940 秒；幾何使用 130 秒；二階伴隨矩陣使用 2495 秒；非對角項證明使用 2795 秒。接觸表只協助定位，採用圖另外逐張打開。

## 本文新增的數值推導

- A=[[2,1],[1,3]]：單位正方形面積 5、交換 column 後 −5、三角形面積 5/2。
- M=[[0,2,1],[1,1,0],[2,3,4]]：交換一次，消去後對角線為 1、2、7/2，det M=−7，體積 7；第一個 row 的餘因子 4、−4、1。
- 課堂 B=1…9：第二個 row 餘因子 6、−12、6，三項 24、−60、36，總和 0。
- F(c) 的 det=−3c−9；c=−3 時，核向量 (−3,−1,1)。
- H=[[2,1],[3,4]]：det=5；C=[[4,−3],[−1,2]]，轉置後除以 5 得反矩陣；b=(5,10) 的 Cramer 分子為 10、5，解為 (2,1)。
- M 對 b=(3,3,4) 的 Cramer 分子為 −7、−14、7，解為 (1,2,−1)。
- 三對角遞迴與精確消去交叉驗證 1–14 階，D999=−1；2026 除以 6 餘 4，D2026=−1。
- 四階置換矩陣的八條循環斜線示例是新增的反例，用來展開影片對四階公式的提問。
- 伴隨矩陣非對角為零、Cramer 的 column 線性證明補足口語略述；符號定義與每個數值就近寫在正文。

## 實跑與交叉校閱

experiments/math_determinants.py 已執行，結果保存在 experiments/output/math-determinants/results.json。正文另附可獨立執行的 Fraction 消去程式。

learning_methods 已完成 10 節全文、8 題與解析、21 張採用原幀的逐張交叉覆核。其獨立 Leibniz 排列展開核得 M=-7、M adj(M)=-7I、H adj(H)=5I、Cramer 分子 (-7,-14,7)、參數斜率 -3 與截距 -9，皆與正文一致。巢狀數學界定符已修正；720 秒圖說以底長加倍、高度維持說明面積倍率。

KaTeX 逐式解析通過，正文程式實際輸出 -7 與 -1。兩支 ASR metadata 已標 reviewed=true，review_path 指向本文；製作狀態另存 sources/production/author-math-det-20261110.json。主站路線與瀏覽器呈現由 root 整合。


## 第一支片尾 1572.40–1622.37825 秒核對

在 1573、1580、1590、1600、1610、1620 秒各抽原幀並逐張開啟，六張皆停在 Properties of Determinants／Volume in high dimensions 標題，游標位置也相同，沒有新增算式或作業畫面。最後可靠口述是第 54 段「請助教講一下作業 3」。

該 49.97825 秒音訊 RMS=0.00169513、peak=0.0426941。原音與 22.25 倍增益分別使用低門檻 Silero VAD（threshold=0.3、min speech=100ms）檢查，兩次皆沒有 speech interval。再以 small/int8、停用 VAD 對原音與增益音訊各做一次局部轉錄，原音只產生一條無關短句；增益版本反覆產生同一句並超出片尾，no_speech_prob 為 0.777–0.886。這些輸出不採入字幕；原始診斷保存在 sources/notes/author-math-det-tail-check.json，重現程式 .qa/math_det_tail_check.py。

核對結果：尾段為靜止標題與低量背景音，未檢出額外可辨識的講課口述。此結論來自原幀、聲音訊號與兩種局部轉錄／VAD 的交叉檢查。

追加片尾檢查後，兩支來源共保存 55 張候選影格（22+33），正文採用 21 張。正式版本 SHA-256 為 36d04f0a5aab115f02a27a2131e956df56d7615f44c263abe16c3435fca42e61；official_catalog 對最後版本完成 312 式 KaTeX、HTML 公式保留與引用路徑稽核，報告 .qa/batch3-reference-math-audit.json。learning_methods 的全文與影格覆核另存 .qa/learning-methods-determinants-review-20261110.json。
