# 對稱矩陣、二次型與正定性：來源閱讀與製作紀錄

日期：2026-11-10  
作者：math_lessons  
講義：content/lessons/symmetric-quadratic-forms.json  
來源全文閱讀與採用原幀覆核：完成。

## 來源及課程脈絡

官方歷年課表的 2021 線性代數 12/22、7.6 節，60-1 至 60-11：
https://www.youtube.com/watch?v=APYOT2BiQ9c
影片標題 symmetric matrix，全長 3834.102125 秒（約 63:54），2022、2023 課表也沿用這支影片。

官方 PDF：
https://speech.ee.ntu.edu.tw/~tlkagk/courses/LA_2021/pdf/special%20matrix.pdf
目錄 id la2023-special-matrix，實際 URL 位於 LA_2021。共 30 頁，已全文讀取 sources/text/la2023-special-matrix.json；第 15、22、23、28 頁另開原頁圖逐項核對公式、符號與數字。

前置段落取自第 3–12 頁的正交矩陣定義、保長度、Q⁻¹=Qᵀ、正交矩陣乘積等性質。
影片主體對應第 14–29 頁的實特徵值、不同特徵空間正交、對角化構造、二維與三維算例、座標轉換、譜分解及投影性質。

## 字幕實際閱讀範圍

影片無公開字幕。以 faster-whisper small / int8 / CPU / threads=2 / batch=8 完整轉錄一次。
執行 process dfa179ea59f844af8cbd3fcc1638ad66，exit 0，877 秒完成，132 cues。
字幕 sources/transcripts/APYOT2BiQ9c.asr.json；first=.08，last=3832.75，影片結束3834.102125。

分段全文讀取：
- cues 1–40：.08–1152.98 秒；
- cues 41–85：1153.46–2459.66 秒；
- cues 86–132：2459.66–3832.75 秒。

所有 132 段都已讀到文字。片尾最後一句收束對稱矩陣性質，距影片結束約 1.35 秒。

ASR 的英文數學詞常被轉成近音字，如 eigenvalue、orthogonal、Gram–Schmidt；「實數／時數」「複數／負數」也有混字。數學內容逐項以 PDF 與原幀公式核對。cue 117 的回顧把「不同特徵值」辨成「同樣」，以主體完整證明及 1005 秒原幀的 λ≠μ 核正。原始 ASR 保留作為來源紀錄，講義依已核公式撰寫。

## 全片內容對應

- 0–629 秒：二階判別式與任意維共軛證明；特別補出 v̄ᵀv>0 的原因。
- 629–1013 秒：不同特徵值的特徵向量正交，保留 λ≠μ 條件。
- 1013–1386 秒：正交對角化的等價式，Q 的 column 為單位特徵向量。
- 1386–2520 秒：保留一個特徵向量、延伸基底、BᵀAB 第一個 column、對稱區塊與遞迴、正交變換乘積。
- 2520–2717 秒：[[2,-2],[-2,5]] 的 λ=6/1、單位向量及 QDQᵀ。
- 2719–3011 秒：三階矩陣的 λ=2/2/8，重複特徵值空間內的 Gram–Schmidt，四步計算程序。
- 3011–3187 秒：正交基底下係數由內積求出，矩陣在新座標變成對角矩陣。
- 3187–3683 秒：A=Σλ_iP_i、rank-one、P_i²=P_i、P_iP_j=0、P_iu_i=u_i。
- 3683–3833 秒：[[3,-4],[-4,-3]] 的 ±5 譜分解與總結。

## 原片關鍵幀

以 scripts/extract_keyframes.py 抽取；保留完整原片畫面，未以 PDF 替代。
共抽 33 候選幀，初始 23 幀用接觸表定位，另外按公式出現時機補抽 10 幀。
採用 17 幀全部以原尺寸逐張檢視，圖說與每個公式階段相符。
3700 秒候選已切到下一例題，因此投影性質圖改用 3675 秒。

- 180 秒：二階特徵多項式與非負判別式；assets/frames/APYOT2BiQ9c/frame-000180.webp。
- 420 秒：實矩陣取共軛後的特徵方程式；assets/frames/APYOT2BiQ9c/frame-000420.webp。
- 600 秒：共軛內積的兩條路徑與正的範數平方；assets/frames/APYOT2BiQ9c/frame-000600.webp。
- 1005 秒：不同特徵值的向量內積為零；assets/frames/APYOT2BiQ9c/frame-001005.webp。
- 1320 秒：正交對角化與對稱性的等價關係；assets/frames/APYOT2BiQ9c/frame-001320.webp。
- 1500 秒：固定第一個特徵向量並補正交基底；assets/frames/APYOT2BiQ9c/frame-001500.webp。
- 1918 秒：以 e1 取出 BᵀAB 第一個 column；assets/frames/APYOT2BiQ9c/frame-001918.webp。
- 2040 秒：分離 λ 與較小對稱矩陣 A′；assets/frames/APYOT2BiQ9c/frame-002040.webp。
- 2400 秒：第二次區塊正交變換；assets/frames/APYOT2BiQ9c/frame-002400.webp。
- 2510 秒：合成正交矩陣並完成對角化；assets/frames/APYOT2BiQ9c/frame-002510.webp。
- 2708 秒：二階矩陣：特徵值6/1、除√5的特徵向量、Q與D；assets/frames/APYOT2BiQ9c/frame-002708.webp。
- 2915 秒：三階矩陣：重複特徵值2、Gram–Schmidt與單位基底；assets/frames/APYOT2BiQ9c/frame-002915.webp。
- 3000 秒：按特徵空間建立正交基底的四步程序；assets/frames/APYOT2BiQ9c/frame-003000.webp。
- 3120 秒：新座標係數用內積求得；assets/frames/APYOT2BiQ9c/frame-003120.webp。
- 3350 秒：譜分解與rank-one矩陣；assets/frames/APYOT2BiQ9c/frame-003350.webp。
- 3675 秒：投影冪等與不同方向乘積為零；assets/frames/APYOT2BiQ9c/frame-003675.webp。
- 3796 秒：±5特徵值與兩個投影矩陣的實際分量；assets/frames/APYOT2BiQ9c/frame-003796.webp。

## 作者補充與數值

影片的正交／譜分解主線完成後，用同一組矩陣自行推導：
- x=(1,2) 的座標 (3,4)/√5、Ax=(-2,8)、二次型14，橢圓半軸1/√6與1。
- 重複 λ=2 的手算 Gram–Schmidt；同一特徵空間換基底仍有相同總投影。
- 二次型五種正負分類、對稱部分 (N+Nᵀ)/2、Gram與ridge。
- 二階 PD/PSD 配方法、Cholesky、正定主子式判準。
- f=.5xᵀAx−bᵀx，最小點(1,1)、值−1.5，GD 各方向倍率1−ηλ。
- L(a,b)=.5(ab−1)² 的完整 Hessian、Gauss–Newton、鞍點與零殘差谷線，連到 HW2。

實驗 experiments/math_symmetric_quadratic.py 已 exit0；JSON：
experiments/output/math-symmetric/results.json。
數學斷言、矩陣重建、正交性、投影乘法、Cholesky、三階基底、雙線性 Hessian 與有限差分都通過。
程式最後一次文字修正只把圖的 axis lengths 改為精確的 semi-axes；以圖形區塊重新生成 SVG，再渲染 PNG 核對標示。

兩張作者補充圖（依公式計算，與原影片幀分列）：
assets/diagrams/symmetric-quadratic-ellipse.svg
assets/diagrams/symmetric-quadratic-signs.svg
兩圖都已渲染並逐張檢視，座標、曲線、特徵方向與半軸標示正確。

NumPy 官方 eigh 文件的 API、Parameters、Returns、Notes、Examples 已讀：
https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html
確認特徵值遞增、單位特徵向量放在 column，與講義程式一致。

## 靜態成品覆核

13 節、10 題含完整解析、17 原幀與2補充圖。
.qa/math_symmetric_audit.py 已執行：427 式以專案 vendored KaTeX 實際渲染，0 error；HTML 前後數學內容與 delimiters 一致；62 個引用及 metadata 連結、來源 PDF、圖片均存在。
結果：sources/notes/author-math-symmetric-render-check.json。
文字含數學小於號以 HTML-safe 寫法保留；練習題以 TeX \lt 保留。
交叉數學覆核交由 learning_methods；網站路線與實際瀏覽由 root 整合。


## 最後交叉覆核與題目排列

root 完整覆讀 13 節及 10 題；learning_methods 完整讀 13 節、10 題、實驗 221 行與數值結果，另將 17 張採用原幀及 2 張公式圖逐張核對，全部通過。紀錄：.qa/learning-methods-symmetric-review-20261110.json，SHA-256 2654a9b96fb2eab855ff16ba9bc78d449bbaf7d6b8c91609d58047c8f7d243ba。

最後講義 SHA-256：4ca65581801aa3cab6b516312368888f2b1060d3fc9d55d67d548eae5b0a9fcd，status=ready。10 題答案索引為 [1,3,0,2,2,1,3,0,2,1]；逐題正解文字和選項集合不變，題目與解析保留。檢查紀錄：sources/notes/author-math-quiz-positions-20261110.json。其餘 6 篇本輪數學講義答案原本已分散，未修改。

427 式 KaTeX 渲染及 62 個本機參照通過；sources/notes/author-math-symmetric-render-check.json 同時保留實際渲染版本 SHA 和最後版本 SHA。渲染後的變動為 ready 狀態與選項排列，公式文字不變。
