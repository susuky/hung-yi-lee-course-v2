# Vocoder 2020 獨立互審

結論：通過，可進行正式頁面檢查。審閱者：root。日期：2026-11-14。

## 已核對內容

- 正文38節、40題與答案逐項讀取，實驗程式458行完整閱讀，16個Notebook code cells皆有執行編號且0 errors。
- 獨立數值記錄：sources/notes/20261114-fifth-vocoder2020-peer-numeric.json，共21項核對通過。包含µ-law量化、交叉熵梯度、16點感受野、7,984參數、coarse/fine整數編解碼、條件機率、affine Jacobian與log density、RTF換算。
- 原論文對照：WaveNet第2–5頁的自迴歸、量化、dilation、gate、residual/skip與conditioning；FFTNet第2–4頁的方法與結果；WaveRNN第2–7頁相關架構、kernel、稀疏、Subscale與benchmark段落；WaveGlow第1–4頁的變數變換、coupling、squeeze、early output與實驗條件。
- 代表原幀849、1266、1810、2478秒逐張原尺寸核對，對應dilation、FFTNet拆半、WaveRNN fine和WaveGlow形狀；另原尺寸檢視條件聯合機率圖06與可逆分布圖08。
- 所有28採用原幀、8實算圖的作者逐張檢查記錄可由handoff與reading追溯。8音訊的duration及完整解碼結果已核對。

## 已修正

- 相位圖圖說改成「最下方」；alt改為三種短波形、目標頻譜與誤差曲線。
- µ-law圖與WaveNet訓練圖的alt改成圖中實際呈現的量。
- WaveNet gate、FFTNet技巧、WaveRNN coarse/fine、Subscale、速度比較的PDF頁碼對齊實際內容。
- Subscale引用由§5改為§4；kernel與稀疏內容引用§2.1及§3。
- 標題以模型和執行方式共同影響速度表達，移除沒有測量依據的「一半」比例。

後續由root完成1280px與390px的圖片、公式、可捲動表格及8個音訊控制項檢查，另記錄於本批browser-review。主觀音質分數僅使用原論文結果，本次未新增主觀聽感評分。
