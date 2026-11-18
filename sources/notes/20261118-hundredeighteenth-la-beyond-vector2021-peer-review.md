# 第 118 批獨立審閱

**結果：passed；無待修項目。**

## 內容與來源

本批把 General Vector part 1、part 2 的 29 張原幀接回 beyond-vectors-2016 的 29 處既有段落。已讀完 44 頁 PDF、44 張 PPT 文字、12 份 notes、兩片共 148 段 ASR，以及原講義 89 節、36 題完整詳解、24 題互動題。新增 29 處文字、29 組圖說與 alt、7 筆提交來源卡均已逐段閱讀。

逐張原生檢視 44 張官方原頁與全部 29 張採用原幀，共 73 張。每張圖的實際 job 記在 peer-source-reading.json。

原頁第 19 頁的導數末項 2x，已由錄影口述與講義圖說改正為 2。第 23 頁 PDF 未顯示的零矩陣，在 1140 秒完成態原幀中清楚出現。第 33 頁轉置段的輸入／輸出用詞，講義直接寫方陣。1764 秒交換圖的上方座標、下方多項式方向正確；1512 秒最新圖說明確使用有限線性組合。

## 獨立計算

以 Fraction 列消去、係數微分、矩陣單位的索引交換、排列行列式與乘法微分法則，獨立重建 34 組、118 個值。作者 actual 與 expected 共 236 次值比較、140 次陣列比較全部通過。未引用作者計算函式。

- 精算執行：6838db3d62f14ed28adbdd27a70618de，exit 0。
- 結果全文回讀：77c6054ec553477ea6b2ed4f780a96bb，exit 0。
- trace 零子空間維度 3；多項式關係係數 (3,-1,2)。
- 三指數函數導數係數矩陣行列式 2。
- 基底 (1,x,x²/2) 下，2−3x+5x² 的座標 (2,-3,10)。
- 指數三角函數的微分矩陣為 [[1,1],[-1,1]]；指定反導座標 (−1/2,1/2)。
- 轉置表示矩陣的特徵多項式 (t−1)^3(t+1)，兩特徵空間維度 3 與 1。

## 保留與課表

保留比對實跑 73fc0d46f47b41b08f8fa660171e2b98，exit 0。原 89 節 HTML、75 張舊圖、60 題及 14 張來源卡完整保留；僅加入宣告的 29 處 append 與兩張新影片卡，五張既有來源的閱讀文字追加。最終 89 節、104 圖、60 題、16 張唯一來源卡。

第 100 批採樣段、Notebook 入口及 square-wave-series 比較符原樣保留。這次沒有新 Notebook 或新執行操作，既有兩份 Notebook 沿用。

另以獨立 HTML 解析核對三年官方課表 30 列、90 個連結與 30 個 PDF 頁碼。影片時間、教材 ID、連結文字及頁碼一致；兩片上傳日皆為 2021-01-08。part 1 結尾先講第 16–17 頁的實際範圍也保留在對照資料。

## 檔案

- 20261118-hundredeighteenth-la-beyond-vector2021-peer-review.json：canonical。
- 20261118-hundredeighteenth-la-beyond-vector2021-peer-source-reading.json：來源全文與 73 張原生閱讀記錄。
- 20261118-hundredeighteenth-la-beyond-vector2021-peer-numeric.json：34 組獨立精算。
- 20261118-hundredeighteenth-la-beyond-vector2021-peer-candidate-review.json：保留、圖片與官方連結對照。

正式合併與桌面／手機 UI 由 root 接續。
