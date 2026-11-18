# 112 判定基底：作者交接

完整讀取 Checking Basis（PEYrfGXARsQ），依 110 已正式整合的 basis-dimension-2016 增補 12 張原片畫面。70 節與 60 題保留，圖片由 80 張增至 92 張；8 處既有節追加，新增章題、練習與 Notebook 皆為 0。

## 來源與採用

- 全片 909.944 秒、31 段本機 ASR 全文。
- 6 頁 PDF 原頁、6 張 PPT 與 4 份 notes 全讀。
- 每 6 秒擷取：153 候選幀、6 張接觸表；12 張採用畫面均以 960×720 原尺寸逐張閱讀。
- 2021–2023 課表共 9 列、27 連結，PDF 頁碼恢復為各年的 1、3、5。
- 原章 70 節、36 題詳解、24 題選擇題及 43 格 Notebook 的程式與文字輸出已對照。
- 110 的 2021-extend-a-small-space-basis 完整保留。

## 稿件

- additions.json：107-compatible 增補資料。
- full-candidate.json／lesson.json：基於 110 正式內容的完整候選。
- source-reading.json／author-reading-evidence.json：來源、接觸表與原幀逐張閱讀 job。
- source-comparison.json：覆蓋全片的 12 段對照。
- figure-manifest.json／selected-frames.json：12 圖的路徑、秒數、圖說與原尺寸閱讀證據。
- author-numeric.json：12 組精確分數／符號運算通過。
- author-qa.json：36 個 KaTeX 表達式、12 圖、14 本機連結與全部舊內容保留通過。
- author-pageanchors-review.json：9 個官方 PDF 頁碼與完整列來源。

上述檔案皆使用前綴 sources/notes/20261118-hundredtwelfth-la-check-basis2021-。

## 實際執行

取得來源 job 13827417020348408da7feee273739f4，exit 0；最後觀測 bfbd38fbb2b94f64b220775d791d5b31。
教材 job 20ee7c597b444dc98edc3ae7e77469f7，exit 0。
作者數值／候選／QA job 83f00f4e684749fcb29dfb5b181057c3，exit 0；最後觀測 84796cb4f1c84f28addf095dce0cc4a5。

## 整合重點

sources_added 有六筆：影片、PDF、PPT 為三個新增來源；三個課表來源原已存在，候選保留舊欄位，只接上這次三列的 read 說明。圖片與新增數學均沿原檔；正式共用檔交由 root 整合。

第 792 秒的 dim A，講者在 791.23–820.19 秒口頭更正成 A 的欄空間維度。第 4 張 PPT notes 的擴充包含方向沿既有證明使用 S⊆基底。第 828 秒的包含關係由原章 AX=B、BY=A 與本次精確核算承接。

peer：continue87_peer 已接手。root 負責正式整合、UI、finalize 與 aggregate。
