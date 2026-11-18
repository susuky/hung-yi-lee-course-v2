# 向量與矩陣 2016：從逐格計算到辨認線性系統

作者稿已完成，待獨立互審。

- 正文：60 節；互動題 24 題、附完整解法的演練 36 題。
- 圖片：35 張原片關鍵幀、12 張實算圖、2 張官方圖，共 49 張。每張已實際原尺寸閱讀。
- Notebook：35 格、17 格程式、8 張輸出圖；完整執行零錯誤。
- 來源：40:26.816 原片的 84 段 ASR、29 頁官稿、29 張 PPT 與 7 則實質備註；另讀完 18 頁同年課程／題號／小考解答。
- 實驗：主程式做 3,500 次隨機噪聲重建，Notebook 用 seed73 另做 2,100 次；所有估計矩陣與噪聲都有保存。
- 公式：358 式 KaTeX 零錯誤、零 warning；57 個本機連結存在，圖片尺寸與 alt 完整。

## 讀稿入口

- sources/notes/20261115-twentysixth-vectors-matrices2016-lesson.json
- sources/notes/20261115-twentysixth-vectors-matrices2016-reading-progress.json
- sources/notes/20261115-twentysixth-vectors-matrices2016-native-review.json
- sources/notes/20261115-twentysixth-vectors-matrices2016-numerical-guide.md
- notebooks/20261115-vectors-matrices2016.ipynb

## 本篇的主線

用 A=[[1,4],[-3,2]]、x=(-2,0.5) 從逐格算到橫列內積與直欄線性組合；接著用標準向量讀出直欄，推導所有輸入相同便有相同矩陣。最後把原片的提問做成探測實驗：四筆同方向資料留下哪些空缺，近乎平行輸入為何放大量測誤差。

原片 12:48 的 A−B 第二列第二欄為 −5，正文逐格算出正確的 +5。PDF 第 15 頁的答案被白色動畫遮住，來源紀錄保留這個差別。原片 32:50 的兩個長方形矩陣都標 A′，本文依 PDF 第 26 頁用 A′、A″ 區分。

## 來源與日期

官方課表日期為 2016/02/24；錄影日期沒有另行標示。原課公告的 Python 應用作業、助教時段與指定教材題號已分開寫明。exam1.pdf 題目網址回傳 404，三頁解答可讀。

正式網站接入、來源目錄與 UI 由 root 處理。必要內容修訂請同步 draft 與 6 parts；目前保存的實算輸出已固定。
