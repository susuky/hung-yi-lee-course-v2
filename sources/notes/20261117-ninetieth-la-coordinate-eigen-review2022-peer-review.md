# 第 90 批獨立 peer：通過

主章：`eigenvalue-polynomial-exercises-2021`  
候選：`sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-lesson.json`  
完整紀錄：`sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-review.json`

## 閱讀與獨立計算

已讀完新增 24 節正文、24 題完整解答、12 題選擇題、7 個主章補圖與 3 個跨章補圖。原片全 143 段 ASR 已讀，官方 PDF 第 25–30 頁逐頁原生閱讀；17 張採用原幀、12 張主計算圖、第三組 Notebook 的 10 張圖均已原生檢視。

計算由題面矩陣與控制輸入重新推導，未呼叫作者函數。核對涵蓋精確值、JSON 數值與 NPZ 陣列：

| 資料組 | 組數 | 陣列 | 值 |
| --- | ---: | ---: | ---: |
| 主例 | 15 | 264 | 1,551 |
| 新練習數值題 | 19 | 102 | 568 |
| Notebook 原值 | 10 | 194 | 1,251 |
| Notebook 作者改值 | 10 | 198 | 1,065 |
| Notebook peer 第三組 | 10 | 198 | 987 |
| 合計 | 64 | 956 | 5,422 |

五題一般證明亦逐段核對；第 53 題以符號多項式展開核實。循環根的幾何座標使用數值近似，其餘保存陣列逐值比對精確代數式。

## Notebook

第三組更換全部 10 組控制、31 個欄位，包含 Gram 全秩、零特徵值、三維投影、冪零循環、平方後的重根、左右基底縮放、不同倍率的和向量，以及零次作用。26 cells 中 13 個 code cells 全部執行，產生 10 張 PNG，cell error 與 cell stderr 皆為 0。

修圖與左右基底文字後，以相同參數完整重跑，實際 exit 0：

- 程序：`8749e46fceae41dcb087aa790226e227`
- 觀察：`ad72cf5a726e4f7c90f9cbe35b3369d4`
- Notebook：`.qa/20261117-ninetieth-la-coordinate-eigen-review2022-peer-changed.ipynb`
- 報告：`sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-notebook-run.json`

## 已修正

1. 新增 MC1 補上非零向量條件 v≠0。
2. 新增 MC11 明定三階矩陣，使 8 的特徵空間維度唯一。
3. 第 55 題兩張三階矩陣分行；第 56 題左基底的連續等式分行。
4. 不可逆矩陣的倍率圖省略倒數欄，改為列出平方與多項式倍率。最新嵌入程式已重跑，cell 9 原生複看通過。

5. SIDE='left' 的 cell 23 文字已改成「右基底讀係數，左基底把輸出組回來」，同一第三組實跑與讀回皆通過。

## 原有內容與新內容

舊 60 節的順序與內容、36 題詳解、24 題選擇題、49 張圖片及既有來源皆保留；七個既有主節只追加原片幀。最終主章為 88 節（78 主節、10 練習節）、60 題詳解、36 題選擇題、75 張圖片。跨章再補 3 張原幀，整批新增 17 張原幀、12 張計算圖與 1 份 Notebook。

來源核對另存 `sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-final-source-reading.json`；保留比對另存 `sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-content-preservation.json`。

目前沒有未解決的 peer finding。接續由 root 整合正式章節與目錄，完成瀏覽器排版檢視。
