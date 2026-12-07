# 2020 線代課程指南

先開 index.html。內含 27 節講解、24 張圖、20 題互動練習，以及 35 頁原投影片與完整錄課計畫讀本。

## 六組算例

L01：六次作業取最高五次，連同期中、期末算出加權分數。
L02：用原課的兩組輸入／輸出還原線性系統矩陣，再代入新向量。
L03：把平方函數的縮放與相加兩條路分別算完。
L04：矩陣轉置如何保留加法與縮放。
L05：對整支多項式微分與固定上下限積分。
L06：四點 DFT 的負號慣例、複數頻率與線性組合。

notebooks/ 內兩份 Notebook 都保留執行結果；每份 7 個程式格。assets/labs/la_course_guide_2020/data/ 有預設與改參數的完整輸入、輸出。

只跑數字可用 Python 標準函式庫：

    cd assets/labs/la_course_guide_2020
    python linear_intro.py --input data/input-default.json --output my-result.json

重畫預設與改參數的六張圖：

    python plot_examples.py

畫圖使用 NumPy 與 Matplotlib；Notebook 使用 Jupyter。程式與讀本皆以本檔案所在資料夾保留相對路徑。

## 原來源與閱讀順序

- 原政策：sources/pdf/la2020-policy-original-20261124.pdf，35 頁。
- 原錄課計畫：sources/pages/20261124-la2020-schedule-export.html。
- 原頁讀本：sources/readers/la2020-course-guide/original-sources.html。
- 105 項導航：sources/readers/la2020-course-guide/topic-map.html。98 列使用原學期發布影片，座標前段與 PCA 的 7 列保留跨年度來源年份。
- 原課六份作業的名稱與日期位置分別保存；後續年度實作講義名稱列在指南中。
- 主站提供各主題的完整正式講義；本包收錄課程指南、原政策、錄課計畫與六組入門實作。

點圖可開看圖視窗，再按「原始尺寸」檢查小字與矩陣。
