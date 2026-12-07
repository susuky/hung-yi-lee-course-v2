# 2021 主課與 TA 線：下一批來源

更新：2026-11-20。依 data/production.json、sources/course-outline.json、canonical 搜尋與既有 source survey 盤點。

## 下一個完整交付

建議把兩支課程介紹合成一篇 **ml2021-course-guide**。目前沒有這個 canonical；既有 ml2022-course-guide、ml2023-course-guide 提供各自年份的規則與作業安排。

| 優先順序 | Video ID | 官方課表名稱 | 現有 canonical | 已具備來源 | 要補上的實際內容 |
| --- | --- | --- | --- | --- | --- |
| 1 | 5pIIaLLmQ6k | English class course intro / Rules for ML2021 | 無 | 英文官方 PDF 32 頁、抽取文字與逐頁圖已在專案 | 英文錄影完整口述、對應原幀，以及 2021 課程導讀。英 PDF 第 3 頁的中英課程轉製流程、相同作業公布與期限、英文授課慢一週，尚未編入 2021 導讀。 |
| 2，同篇完成 | IHk7z51zOLw | Chinese class course intro / Rules for ML2021 | 無 | 中文課官方 PDF 33 頁、抽取文字與逐頁圖已在專案 | 中文錄影完整口述與原幀。對照中 PDF 第 5 頁中英課程關係、第 9 頁先備條件、第 11／13 頁計分與作業層級、第 22 頁 public/private、第 29 頁罰則，整理本年度可跟讀的作業路線。 |

兩支 production 都是 pending，source_read 為空，frame_count=0，沒有 local ASR 或字幕紀錄。課表原始索引把兩支都收在同一段英文提示句下；實際語言對應已由臺大官方課程頁核對。

## 已查到的年度內容

英文 PDF 第 3 頁與中文課 PDF 第 5 頁：中文錄影→中文文字→英文文字→英文語音的轉製圖；Speech Recognition 方塊上標 Expert，英文文字旁標 TA 校正。英文第 3 頁已開原尺寸投影片核圖。兩班作業公布及期限相同，英文課程講授進度晚一週。

英文 PDF 第 10 頁／中文課 PDF 第 11 頁：15 份作業各 10 分，取最高 10 份。英文第 28 頁／中文課第 29 頁列第一次違規學期分數乘 0.9、第二次不及格。先備條件與 Google Colab 說明在英文第 8 頁／中文課第 9 頁。製作時把這些規則接回已完成的 2021 作業講義，並讀完兩支錄影補齊口述例子。

## 本線盤點

課表非 assignment 列連到 83 個唯一影片 ID，其中 Colab 列的 Q4yskCCixhw 實際是 HW1 中文說明。排除這個誤連後，真正的主課與 TA 來源有 82 支：80 complete、上述 2 支 pending。Colab/PyTorch TA 與中英文技術主課均已完成；下一批不必重製同一技術內容。

本次只讀資料、查核官方對應與相關 PDF 頁，並寫這份待辦。

## 路徑與來源

- 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 語言對應核對：https://nol.ntu.edu.tw/nol/coursesearch/print_table.php?class=&course_id=921+U2620&dpt_code=9450&semester=109-2&ser_no=18372
- 英文片：https://www.youtube.com/watch?v=5pIIaLLmQ6k
- 中文片：https://www.youtube.com/watch?v=IHk7z51zOLw
- 英 PDF：sources/pdf/ml2021-introduction-2021-v6-english.pdf
- 中 PDF：sources/pdf/ml2021-introduction-2021-v6-chinese.pdf
- 既有索引：sources/notes/20261118-hundredsixtyfirst-source-survey.json，ml_unowned 第 18／19 項（零起算）。
