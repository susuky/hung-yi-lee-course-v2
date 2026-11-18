# BERT Introduction and Fine-tune：獨立互審

結論：**通過，可整合。**

講義 `bert-introduction-finetuning-2020` 的 48 節、48 題、28 張採用原幀、9 張實算圖與 46 格 Notebook 已完整核讀。來源、數值與圖文修正均已讀回，無待修項目。

## 來源與圖文

- 105 段完整 ASR、官方 Train(v8) 80 頁及 29 則非空 notes 均已讀完；第一片主要對應第 1–37 頁。
- BERT、ELMo、UniLM、Houlsby adapters、PALs、Hao 初始化分析、Turc 小型 BERT、SST 共 8 篇 96 頁全文；另核讀 SuperGLUE 第 1–3 頁的歷史評測圖。
- 28 張原幀與 9 張實算圖全以原尺寸逐張檢視。已對照資料軸、左右方向、圖例、實際可見內容、alt 與 caption。
- 圖片修正涵蓋 460 秒的詞表、550 秒的 reuse、2440 秒參數數量軸、2575 秒權重學習註記、2890 秒左右曲面方向。來源文字修正涵蓋 MRPC 任務名與 BERT Figure 2 的 PDF 頁碼。

## 獨立數值

另寫 float64 functional BERT，逐步實作 Q/K/V、post-residual LayerNorm、GELU 與插在原 residual 之前的 adapter。未匯入作者模型類別，保存權重保留原狀。共 **14,227 項、14,159,873 個數值或文字值全部通過**；最大絕對差為 **1.953627256989776e−5**。

核對範圍包括：

- 原始 SST-2 文字的選取、去重、WordPiece、標籤與 320 × 16 批次計畫。
- 五條路線的全部 512 筆 train、872 筆 heldout 前向；初始與最後權重、CLS、機率、NLL、混淆矩陣和 4,360 列逐句 CSV。
- 兩層凍結 CLS 快取、初始八句的參數梯度範數／最大值／是否存在、各群可訓練參數與凍結權重。
- 四句 bank 的四個表示階段、三組單獨還原、16 組 encoder 插值，並確認分類頭固定在各自最後權重。
- Fraction／NumPy 手算的合法問答範圍、prefix mask、梯度 168、任務頭參數量與十任務儲存量。

五路 heldout 答對數依序為 **599、605、611、635、575／872**。完整微調與隨機初始化的配對計數為共同答對 476、只有完整微調答對 159、只有隨機初始化答對 99、共同答錯 138。第二層還原後 628／872 與 NLL 0.5980647 的結果亦已重建。

## Notebook 與跟做

Notebook 46 格／22 程式格的原始碼、文字與 HTML 表格輸出均已讀完，執行序號 1–22，無錯誤輸出；已保存五路各 320 次更新，共 1,600 次真實更新。160 步跟做會替換既有 STEPS、產生新 batch plan，並使用另設 OUT／FIG；繪圖與分析均沿同一組目錄讀寫。

繪圖程式原本把淨增答對數寫死為 60，作者已改成由當次配對計數相減。預設結果仍為 159−99＝60，改步數後會顯示相應差值。底座、訓練數值與預設圖未改動。

## 格式與可讀性

68 條 KaTeX 全通過；37 張圖的尺寸／alt、63 個唯一本機引用、14 個含 caption／thead／scope／可鍵盤捲動容器的表格、3 個可聚焦 pre 均通過。首圖 eager。48 題的答案、解釋與選項索引皆已逐題核讀。

## 檔案

- 數值：`sources/notes/20261114-fourteenth-bert1-2020-peer-numerics.json`
- 完整讀取／原尺寸檢圖紀錄：`sources/notes/20261114-fourteenth-bert1-2020-peer-reading.json`
- 格式：`sources/notes/20261114-fourteenth-bert1-2020-peer-format.json`
- 獨立重算程式：`.qa/20261114-fourteenth-bert1-2020-peer-independent.py`

正式整合由 root 續做；本次互審範圍為第一片 `1_gRK9EIQpc`，同課表其餘影片與作業仍依各自紀錄處理。
