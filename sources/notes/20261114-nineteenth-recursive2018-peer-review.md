# Recursive Network：完整互審

狀態：通過。審閱者：/root。日期：2026-11-15T01:41:54+00:00

全文讀完 50 節與 50 題、52 段主轉寫及 54 段補轉寫、15 頁官方 PDF、15 張 PPT 與 10 份非空備註、26 頁 HW2-2 助教資料、五篇共 50 頁論文，以及訓練程式與 35 格 Notebook。

逐張原尺寸檢查 51 張正文圖、9 張 Notebook PNG、12 張論文原頁。修後重新打開張量熱圖與 Notebook 對應 PNG。

獨立 NumPy 重建 PTB 解析、抽樣、詞表及全部 18 組最佳權重的 forward。966 項檢查、71,522 個數值通過，最大絕對差 8.34685e-6；每組 300 句 dev、500 句 test、9 個 probe、12 組改樹評估均已核對，test 類別完全一致。另獨立算共享梯度、tensor 四區塊及數值微分、MV-RNN、Tree-LSTM 與加法/交互項算例。訓練 Notebook 的 18 次實訓輸出與程式全數閱讀；獨立數值重算的範圍是保存的最佳權重及列出的算例。

## 已修正

- HW2-2 perplexity：Generated replies are scored by the provided external language model q(y_t|y_<t). Conditional generator reference NLL is explained with input x. Lesson, question and Notebook synchronized.
- Video date：2017 recording changed to 2017 publication; metadata supplies upload date 20170324 and no recording date.
- Frame 412：Alt and caption describe V(w_Aw_B) != V(w_A)+V(w_B) and the very good tree; not examples remain explanatory prose.
- Frame 662：Alt describes labels, outputs and Train both f and g; no paper citation claimed.
- Official page 12：Alt now names negative incredibly dull and neutral definitely not dull.
- MV low rank：Source range extends to page 5, where UV+diag(a) and rank 3 occur.
- Tensor derivative：Source range extends to page 7 for (V+V^T)z.
- TA execution time：Ten-minute test runtime explicitly excludes model download.
- Paper SST results：Tree-LSTM embedding-condition numbers identified as five-run means.
- Notebook prose：Seed 11 stated directly without an unnecessary defensive comparison.
- Tensor plot legibility：Text color follows actual cell luminance; cells 1,9,10 rerun, WebP and PNG opened natively after change.

23 個正文公式 KaTeX 通過，全部本地連結、圖片尺寸及 Notebook 輸出完成檢查。待主代理完成桌面／手機整合。
