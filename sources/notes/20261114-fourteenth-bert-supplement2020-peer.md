# ELMo、BERT、GPT（2019）完整互審

**通過。** 53 節正文、53 題與題解、完整原片逐字稿、官方 PDF／PPTX／講者備註、41 格 Notebook，以及全部 47 張採用圖片均已審讀。來源專項由 fifth_kd_resume 分工，完整範圍記在同名前綴的 peer-papers-kd.md／json。

## 原片與教材

原片 ELMO, BERT, GPT，2019-06-06 上傳，3890.549841 秒。ROOT 讀完 135 則本機 ASR，涵蓋 0.11–3890.55 秒；官方 BERT(v3) 共 32 頁，32 張 PPTX 與 16 則有實質內容的講者備註均已核讀。第 32 頁明示為原片結束後的課件延伸。

ROOT 以原尺寸逐張檢視 37 張原片關鍵幀、9 張實算圖和 1 張官方課件圖。清單與原生顯示紀錄在 peer-native.json。

## 原始研究

ROOT 完整讀取 ELMo 11 頁、BERT 16 頁，另核讀 ERNIE 1–4、Wu 1–2、UniLM 1–5、Insertion Transformer 1–2、SQuAD 6–7，共 42 頁。正文只對實際完整閱讀的來源標示全文。

fifth_kd_resume 完整讀取 Smith、BERT Pipeline、Edge Probing、GPT-2、BertViz、BERT has a Mouth、InDIGO 七篇共 87 頁與 Cho 更正文章。另原尺寸核讀七張關鍵論文頁。ROOT 已全文讀回此專項報告。

來源核對涵蓋隨機 ELMo 保留預訓練詞彙層的設定、scalar mixing 與累積 probe 的差異、GPT-2 CoQA／摘要／翻譯條件、doctor／nurse 的 GPT-2 small 與 greedy 設定、獨角獸從十次生成挑選及 k=40、Cho 2019 更正與 2021 更新。均無待修技術項。

## 實作與 Notebook

ROOT 完整閱讀兩支實驗程式及 41 格 Notebook（20 格程式），觀察執行序號 1–20、零錯誤輸出。原始模型訓練與輸出保留。

獨立以 NumPy float64 重建 1536 筆資料、800×64 訓練批次安排、四份語言模型權重的前向計算、全部表示、14 個 probe、反事實與延伸測試，以及混合權重、注意力與梯度、MLM、抽取式 QA、條件分布機制。共 507 項核對、740104 個數值與 3273 個精確值通過；最大絕對差 3.7169563519512394e-05。PyTorch 僅用於載入權重，沒有重訓。細項見 peer-numerics.json。

## 已完成的修正

- SQuAD 加上小寫、標點／冠詞／空白正規化、任一標準答案 EM、bag-of-tokens F1、多答案取最高分、逐題平均。gravity 與 under gravity 的例子明算 EM=0、F1=2/3，補原論文第 7 頁。
- 原片的 QA 結束機率為 .1、.2、.7；機制圖與 Notebook 已同步。
- Figure 01 改為 288 held-out sentences / 24 held-out groups；分組包含句尾時間詞，避免誤稱 held-out prefixes。僅重畫此圖並同步 Notebook 圖片。
- Figure 02 相同 type vectors 使用固定座標軸，Figure 04 圖說交代 gamma，Figure 05 描述最大座標差熱圖。
- BERT 輸入組件引用分別精確指向模型文字與 Figure 2。
- 三題改用對應概念的干擾選項，條件分布題明述兩張條件表不相容。
- Cho 文章 2021 更新定位兩處改為「頁面另有」，並已讀回。

## 格式與交接

18 處 KaTeX、103 個本機引用、35 個 PDF 頁碼引用、18 張表格、1 個程式區塊、47 張圖片尺寸與替代文字均通過；Notebook 無錯誤。格式紀錄見 peer-format.json。頁面瀏覽與正式目錄整合由本批次的 browser-review 與 completion 紀錄承接。

原片對應 2019 BERT(v3)，PDF catalog ID 是既有 ml2020-bert-v3；保留原課程與 2020 重用關聯，不把相鄰 BERT-train-v8 當成本片教材。
