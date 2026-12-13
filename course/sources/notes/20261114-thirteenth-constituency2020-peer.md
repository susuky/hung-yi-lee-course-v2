# Constituency Parsing 2020：獨立互審

**結論：通過，可交主代理整合。** 48 節、48 題、27 張原片關鍵幀與 8 張實算圖已完整核讀；所有提出的來源定位與圖說修正都已讀回確認。

## 來源與圖文

讀完 82 段完整 ASR、官方 24 頁 PDF、24 份對頁的 PPTX notes，以及 Stern 2017（10 頁）、Dyer 2016（11 頁）、Vinyals 2015（9 頁）、Liu 2017（12 頁）全文。27 張採用原幀與 8 張實算圖逐張原尺寸檢視，另核對 Stern 的邊界差／CKY／margin 原頁、Liu 的轉移規則／結果表，以及 Vinyals 的 attention 圖。

正文保留了原來源的重要差異：課堂 ADJV 字樣按片語內容解釋為 ADJP；Dyer 與 Liu 的資料切分及實驗結果分開呈現；Liu 的 FINISH 文字與形式規則差異有註明。Seq2seq 的 Figure 4 是沿詞序移動的例子；跳過字的觀察屬原文另述、未列圖的例子。

已修正 Stern 與 Dyer 的節號／頁碼、七張原幀的空間描述、第 6 題的樹定位，以及無監督段的延伸語氣。修正只涉及文字、來源連結與題目表達，計算與模型保留原值。

## 獨立數值

20261114-thirteenth-constituency2020-peer-numerics.json：**5,567 項、3,207,529 個數值全部通過**，最大絕對差為 **1.2128938923439136e-5**。

另寫 NumPy float64 LSTM gates 與 MLP，從保存權重重建初始模型 80 句開發集、600 次更新模型全部 640 句，以及 400 次更新模型的開發／測試集。以保存 logits 獨立寫 memoized tree DP，核對每個 span 的最佳標籤、切點、chart 分數、完整樹與評分。另由原始 199 個 MRG 檔重做清理、分割、詞表、標籤與 gold spans；未匯入作者模型或覆寫作者輸出。

逐項核對內容包括：

- 97,381 個參數、2,310 詞表、37 標籤，以及 480／80／80 句切分。
- NULL 相對分數與完整 all-span joint log probability 的等價關係。
- 四字五棵樹、五字十四棵樹、CKY 14 分與局部切分 8 分。
- Structured hinge 的 8→7、正負梯度與一步直接更新。
- 13 步 top-down、14 步 in-order、每一步堆疊／buffer、合法動作遮罩與 softmax 梯度。
- 全測試集 local TP 327／predicted 531／F1 0.4725433526；CKY TP 325／predicted 520／F1 0.4734158776；交叉對數 24→0。
- 實際句子的漏標、刪除正確 NP、金融句根標籤，以及長度／未知詞分析。
- 400 次更新模型的開發 F1 0.4332075472 與測試 F1 0.4422492401；其初始化與 600 次流程一致。

CKY 的 F1 小幅上升與 TP 減少同時成立。稿件用實際句子把這個結果解釋清楚，也保留了正確 NP 被移除的反例，讓搜尋約束與預測品質都能直接從計數和樹上理解。

## Notebook、題解與格式

42 格 Notebook 的 20 格程式已依序執行，execution counts 為 1–20，輸出沒有 error。來源程式 708 行與 Notebook 全部讀完；48 題正解、選項及解釋均對上原來源和獨立計算。

格式報告 20261114-thirteenth-constituency2020-peer-format.json 通過：45 條 KaTeX、35 張圖的實際尺寸與 alt、56 個本機引用、13 張表及 11 個 pre。首圖 eager；表格含 caption、thead、th scope，以及具可存取名稱、可鍵盤操作的捲動容器；pre 可聚焦。

## 交接

完整閱讀清單見 20261114-thirteenth-constituency2020-peer-reading.json。目前無待修項目。正式整合、課表狀態與桌機／手機頁面驗收由主代理接續。
