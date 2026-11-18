# 2019 ELMo／BERT／GPT 補充：七篇原文互審

**來源內容通過。** 七篇共 87 頁、Cho 的更正全文，以及講義引用這些來源的 12 節均已核讀；相關題解也已讀回。沒有待修的機制、數字或研究條件。

本報告由 `/root/fifth_kd_resume` 獨立完成。ROOT 另負責整份講義、原片／官稿、Notebook、模型數值與全部採用圖片；兩份紀錄合併後構成全篇互審。

## 實際讀取範圍

| 原文 | 完整頁數 | 主要核對 |
|---|---:|---|
| Smith, Contextual Word Representations, v2 | 10 | 整數 ID、分散表示、type／token、blood bank |
| Tenney, BERT Rediscovers the Classical NLP Pipeline, v1 | 8 | scalar mixing、累積 probe、Toronto 例子 |
| Tenney, What Do You Learn from Context?, v1 | 17 | Randomized ELMo、詞彙層與正交權重、固定 encoder |
| GPT-2, Language Models are Unsupervised Multitask Learners | 24 | 四種規模、問答／摘要／翻譯、抽樣與附錄全部範例 |
| Vig, Visualizing Attention, v2 | 6 | 三種視圖、doctor／nurse、small＋greedy、null attention |
| Wang & Cho, BERT has a Mouth | 7 | 勢能、錯誤條件分布推導、固定長度逐位置替換 |
| Gu et al., InDIGO, v2 | 15 | 相對位置、逐步插入、順序潛變數、完整實驗與附錄 |

七份 PDF／抽文的確切路徑、逐頁清單和對應 section ID 已列在同名 JSON。另以原尺寸閱讀 Pipeline 第 3、4 頁、Edge Probing 第 8 頁、BertViz 第 3 頁、GPT-2 第 20 頁與 InDIGO 第 4、15 頁，共 7 頁。InDIGO 第 4 頁的抽文混有 LaTeXiT 資料，第 15 頁日文抽文也失真，兩頁均以原圖補讀。

## ROOT 指定的六個重點

### 第 16 節：隨機 ELMo

Edge Probing 第 5 頁及註 6 說明：保留預訓練 lexical layer，將其上 LSTM 與 projection 權重換成隨機正交矩陣。第 8 頁 Figure 2 再明列這個設定。講義已把此對照和本次整個雙向模型的初始化區分，敘述相符。

### 第 36 節：層權重與分數增量

Pipeline 第 2–3 頁 Equation 1–4 支持正文。Scalar mixing 是由訓練學到的參數；累積 probe 使用第 0 到第 ℓ 層，再以開發集分數相減。Figure 2 的深色柱／外框柱分別對應兩者。Toronto 例子在第 4 頁 Figure 3：模型先偏向 GPE，辨認出被 smoked 的 ARG1 後轉向球隊 ORG。正文和第 36 題均符合。

### 第 42 節：GPT-2 的任務條件

GPT-2 第 6–7 頁 §3.5–3.7、Table 4 核對如下：

- CoQA 使用文章、對話歷史和 A:，greedy 解碼，開發集 55 F1。
- CNN／Daily Mail 加 TL;DR:，top-k=2 產生 100 token，再取前 3 句；ROUGE 三項平均 21.40，Random-3 20.98，Lede-3 31.55。
- 翻譯前綴包含句對示例，再用 greedy 產生新句；WMT14 英→法 5 BLEU、法→英 11.5 BLEU。

正文保留了示例上下文和固定模型權重這兩個設定，第 42 題亦相符。

### 第 44 節：doctor／nurse

BertViz 第 3 頁 Figure 4 及註 4 明確使用 GPT-2 small、greedy top-1。She 較注意 nurse、He 較注意 doctor 的圖與文字相符。後續的 head 干預是講義提出的操作方向，沒有被寫成該論文已完成的因果實驗。

### 第 46 節：獨角獸

GPT-2 第 20 頁 Table 13 caption 明列從 10 次生成中挑選，k=40。正文、來源頁碼與第 46 題正確。Table 7–12 的未挑選範例和同一前綴多次取樣也已全文閱讀。

### 第 50 節：Cho 更正

已完整讀取作者 2019-05-28 更正與頁面明示的 2021-06-09 更新。更正指出改動一個 token，也會透過其他位置的輸入改動那些勢能，故原稿 Equation 3 不是 Equation 1–2 所定 joint 的條件分布。正文四格例子的乘積、1.18 正規化常數、.125 與 cross-odds 16／3.5 均相符。

只有一處頁面位置用語：2021 更新現在位於文章開頭，因此來源標籤與 sources.read 的「文末另有」應寫為「頁面另有」。ROOT 已明確承接這個整合文字修正；2019／2021 的年份與技術解讀均正確。

## 其餘引用與題解

第 2、3 節與 Smith 第 1–6 頁相符；第 38、41 節的 causal LM、pre-LN 與 GPT-2 Table 2 相符。第 45 節把 null attention 保留為作者的解釋假設。第 49 節的 BERT 逐位置替換與 InDIGO 相對位置／插入敘述，分別對上兩篇第 3 頁的程序。

已讀題目 2、3、16、36、38、41–46、49、50；來源相關答案與解釋沒有待修項。模型與實驗輸出維持作者保存版。
