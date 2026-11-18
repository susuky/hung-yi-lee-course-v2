# Harness Engineering 全片講義製作紀錄

## 已讀來源

- 主片 R6fZR_9kmIw：作者繁中字幕 3,035 則，0.000–5539.867 秒。逐段完整讀取範圍：1–300、301–600、601–900、901–1200、1201–1500、1501–1800、1801–2100、2101–2400、2401–2700、2701–3035。601–900 的一次截斷輸出已重新完整讀取。
- 官方課件 sources/pdf/ml2026-harness.pdf，共 63 頁；文字來源 sources/text/ml2026-harness.json，1–15、16–32、33–49、50–63 頁全部讀完。
- 實際媒體 sources/video/R6fZR_9kmIw.mp4，5540.559819 秒，1280×720 AV1，AAC 音軌。原下載程序 d88f761718384c389a39e35b2c92c663 已完成、exit 0，輸出全數取回。
- 舊稿 harness-feedback.json 全文已讀（原 5 節／2 題）；保留既有錨點、related、前置、routes、order 43、agent-loop 互動及日期回饋例。

## 本輪需要寫清楚的地方

- 課堂解析器函式依投影片寫 extract_emails；輸出程式碼、工具執行、實際檔案三個位置需接清楚。
- AGENTS.md 內容由 harness 載入上下文；工具權限與執行流程由程式控制。移植時對上可用工具，不把單純改檔名寫成完整環境遷移。
- ACI 的搜尋與編輯例、規劃／生成／評估、contract、Ralph Loop、跨上下文交接、不同模型適用流程都需解釋用途。
- 教材直接使用 textual gradient 正確拼字。Text2Grad（2505.22338）原論文實際會更新參數，需與課堂上下文回饋類比區分操作位置。
- 生物案例依原論文確認為 Cell Painting perturbation discovery；用來說明正確／隨機回饋的對照。
- 情緒向量以內部表徵與行為改變說明。課堂「責備」推論標為老師由實驗提出的猜想，具體工作回饋用 expected／actual／輸入重現。
- 文字回饋蒸餾需對照原論文方法，與單純把回饋加入 prompt、寫入 skill 分別說明。
- 影片口述 ToolBench 的客服例依投影片及原論文修正為 τ-bench；模擬使用者、任務達成、對話品質三個評估位置分開寫。
- PinchBench 13.5→57.9→約85 分屬課堂案例；前兩輪同時改多處設定。以未見任務／固定模型與預算解釋怎麼估計一項規則的作用。

## 已完成的原幀與講義

- 主文 41 節、30 題，從原有 5 節升級；保留 environment、three、interface、workflow、experiment 錨點，原 routes、prerequisites、related、order 43 與 agent-loop 互動。
- 51 個候選原幀全部抽取完成，候選清單 sources/frames/R6fZR_9kmIw.json，6 張接觸表 .qa/contact-sheets/R6fZR_9kmIw-1.jpg 至 -6.jpg。接觸表已全看；正文採用的 41 個原幀另逐張以實際圖像檢視。
- 採用秒數：171, 223, 315, 474, 553, 1000, 1070, 1125, 1372, 1464, 1539, 1659, 2020, 2138, 2252, 2419, 2499, 2586, 2634, 2670, 2790, 2960, 3102, 3270, 3492, 3593, 3740, 3938, 4115, 4156, 4485, 4565, 4629, 4699, 4800, 4932, 4973, 5037, 5150, 5245, 5507。
- 圖說與內容包括：原任務／找不到檔案、環境和實際操作、Agent 結構、上下文、三種調整位置、工作規則、兩篇 AGENTS 研究、ACI、編輯、CLI、規劃／產生／評估、Aletheia、Ralph、交接、模型差異、物理視覺回饋、生物回饋對照、更新位置、情緒向量與取巧、記憶、Skill、SDPO、偏好、τ-bench、真人差異、PinchBench 與 MetaHarness。
- 2 張作者實算圖 assets/diagrams/harness-feedback/parser-feedback.png、feedback-distillation.png，均已逐張檢視；由標準 Matplotlib 依實際計算產生。

## 補充來源的實際閱讀範圍

- 2601.20404v1：第 1–4 頁相關方法和結果，時間與輸出 token 中位數；第 3 頁前一次輸出末尾略截斷，因此不標全文。
- 2602.11988v1：第 1–6 頁全文；保留與課堂相應的 v1，模型、人類／LLM／無文件條件和成功率。
- 2405.15793v3：摘要、第 6–7 頁全文；搜尋與編輯消融，18.0／12.0／15.7 及 15.0／18.0／10.3。
- 2603.12273v1：第 2–9 頁全文；第 3–4 頁再次逐段讀取，核對原回答 token 機率、教師事後條件、固定教師、反向 KL 與 advantage 符號；Figure 6 的偏好勝率以該項偏好引入時的 checkpoint 為比較基準。
- 2603.10165v1：摘要與第 3–4 頁全文；binary RL、hindsight-guided OPD、後續狀態與非同步訓練。
- 2603.11245v1：摘要與第 2–6 頁全文；451 位參與者、165 任務、31 模擬器；原始 τ-bench reward 查最後資料庫狀態，另外收集互動品質評價。
- 2603.28052v1：第 1–7 頁全文，第 6–7 頁再次讀取；48.6／40.9 是三個線上分類資料集的平均 test accuracy，11.4k／50.8k 是平均額外輸入上下文 token，正文已依此寫明。
- 2505.22338v2、2602.12311、2603.26177v1、2406.12045：各自官方論文摘要，搭配完整主課字幕／PDF與原幀；正文只使用這些範圍支援的機制。
- https://transformer-circuits.pub/2026/emotions/index.html：原文已保存為 sources/text/harness-emotions-2026.txt。實際讀取字元 0–15500、14400–20400（引言與向量取得）；82500–91500（程式取巧與介入）；225200–230200（附錄當前／他人情境）。使用 Claude Sonnet 4.5，核對 7 個不可正常滿足的程式任務、desperate／calm 介入、等差數列反例。另讀 Anthropic 對應官方研究介紹。
- https://www.anthropic.com/engineering/harness-design-long-running-apps：官方全文核心段落、規劃／產生／評估 contract、Sonnet 4.5 手動重開與 Opus 4.5 繼續使用 SDK 自動 compaction。
- https://openai.com/index/harness-engineering/：官方文章的環境說明與短 AGENTS 入口／文件地圖段落。
- https://justin.poehnelt.com/posts/rewrite-your-cli-for-ai-agents/：原作者文章可機讀格式、schema、欄位與輸出篇幅的段落。
- https://deepmind.google/blog/accelerating-mathematical-and-scientific-discovery-with-gemini-deep-think/：Aletheia 自然語言 verifier、generator／reviser 與流程圖段落。
- https://ghuntley.com/ralph/：原作者對 loop、每輪工作、規格與可持續檔案成果的相關段落。
- 原有 ml2026-intro 來源範圍照舊保留，本輪不追加該來源的完整閱讀聲稱。

## 可重現例子與檢查

- 程式：experiments/harness_feedback_examples.py，已實際執行完成（exit 0）。
- 結果：experiments/output/harness-feedback/results.json；明示固定作者編寫候選，沒有 LLM 呼叫。
- Regex 六筆相同案例：v0 3/6、v1 4/6、v2 6/6。混合字元 a_b-c@example.org 的輸出依序 c@example.org、b-c@example.org、a_b-c@example.org。
- 另實際執行 workshop/run_cases.py 的 parser_v0、parser_v1、parser_v2，結束碼依序 1、1、0，通過數 3/6、4/6、6/6，與正文一致。
- 日期：2026-01-01T16:30:00+00:00 → 2026-01-02T00:30:00+08:00，UTC 日期為 1/1，當地日期為 1/2。
- 固定教師兩選項：p=.2、q=.8、rate=.5，log ratio 為 ±1.3862943611；reverse KL=.8317766167；z 梯度=-.4436141956；新 z=-1.1644872633；新 p=.2378528824；新 KL=.7311114764。
- 等差數列反例為作者手算：任意數列 [1,100,3,4] 真正總和 108，誤套首末項公式得 10。
- 主文中的教材來源、作者設定數值例、課堂 PinchBench 結果均在相鄰段落交代條件。
- 未改網站全域檔；未新增雜湊、完整性機制、備援或持續驗證層。

## 交接

- 完整稿先保存 .qa/harness-feedback-full-draft.json，再升級既有 content/lessons/harness-feedback.json。
- 主文與數值由作者完成，正式頁先維持 draft；逐片紀錄維持 partial／reviewed false，等待 root 全文同行覆核與網站閱讀檢查。

- 同行覆核版面修正：43 張圖均依實際影像加入 width／height，保留 lazy loading 時的版面高度；原幀 1280×720，實算圖按各檔實際尺寸。已刪除 rules-evidence 圖說中多餘的反面提醒。
