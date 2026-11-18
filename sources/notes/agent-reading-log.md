# Agent 系列講義的素材閱讀紀錄

更新：2026-11-10

## 成品

已完成十篇獨立主題講義，檔案位於 content/lessons，狀態 ready：
- agent-tool-loop：AI Agent：一句要求如何變成一連串操作
- context-selection：上下文工程：把下一步用得到的資料交給模型
- context-memory：記憶與壓縮：長任務怎麼接得下去
- agent-collaboration：多代理協作：怎麼分工才值得多開幾個Agent
- harness-feedback：Harness：讓模型能找到檔案、採取行動並收到有效回饋
- evaluation-agent：評估Agent：把成功定義到實際產出的結果
- self-correction：自我修正：模型改答案時，哪些情況真的會變好
- self-improving-experience：從經驗學習：讓下次的 Agent 少走同一條冤枉路
- self-improving-training：自我產生訓練資料：題目、答案與驗證器如何接成循環
- agent-research：研究型 Agent：把好點子接到可驗證的實驗

每篇包含問題情境、機制說明、具體例子、原投影片圖解與兩題有解析的練習。互動位置為 agent-loop 與 self-correction。工作例子與算例由講義重新設計，原課程案例在正文標明來源時間。

## 已讀官方投影片

全文閱讀採用官方 PDF 的每頁文字，並逐圖檢視成品中實際使用的原投影片。

| source_id | 全文頁碼 | 官方 PDF |
|---|---|---|
| ml2026-intro | 1–60 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/intro.pdf |
| ml2026-agent-era | 1–61 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf |
| ml2026-harness | 1–63 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/harness.pdf |
| ml2026-self-correction | 1–65 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf |
| ml2026-self-improving | 1–62 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Improving.pdf |
| ml2026-self-evolving-agent | 1–64 | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/self-evolving-agent.pdf |
| genai-ml2025-agent | 1–77 | https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Agent.pdf |
| genai-ml2025-evaluation | 1–96 | https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Evaluation.pdf |

總計 548 頁。每篇的 sources.read 另列實際引用且目視核對的頁碼。2026 Self-Improving 的出題者／解題者／驗證器圖已對照原圖，使用第 46 頁。

## 已讀字幕

以下是實際逐段閱讀範圍，全部為來源下載所得的 creator zh-TW 字幕。完整檔案放在 sources/transcripts/{video_id}.zh-TW.json，每個 cue 帶 start、end、text。範圍以完整相關主題段落為單位整理。

| video_id | 已讀時間 | 內容 |
|---|---|---|
| 2rcJdFuNbZQ | 22:00–80:00 | 模型呼叫、system prompt、工具迴圈、子代理、技能、記憶、心跳、排程、壓縮 |
| urwDLyNa9FU | 00:00–53:05，全片 1,573 cues | Context Engineering，含外存、ACON、AgentFold、子代理、過濾、按需載入、ACE、RLM |
| mmPmNezjCi0 | 00:00–22:28，全片 683 cues | 協作拓撲、遊戲互動、社交平台觀察；講義採用協作段落 |
| VqB8zMujdjM | 00:00–23:55，全片 764 cues | 研究執行、想法與實作研究、論文回饋、研究目標 |
| R6fZR_9kmIw | 00:00–10:00；30:00–51:00；65:00–76:00；79:00–85:00 | 小模型修改程式、工具介面、工作流程、作品回饋、技能累積、回饋學習、Agent 評估 |
| m3i2mk5hs8U | 40:00–74:00 | 自我修正 workflow、內外部回饋、四類轉移、算力比較、ReVISE、RLVR |
| s06mSAGN4gM | 07:00–31:00；44:00–54:00 | 蒸餾、自我修正版資料、代理獎勵、評分、熵訊號、出題／解題／驗證循環 |
| cQLKVzbwN7I | 06:00–26:00 | Harness 更新、GEPA、演化候選集合、記憶和 workflow 搜尋、參數與提示聯合更新 |
| lVdajtNpaGI | 84:00–110:07 | RAG 重排、句子篩選、工具檢索、記憶、摘要、子代理 |
| dWQVY_h0YXU | 00:00–15:00；40:00–65:00 | Benchmark、metric、exact match、LLM judge、評分偏誤、速度成本、平均與穩定性 |

## 補充論文

下列論文已讀摘要，正文機制另與課程 PDF、字幕交叉對照：

- SWE-agent：https://arxiv.org/abs/2405.15793
- τ-bench：https://arxiv.org/abs/2406.12045
- Confidence v.s. Critique：https://arxiv.org/abs/2412.19513
- GEPA：https://arxiv.org/abs/2507.19457
- ACE：https://arxiv.org/abs/2510.04618
- Absolute Zero：https://arxiv.org/abs/2505.03335
- Can LLMs Generate Novel Research Ideas?：https://arxiv.org/abs/2409.04109
- The Ideation-Execution Gap：https://arxiv.org/abs/2506.20803

## 驗證

十篇 JSON 均可解析，引用的 PDF 與 56 張不同的投影片圖片全部存在。圖片已透過 agent-sheet-01 至 08、agent-extra-01 至 07 與 Self-Improving 第 46 頁原圖逐組檢視。來源圖的頁碼、替代文字與圖說已對照。所有練習的答案索引位於選項範圍內。

講義按主題整合來源；來源總表可依各篇 sections 與 sources.read 對應影片段落。
