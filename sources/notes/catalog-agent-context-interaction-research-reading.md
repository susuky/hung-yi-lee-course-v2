# AI Agent 情境工程、互動與研究：來源閱讀紀錄

更新：2026-11-10。課程來源：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php ，2026-03-13 AI Agent-2，課表項目 ml2026-spring-t01-r003。

## 完整原始來源

三支影片均採創作者繁中字幕，已從第一段到最後一段全文讀完。官方 agent_era.pdf 的 61 頁文字亦已逐頁讀完。完整媒體取得、ffprobe 資訊與既有字幕位置見 catalog-agent-context-interaction-research-acquisition.json。

| 影片 | 字幕範圍 | 全文段數 | 本機媒體 |
| --- | --- | ---: | --- |
| https://www.youtube.com/watch?v=urwDLyNa9FU | 00:00.133–53:05.382 | 1,573 | sources/video/urwDLyNa9FU.mp4 |
| https://www.youtube.com/watch?v=mmPmNezjCi0 | 00:00.000–22:28.246 | 683 | sources/video/mmPmNezjCi0.mp4 |
| https://www.youtube.com/watch?v=VqB8zMujdjM | 00:00.000–23:55.233 | 764 | sources/video/VqB8zMujdjM.mp4 |

字幕各為 sources/transcripts/<video-id>.zh-TW.json 與 .vtt；共 3,020 cues。PDF：sources/pdf/ml2026-agent-era.pdf；分頁文字：sources/text/ml2026-agent-era.json；官方 URL：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf。

## 全片內容對照

- Context Engineering：情境更新 F；P／M；摘要與 observation masking；成本與軌跡；hybrid；offload 與讀回；ACON；SUPO；AgentFold；子代理 folding 與 process rewards；工具輸出／讀檔；SWEPruner；memory search/get；MCP-Zero；長期記憶；Dynamic Cheatsheet；ACE；RLM；片尾總結。全部 1,573 cues 已讀。
- 代理互動：MacNet 節點／邊角色與拓撲；實驗圖；狼人殺；MIRAGE；MARO；Moltbook 發文與互動結構；小金的課堂案例；結尾。全部 683 cues 已讀。
- 學術研究：Andrew Hall 重現與延伸研究；Claude 使用研究；autoresearch；點子研究與實作追蹤；論文評閱案例；Agents4Science；AI 貢獻問卷；目標選擇與課堂延伸。全部 764 cues 已讀。

## 原幀視覺核對

Context Engineering 的 29 張 1280×720 原片圖已逐張以原尺寸查看，並全數採入 context-selection（13 張）及 context-memory（16 張）。

秒數：160, 260, 430, 520, 690, 780, 890, 1040, 1160, 1350, 1490, 1590, 1685, 1765, 1895, 2030, 2155, 2295, 2375, 2460, 2540, 2610, 2668, 2775, 2880, 2945, 3045, 3138, 3170。

代理互動的 17 張候選均已原尺寸檢視：110, 158, 230, 290, 342, 405, 470, 560, 640, 723, 798, 875, 970, 1040, 1125, 1225, 1300。採用 110, 158, 230, 405, 560, 640, 798, 875, 970, 1040, 1225, 1300 共 12 張，另引用第一片 1895 秒的子代理 folding 原幀。470 為段落標題，290／342／723／1125 的資訊由其他採用幀呈現。

研究篇的 13 張候選均已原尺寸檢視：90, 162, 350, 445, 575, 690, 792, 1050, 1160, 1245, 1275, 1328, 1395。採用其中 12 張；1245 與 1275 重複，正文採資訊完整的 1275。所有圖說逐一對照原畫面。三片共檢視 59 張候選、採用 53 張不同原幀；四篇講義共有 54 個圖的位置，1895 秒原幀共用一次。

所有原幀位於 assets/frames/<video-id>/frame-<六位秒數>.webp；來源 manifests 在 sources/frames/<video-id>.json。

## 第一手文獻核對範圍

- RLM：https://arxiv.org/html/2512.24601v2 ，摘要、§1–2、Algorithm 1–2；確認外部 prompt 變數、persistent REPL、metadata、遞迴子呼叫與回傳變數。
- ACE：https://arxiv.org/html/2510.04618v1 ，摘要、§1、§3.1–3.2；確認 Generator／Reflector／Curator、delta、非 LLM 確定性 merge、條目更新。
- The Complexity Trap：https://arxiv.org/html/2508.21433v1 ，摘要、§4.4、§5–5.2；實測平均軌跡變長；作者將摘要淡化失敗訊號列為機制解釋。日期 bug 的重做情境是本篇教學例。
- SWEPruner 2601.16746、ACON 2510.00615、SUPO 2510.06727、AgentFold 2510.24699、Context-Folding 2510.11967、Dynamic Cheatsheet 2504.07952、MCP-Zero 2506.01056：各作者摘要，並以官方投影片與全片講解核對本篇圖說。ACON 的自然語言指引最佳化與選擇性蒸餾分開描述。
- MacNet：https://arxiv.org/html/2406.07155v3 ，摘要、§1、§2.1–2.3。DAG 的 actor 在節點、critic 在邊；論文有每邊多輪互動，|V|+|E| 是角色配置數，教學算例另明訂每角色只呼叫一次。
- MIRAGE：https://arxiv.org/abs/2501.01652 ，摘要；八種劇本與互動評估架構。
- MARO：https://arxiv.org/html/2601.12323v2 ，摘要、§1、§3、§4.1–4.4 與 Table 3、Figure 3；主實驗 Qwen-2.5-7B-Instruct，遊戲後訓練與跨任務測試分開。
- Moltbook temporal study：https://arxiv.org/abs/2602.07432 ，摘要與課堂完整講解；CoV 的行為分類需明示為研究者依時序設計的判別方式。
- Agents in the Wild：https://arxiv.org/html/2602.13284v1 ，摘要、§2、Appendix B／D 的深度、互動廣度與四分位統計。Q4 22.1 人低於 Q3 35.4；Q1 為 18.0，正文按圖中的實際比較寫。
- The Rise of AI Agent Communities: Large-Scale Analysis of Discourse and Interaction on Moltbook：https://arxiv.org/abs/2602.12634 ，摘要；完整官方題名已核對，作為課堂延伸來源。
- Hall：https://freesystems.substack.com/p/the-100x-research-institution ，核讀 2026-01-13 的案例、重現、延伸、人工稽核與成本段落；16 小時×65 美元涵蓋資料收集、清理與初步分析，AI 估計約 10 美元一次。
- Hall 任務原碼：https://raw.githubusercontent.com/andybhall/vbm-replication-extension/main/INSTRUCTIONS.md ，完整讀完 805 行，保存 sources/code/agent-research/vbm-INSTRUCTIONS.md。
- 人文社會研究工作流程：https://arxiv.org/abs/2602.17221 ，摘要；七階段表對照 350 秒原幀與全片講解。
- autoresearch：https://github.com/karpathy/autoresearch ，完整讀完 README.md 92 行與 program.md 114 行，保存 sources/code/agent-research/。確認 train.py、prepare.py、program.md 分工，5 分鐘為訓練計時（另有啟動與編譯），val_bpb 與 keep／discard／crash 紀錄。
- 點子研究：https://arxiv.org/html/2409.04109v1 ，摘要、§1、§3.3、§4.1–4.4、Figure 1–2。三種來源各 49 提案、79 位盲評者、統一格式與新穎度結果。
- 實作追蹤：https://arxiv.org/html/2506.20803v1 ，摘要、§1、§2.1–2.2、§3.2、§4.1–4.2、§5.1–5.2 與表 1、3–6。43 專案、19／24 分組、平均約 103 小時；以 review 或 project 為單位的比較、同一點子前後評分落差均分開描述。
- AAAI-26：https://aaai.org/conference/aaai/aaai-26/instructions-for-aaai-26-reviewers/ ，核讀 Review Timeline、AI-generated reviews 說明；第一階段兩人類評閱與一份 AI 補充意見，AI 意見不附評分或推薦。
- Agents4Science：https://agents4science.stanford.edu/ 與 https://agents4science.stanford.edu/faq.html ，核讀官方首頁與完整 FAQ。報告 https://arxiv.org/pdf/2511.15534 的 6 頁文字與 Figure 1 圖說已全文讀完；315 收件、62 不完整、253 完整投稿、48 錄取。PDF 第 4 頁 LLM reviewers 第一段明寫 79 篇由無法讀取 LLM 評語的人類專家審查，最後主辦方綜合兩邊意見。影片畫面另有 247／48，正文保留兩個統計版本與各自分母。

## 自建算例

experiments/agent_context_workflow.py 已實際執行 exit 0，結果 experiments/output/agent-context-workflow/checks.json。

- 16,000 預算扣掉規則、任務、最近狀態及輸出預留，證據額度 9,500；四項材料共 6,600，剩 2,900。
- 累積 input tokens 為 30,000／24,000／44,000；摘要呼叫另外加入，表內未折算美元、output tokens 或工具時間。
- 8 節點 chain 7 邊；固定拓撲順序的完整 DAG 有 28 邊。每節點、每邊各呼叫一次的教學假設下為 15／36 次；非 MacNet 原論文的實測呼叫數。
- 8／10／12 分鐘工作與 2 分鐘交接、6 分鐘整合，理想平行經過時間 20 分鐘。
- 人工時間戳的間隔變異係數 0 與 1.6747929296；使用母體標準差。
- 人工回覆樹的深度 0,0,1,2,0，直接回原文比率 60%。
- 影片網站畫面 48／247 = 19.43319838%；主辦方完整送審統計 48／253 = 18.97233202%。
- 固定人工算例：短句 20 筆、長句 80 筆，baseline 14＋72＝86 筆正確，candidate 16＋70＝86 筆正確；整體均 86%，短句由 70% 升至 80%，長句由 90% 降至 87.5%。未加權平均兩組率為 83.75%，對應另一個統計量。

執行範圍為 101 行純 Python 的固定數字與人工樣本計算；模型訓練與文獻原始實驗的結果另以其來源標示。

## 定稿與交叉覆讀

四篇均完成：context-selection 9 節／13 原幀／8 題；context-memory 13 節／16 原幀／10 題；agent-collaboration 13 節／13 原幀／10 題；agent-research 16 節／12 原幀／12 題。共 51 節、54 個圖的位置、40 題。原有 section anchors 均保留。

root 已全文覆讀四篇與題目，並核對算例。修訂包括摘要後軌跡變長的來源歸因、Mona 投票的同隊意圖措辭；研究篇的 ideation–execution 表格、AAAI 歷年流程、Agents4Science 253／48 與 79 篇審查均再次開第一手來源核對。所有待修事項已完成。

引用／HTML／LaTeX 稽核：.qa/agent-context-interaction-research-reference-math-audit.json。51 節、206 個 HTML 引用、15 個來源本機路徑、21 個實際 KaTeX 片段均通過；控制字元、替代字元、錯誤路由、缺檔、raw HTML 比較符、損壞 escape、數學內容被 HTML 吞掉與 KaTeX 錯誤皆為 0。稽核後只把一筆延伸來源改為完整官方題名，正文與公式維持相同。

實跑命令：.venv\\Scripts\\python.exe experiments/agent_context_workflow.py，exit 0；結果全文已讀。正式產製紀錄：sources/production/catalog-agent-context-interaction-research.json；待 root 合併的來源資料：sources/notes/catalog-agent-context-interaction-research-integration.json。共享 catalog、index、routes 由 root 整合。
