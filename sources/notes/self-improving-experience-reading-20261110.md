# Self-improving experience：來源閱讀與實作紀錄

日期：2026-11-10  
作者：learning_methods  
正式稿：content/lessons/self-improving-experience.json  
正式 SHA-256：32481833287496b75b2239e06a3fa56295c21a8094cad69040c72da4506623be  
初稿 SHA-256：91a22cfed6a348a05d34445db13f1dbd00b59088406fc6789c5abf3531d23da4  
範圍：31 節、14 題、27 原片幀＋4 實算圖＋1 原投影片。

## 課程來源全文

- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php
- 原片：https://www.youtube.com/watch?v=cQLKVzbwN7I
- 原片時長：4148.1 秒，1280×720。
- 影片：sources/video/cQLKVzbwN7I.mp4，SHA-256 97f0e2fa0a35d2a2d54cedaa2a9b63cffc3faa254f42edcdf315da2aa4c0f9a9。
- 創作者繁中字幕：sources/transcripts/cQLKVzbwN7I.zh-TW.json，2115 cues，0.033–4147.343 秒；SHA-256 07d3c579db0dac20ffe8e868d7c6f865bb272d2a3168cf808d5eac7e272f510d。
- 官方 PDF：sources/pdf/ml2026-self-evolving-agent.pdf，64 頁全文已讀；SHA-256 2e2f6114c8cd29edcbd00ca219e697ce6f6471f027857105238b6a590f862ed6。
- PDF 全文抽取：sources/text/ml2026-self-evolving-agent.json，SHA-256 e1cc5f9cc2f2a9c893a8b44c88f1f74e281050adaf6b35c7a1ebfb146041dc46。
- 64 頁標準原投影片位於 assets/slides/ml2026-self-evolving-agent/page-001.webp 至 page-064.webp。

字幕全文讀取區間（0-based cue，兩端包含）：

| cues | 起訖秒數 |
| --- | --- |
| 0–219 | 0.033–476.375 |
| 220–439 | 476.375–897.763 |
| 440–659 | 897.763–1338.236 |
| 660–879 | 1338.236–1747.712 |
| 880–1099 | 1747.712–2165.196 |
| 1100–1319 | 2165.196–2609.64 |
| 1320–1539 | 2609.64–3019.716 |
| 1540–1759 | 3019.716–3441.137 |
| 1760–1979 | 3441.137–3903.532 |
| 1980–2114 | 3903.532–4147.343 |

內容依序涵蓋任務目標、模型與 harness、OPRO、GEPA、ALMA、DGM、聯合提示／權重更新、目標變化、TTT、能力保留、HyperAgents、改進器學習、SEAL、meta-learning、TTT 層／Titans／Nested Learning、狀態生命週期、內在動機與代理評分。最後的生物與電影類比，轉為正文的狀態保存、PDF 評分條件與搜尋目標算例。

## 第一手補讀範圍

| 論文版本 | 實讀 PDF 頁碼 | 核對內容 |
| --- | --- | --- |
| 2507.19457v1 | 1–4、5–7 | GEPA framework、per-instance ParetoSelect、feedback/pareto split |
| 2510.04618v1 | 1–4、5–6 | ACE Generator/Reflector/Curator、delta merge、offline與online評估 |
| 2505.22954v1 | 1–4、5–6 | DGM固定基礎模型、code agent、archive與SWE/Polyglot staged evaluation |
| 2602.07755v1 | 1–4 | ALMA meta-memory designs、general_update/retrieve、static search evaluation與dynamic部署 |
| 2605.09315v1 | 1–4、5–7 | CPE workflow/skill能力保留、局部Hessian假設、實驗表 |
| 2603.19461v1 | 1–4、5–6、57–59 | HyperAgents task/meta code；Appendix E.5可改parent selection及五次run範圍 |
| 2506.10943v1 | 1–4 | SEAL inner SFT / outer ReSTEM、reward stop-gradient、Algorithm1 |

每份 PDF 與逐頁文字的本地路徑、SHA 與大小，存 sources/notes/self-improving-experience-artifacts-20261110.json。來源欄保留上述逐篇閱讀範圍。對原論文框架的說明，與本文預先列定的五個候選規則、線性快速記憶、二元通道算例分別標明。

HyperAgents 的主實驗使用固定 parent selection；可修改 selector 的五次實驗在 Appendix E.5。實讀第 57–59 頁，測試平均 .428/.491/.532，原文 p>0.05。SEAL 第 1–4 頁核對內層 SFT、外層 ReSTEM 與 reward stop-gradient。目標符號另重讀原字幕 cues 1900–1995：課程用 L 表示依描述形成的更新目標，帶帽 L 表示人真正想達成的結果。

## 原圖逐張閱讀

- 36 張候選原幀全部透過 native view_image 原尺寸閱讀，採 27 張。
- 每張保留／捨棄理由、實際採用節點：sources/notes/self-improving-experience-frame-review-20261110.json。
- 1745、1765 秒為追加抽取，用於持續 TTT 與每題重設 TTT 對照。
- ACE 原投影片 29、30 頁重新查看。第 29 頁是 Dynamic Cheatsheet；正文採第 30 頁 Generator／Reflector／Curator 流程。
- 四張實算圖已逐張看過。兩張 PDF 預覽從完整原檔全頁寬、y=0–190 重繪，保留右側裁切邊界與完整 PDF 下載。
- 原幀與圖像記錄不以 contact sheet 取代逐張閱讀。

原幀抽取：
- f9adcfffffc441be9c9530b27cbf05df：原 34 幀，exit 0，cursor 215，輸出已全讀。
- 13ee63687c2c403ebf010883c7167a23：補 1745／1765，exit 0，cursor 215，輸出已全讀。
- dcb3c1dc1a85442b9e828afb91d8e461：表格區重繪，exit 0，cursor 1110，輸出已全讀。

## 實作與數值

- experiments/self_improving_experience_examples.py：321 行，SHA-256 5adb585a4b6b6feaf6237a3f8d71fafda68f05c3861087142f9b4455a5a69b43。
- experiments/output/self-improving-experience/results.json：3811 行，SHA-256 875d991d5cb45aa305348d117bff924cb1f6c4fa0aa0fae12b0384e143ecfaa9。
- 五個候選在八題 dev 實際 render 40 份 PDF；選定後原版與新版在四題 held-out render 8 份。
- 分數從儲存 PDF 的向量矩形、文字 span、字級、頁面方向與首列座標讀回；跨頁非 ID 欄序與每頁 ID 完整比對。
- 初版輸出已逐組讀完；針對實際 PDF header／完整文字比對的修訂後，再逐項讀完全部 48 份產物條件與實際欄名。
- 最後執行 aff233b40de5464e823f57b0dd6ae7ba：exit 0，cursor 490，29 checks 全過，輸出已全讀。
- 修訂後 readback ad9b651e30cc40608188d15742dd6ca7：exit 0，cursor 20182，輸出已全讀。
- 五候選、40 次 dev 與 8 次 held-out 範圍在正文明寫；評估不使用語言模型。
- 候選池採每題並列最佳計數 6/5/6/6，D05/D06 全零仍各計一次；新增全過候選後嚴格支配前四者。
- 快速記憶明寫單位 key 與 η=1 的一步寫入條件，梯度形狀、外積、kᵀq 干擾項與兩種步長損失皆有手算。
- 預測誤差曲線使用半平方損失的完整期望梯度，圖上報告平方誤差。
- 互資訊以 base-2 計算，先固定狀態與一步二元通道，再說明對動作分布最大化。

重跑命令：
~~~text
.venv/Scripts/python.exe experiments/self_improving_experience_examples.py
.venv/Scripts/python.exe .qa/render-self-experience-table-clips.py
.venv/Scripts/python.exe .qa/validate-self-improving-render.py content/lessons/self-improving-experience.json
~~~

## 交叉覆核

Math scoped peer 已通過：
- sources/notes/math-cross-self-improving-experience-20261110.md
- SHA-256 c3b27836d49a5f496225b19c54ccbf965a0102d047bc9969904800d609cb7a60
- 321 行程式全文；results 的 archive、fast memory、MI、selection、checks 群組；67 項獨立重算通過。
- 獨立證據 .qa/math-experience-independent-review-20261110.json，SHA-256 4738b2f0e02b772b852ba479843c1369a5f4c1d4084dbe3990123ec379fcdb3b。

Root 已讀 321 行程式、修訂後全部 48 份 PDF header／row 回讀與主要結果；四張實算圖及最後裁切版兩張 PDF 圖均實看通過。31 節與 14 題全文已由 root 獨立覆核通過；正式差異也已逐項確認。Root 另外實看原幀 817、2225、2834、3818 秒與 ACE 第30頁，並核對 GEPA、DGM、ALMA、HyperAgents、ACE、SEAL、CPE 第一手段落。

初稿 scoped validation：
- .qa/self-improving-experience-render-check-20261110.json
- lesson SHA 91a22cfed6a348a05d34445db13f1dbd00b59088406fc6789c5abf3531d23da4
- 151 公式、32 圖、114 本地引用，HTML 保留與 vendored KaTeX 全過。
- formulas：.qa/self-improving-experience-scoped-formulas.json，SHA-256 456117de09dd2ecf719bf29e69bfe73fae99263b136c0e0e31aab53460c1d4f8。
- 8f181c5e501f419e84161331699738d3：exit 0，cursor 586，輸出已全讀。


## 正式收尾

- root peer：sources/notes/root-self-improving-experience-peer-20261110.md，SHA-256 a36dcda0d4f77fc9e2a736fabf059cf052e05e67c7ffd40978169a80ecbb4846。
- 最後改動：GEPA 本輪可抽選集合與候選歷史分開表述，第6題同步；HyperAgents .428/.491/.532 明列論文評審與機器人 reward 設計兩種任務；sources.read 兩筆文字收短；status=ready。
- 正式 scoped render 已重跑：dba28ce806fe45878b38a13c06c57c55，exit 0，cursor 592，輸出已全讀。
- 正式報告 .qa/self-improving-experience-render-check-20261110.json 對應 lesson SHA 32481833287496b75b2239e06a3fa56295c21a8094cad69040c72da4506623be。
- 151 式、32 圖、114 本地引用全過；公式檔 SHA 456117de09dd2ecf719bf29e69bfe73fae99263b136c0e0e31aab53460c1d4f8，公式內容與初稿相同。
- 下集全文與圖文已完成；來源 acquisition 的 full_source_read=true、authoring_status=complete。
- 單一來源製作紀錄：sources/production/author-self-improving-20261110.json。
- 三篇整合：sources/notes/self-improving-integration-20261110.json。

