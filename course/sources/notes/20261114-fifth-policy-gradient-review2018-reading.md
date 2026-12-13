# 2018 Policy Gradient Review — 完整讀源與作者交接

## 來源與本輪範圍

- 影片：z95ZYgPgXOY，DRL Lecture 1: Policy Gradient (Review)，2018-06-09 上傳；媒體實長 2748.778231 秒（45:48.778），640×480。
- 創作者繁中字幕：sources/transcripts/z95ZYgPgXOY.zh-TW.json，479 cues，0–2748.1 秒，全文已讀。
- 補讀：sources/transcripts/z95ZYgPgXOY.caption-gaps.asr.json，5 段、8 cues；既有 faster-whisper small／CPU int8／batch 4。原片時間範圍 6–38、153–288、314–368、2453–2474、2592–2628 秒，全數已讀。
- 正式既有內容完整讀取：reinforcement-basics 33 節、26 題；reinforcement-learning-workshop 55 節、48 題。兩篇已具備完整 score function、RTG、baseline、同批平均偏差、loss reduction、detach、off-policy 重要性權重、實際 Gym 訓練。
- 官方 PDF：sources/pdf/ml2020-ppo-v3.pdf，29 頁。全 29 頁在第四批 PPO 互審時已讀，本次對照前 16 頁與原片。
- 官方 PPTX：sources/slides/mlds2018-ppo-v3.pptx，29 頁；逐頁文字與對應 notes 全部已讀。notes 依 slide relationship 對應，保存在 sources/text/mlds2018-ppo-v3-pptx.json。

本次補 reinforcement-basics，共 14 節／24 題。保留既有推導與兩步遊戲，增加原課的三動作有限採樣、baseline 的更新時序、原課 +5／−5 credit 圖、折扣符號翻轉、記憶策略的局部 score 梯度及實跑。原片 implementation 與 fresh-rollout 圖放在既有對應段落旁。

## 全片對照

| 原片秒數 | 內容 | 講義承接 |
|---|---|---|
| 0–36 | 片頭、課堂與 HW4-1 的安排；約 4:40 助教介紹作業 | pg2018-control-demo；歷史課程安排保留於本紀錄 |
| 36–94 | PG → 改用另一策略資料 → 加約束 → PPO 的課程路線 | pg2018-fresh-batch；連到既有 PPO 專篇 |
| 94–153 | DeepMind／OpenAI 發表先後的課堂回憶與 demo 導入 | 開場保留兩團隊展示的用途；發表先後屬老師帶不確定語氣的回憶，未延伸成確切日期主張 |
| 153–288 | DeepMind 動作展示、旁白、滑鼠操作與學走路的評論 | pg2018-control-demo，205／240 秒原幀 |
| 288–360 | OpenAI 追紅球、白球撞擊、倒地起身與人生玩笑 | pg2018-control-demo，295／315 秒原幀；必要動態回看片段 4:50 |
| 360–453 | PG review；actor、environment、reward；HW4-1／Go 例子 | 原有 loop／episode-objective；pg2018-control-demo 說明固定環境與計分規則 |
| 453–599 | Policy network、pixels、歷史觀察、RNN、機率抽樣 | 原有 policy-output；pg2018-observation-memory 與記憶實驗 |
| 599–713 | s/a/r、右移 0 分、開火 5 分、episode、total reward；r_t／r_(t+1) 記法 | 原有 delayed-credit、episode-objective；沿用目前講義的動作後 reward 慣例 |
| 713–949 | 軌跡乘法、環境隨機性、可更新的策略因子 | pg2018-probability-factors；原有 fixed-policy-randomness |
| 949–1096 | Reward random variable、完整期望 | 原有 episode-objective／two-step-game／fixed-policy-randomness |
| 1096–1333 | Gradient ascent、score function、黑箱 reward、環境導數消去 | 原有 why-log-probability／exact-gradient；pg2018-probability-factors、pg2018-memory-gradient |
| 1333–1522 | 收資料、記錄實際 action、計算 log probability、更新後重新收樣本 | 原有 update-loop／one-update；pg2018-fresh-batch |
| 1522–1776 | 分類實作、sampled action 標籤、reward-weighted log likelihood | pg2018-collected-action；原有 weighted-cross-entropy |
| 1776–2092 | 全正 reward、三動作圖、漏抽動作、baseline、持續平均 | pg2018-missing-action／pg2018-moving-baseline；原有 baseline／baseline-variance／batch-baseline |
| 2092–2458 | 原課 +5,0,−2 與 −5,0,−2；整局 vs 從當前起算 | pg2018-history-credit／pg2018-credit-variance；原有 past-rewards |
| 2458–2467 | 老師問有無問題、等待後繼續 | ASR 補讀；未出現學生問題內容 |
| 2467–2619 | 折扣、時間越遠乘更多 γ；口述 1+3γ−5γ² | pg2018-discount-sign；原有 discount 保留外層 γ^t 與目標起點推導 |
| 2619–2745.62 | State-dependent baseline、advantage 的策略上標、critic 預告 | pg2018-advantage-reference；原有 critic、stale-data |
| 2745.62–2748.778 | 片尾 | 媒體尾段已對齊字幕結束 |

## 字幕與口述的讀法

- 31:44 左右字幕把機率／log probability 的和寫成 0。正文使用 softmax 機率總和 1；score 的機率加權平均為 0，兩處各沿實際公式說明。
- baseline 段的 Pong 0–21 是課堂的正回饋例子。本文直接建立明確的 [20,4,1] 回饋環境，沒有把這個口述分數區間套到現代 Gym 環境。
- 153–288 秒補讀含操作滑鼠與 demo 旁白，字幕的長空檔主要是播放展示。
- 314–368 秒補讀恢復人生比喻；正文只留一小段與動作目標／擾動相連的敘述。
- 2592–2628 秒 ASR 的術語誤辨保留在原始檔；公式依官方第 16 頁和相鄰創作者字幕，使用 1+3γ−5γ²。
- 原片最後把回報減任意 baseline 合稱 advantage。新增段落將標準 Q^π−V^π 與一般 Q^π−b 的條件期望寫清楚，兩種 baseline 的策略梯度都以同一個三動作枚舉核對。

## 原幀

沿用 scripts/extract_keyframes.py 取得 45 張候選，全部逐張原尺寸看過，未以接觸表代替採用圖檢視。候選秒數：
38, 150, 180, 205, 240, 270, 295, 315, 335, 355, 400, 440, 510, 590, 640, 700, 785, 865, 940, 1020, 1108, 1190, 1278, 1335, 1435, 1510, 1602, 1648, 1705, 1760, 1830, 1905, 1958, 2010, 2078, 2150, 2220, 2290, 2398, 2450, 2530, 2590, 2610, 2690, 2730。

採用 18 張：
38, 205, 240, 295, 315, 590, 940, 1278, 1510, 1648, 1760, 1905, 1958, 2078, 2220, 2450, 2530, 2730。

1108 秒公式尚未完整展開，改用 1278 秒；270 秒示範的角色離開中心，改採 205／240 秒；相同動畫的重複圖以完整步驟保留。所有圖維持 640×480，首圖 eager，22 張總圖像均有正確 width／height。

## 實際執行

- Notebook：notebooks/20261114-policy-gradient-review2018.ipynb。
- 程式：experiments/policy_gradient_review2018.py。
- 結果：experiments/output/policy-gradient-review2018/results.json。
- 執行紀錄：experiments/output/policy-gradient-review2018/notebook-execution.json。
- 沿用既有 PPO Notebook executor 的執行部分，在同一 namespace 順序跑 12 格；24 個總 cells，4 張圖已嵌入實際輸出，0 errors。
- 最後執行：2026-11-13T23:45:08.645291+00:00 至 23:45:13.391284+00:00，exit 0。
- 環境：Python 3.12.14／NumPy 2.5.4／PyTorch 2.15.0+cpu／float64。
- 三動作完整期望、九種兩筆批次、EMA 九路徑、credit 四結果、八筆 165 計數組合均完整枚舉。
- 信用分配的錯向機率另外用 Fraction 獨立算得 6137/32000 = 0.19178125，與結果檔相符；零梯度事件機率為 378/390625。
- 記憶策略的完整期望梯度、逐軌跡 score 梯度與四個有限差分相符。detach h₂ 讓 w/u 梯度歸零。
- 兩組各 9600 局、19200 次觀察、150 次更新。最後完整期望成功率：只看末張 0.5；記憶 0.9612769694073287。
- 4 張圖都已逐張原尺寸看過；discount 圖相近 γ 的標籤重疊已改成圖例，重新執行與檢圖後通過。

## 交接檢查

94 個正文 KaTeX 公式，0 errors。24 題均四個選項，答案索引與題解核對。28 個本地引用路徑存在；新段落 insert_after、章節錨點及跨篇 ID 都存在。8 個表格均有 caption、thead、th scope、tabindex=0 的可捲動容器；3 個 pre 都有 tabindex=0。

正式 content、catalog、README、PROJECT_NOTES、app、CSS、browser、build、commit 均由根代理承接，本輪作者只寫自己的來源、圖片、Notebook、實驗、獨立增補與交接。
