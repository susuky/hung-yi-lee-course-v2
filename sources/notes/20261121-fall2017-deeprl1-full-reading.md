# Deep RL（2017 秋・1）來源與閱讀路線

本篇整理陳縕儂老師在 ADL×MLDS 2017 秋季的兩個完整授課版本。兩場使用同一套主題；講義保留各自的口述例子和現場 demo。

| 來源 | 版本與讀取範圍 | 本地檔案 |
|---|---|---|
| [官方課表](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html) | 11/23、11/27 Deep RL (1) 與三份指定閱讀 | 歷年入口：[李宏毅課程頁](https://speech.ee.ntu.edu.tw/~hylee/index.php) |
| [週四完整影片](https://www.youtube.com/watch?v=hcolpnghGBY) | 111:45.296；19 段 Audio API gpt-transcribe 全文；336 張每20秒候選幀 | sources/video/hcolpnghGBY.mp4 |
| [週一完整影片](https://www.youtube.com/watch?v=yQdD_R_I6vc) | 98:09.370；17 段 Audio API gpt-transcribe 全文；295 張每20秒候選幀，另讀現場 demo 2秒密集幀 | sources/video/yQdD_R_I6vc.mp4 |
| [官方投影片](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171123+171127_DeepRL.pdf) | 79頁全文與所有原頁圖 | [mlds2017-fall-deeprl1.pdf](../pdf/mlds2017-fall-deeprl1.pdf) |
| [Ross 2013 thesis](http://www.cs.cmu.edu/~sross1/publications/ross_phdthesis.pdf) | 指定 Introduction 全文：PDF19–42／印刷3–26；最後26頁空白。另讀前頁1–7、9–11 | [ross-thesis.pdf](../papers/fall2017-rl1-ross-thesis.pdf) |
| [Sutton & Barto 指定版](http://incompleteideas.net/book/bookdraft2017nov5.pdf) | 2017-11-05 Complete Draft，共445 PDF頁；依本堂查讀41頁，詳見下表 | [book2017nov5.pdf](../papers/fall2017-rl1-book2017nov5.pdf) |
| [MUSE 正式論文](https://aclanthology.org/D17-1034.pdf) | 全文11 PDF頁／印刷327–337，含公式、Algorithm1、兩張結果表與Appendix | [muse2017.pdf](../papers/fall2017-rl1-muse2017.pdf) |
| [Silver 等 DPG](https://proceedings.mlr.press/v32/silver14.pdf) | PDF2–4，配合官稿53頁的連續action梯度 | [silver2014.pdf](../papers/a3c2017-silver2014.pdf) |

Sutton 課表原鏈為 `http://incompleteideas.net/sutton/book/bookdraft2017nov5.pdf`；實際取得同一指定日期的作者網站檔案在上表。MUSE 課表舊鏈 `http://www.aclweb.org/anthology/D/D17/D17-1034.pdf` 對應 ACL Anthology 正式 D17-1034。頁碼按本地 PDF 逐頁列出。

## 按問題讀原文

| 想算清楚的事情 | 原文頁碼 | 接到講義 |
|---|---|---|
| 一個動作為何改變下一批資料 | Ross PDF19–26／印刷3–10 | 客服、下棋、agent/environment，及 DAgger 前的資料偏移 |
| 什麼情況區間外推估差很多 | Ross PDF27–31／印刷11–15 | 三組迴歸原圖，模型真值吻合、複雜真值、模型近似 |
| DAgger 怎樣收資料與詢問專家 | Ross PDF31–37／印刷15–21 | 當前策略rollout、expert標註、歷輪聚合、互動／標註成本 |
| 各種序列應用與論文路線 | Ross PDF37–42／印刷21–26 | 控制、sequence prediction、錯誤累積 |
| RL基本要素和例子 | Sutton PDF19–24／印刷1–6 | state、action、reward、目標 |
| 有限MDP、return、value、Bellman | Sutton PDF55–73／印刷37–55 | 學生圖的轉移表、折扣回報與兩種value |
| Monte Carlo 回報估計 | Sutton PDF125–126／印刷107–108 | 完整episode與回報樣本 |
| TD bootstrap | Sutton PDF149–150／印刷131–132 | 一步target與MC baseline的差別 |
| Policy參數、theorem、REINFORCE | Sutton PDF283–289／印刷265–271 | trajectory likelihood、reward-to-go、整回合固定參數 |
| Baseline與actor-critic | Sutton PDF290–294／印刷272–276 | baseline期望為0；2017版兩行γ^t/I權重；TD critic |
| 連續action的鏈式導數 | Silver PDF2–4 | actor Jacobian乘上critic action slope |
| Selector與representation | MUSE PDF3–5／印刷329–331 | P/Q讀word context，U/V讀sense pair |
| Value reward、交替訓練與探索 | MUSE PDF5–7／印刷331–333 | sigmoid配對回饋、BCE、raw-logit Boltzmann |
| 實驗設定、評分、兩張完整表 | MUSE PDF7–9／印刷333–335 | SCWS、三個synonym資料集、實際nearest neighbours |
| Policy reward與負例極限 | MUSE PDF11／印刷337 | 完整SGNS目標、單次／期望policy gradient |

## 原稿上的符號，講義怎麼展開

官稿47頁最下行的 Bellman optimality 是實算依據：先到下一個state，再選後續action，對環境的分岔取平均。52頁 stochastic action 寫成從 policy 抽樣；53頁補上 action 平均和 occupancy 正規化。57頁的格子只有state，所以用 V 表示；59頁是 model，且它省略部分左下支路，迷宮實算沿56–58完整圖。

MUSE 的負取樣項沿 Eq4 使用 log σ(−UᵀV)；Appendix 最後的負例內積極限應趨負無窮。Eq9的條件方向依Eq6和架構圖固定為 target→collocate。原論文 MUSE-Policy 使用完整 SGNS log reward；Notebook 另外把正例 log-sigmoid 簡化例子清楚標出。交替 value 更新先更新 U/V，再計算新 y；固定舊參數的局部算例和完整次序各自列值。

AlphaGo Zero 的課堂延伸，核對[原論文摘要](https://www.nature.com/articles/nature24270)：給定圍棋規則、自我對弈、未用人類棋譜。現場 alpha 和 directional demo 保留影片真正顯示的近鄰，教師口頭分類另外註明。

## 完整錄影逐段對照

以下時間是全片STT分段區間；相鄰段重疊5秒。入文原幀的精確秒數另存 figures.json。每段全文均已閱讀。

| 錄影 | 時間 | 內容 | 講義節點 |
|---|---|---|---|
| 週四 | [00:00–06:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=0s) | 作業與本堂路線；佐為教落子、客服對話；時間順序與延遲回饋 | `route`, `teacher-feedback` |
| 週四 | [06:00–12:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=360s) | 動作改變後續資料分布；RL 目標和深度表示 | `action-data`, `rl-and-representation` |
| 週四 | [12:00–18:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=720s) | 像素、導航、機器人感測；agent/environment；中途和終局回饋 | `rl-and-representation`, `agent-loop` |
| 週四 | [18:00–24:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=1080s) | O_t、R_t、A_t 的時間索引；一串 experience；history 和 state | `time-index`, `history-state` |
| 週四 | [24:00–30:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=1440s) | 歷史摘要；agent state 和 environment state；Markov 假設 | `history-state`, `whose-state`, `markov` |
| 週四 | [30:00–36:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=1800s) | 相同現在狀態可由不同歷史抵達；全／部分可觀察；belief/RNN；reward | `markov`, `observable`, `partial`, `reward-design` |
| 週四 | [36:00–42:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2160s) | 累積回報；長期影響、攻擊延遲、犧牲棋子；灑水與清理 | `reward-design`, `long-term`, `robot-feedback`, `policy-function` |
| 週四 | [42:00–48:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2520s) | policy／actor 函數；圍棋 sparse reward；監督起步、自我對弈、AlphaGo Zero | `policy-function`, `go-self-play` |
| 週四 | [48:00–54:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2880s) | chatbot −10/+3、重複 See you；互聊與評分；Space Invaders、分數差 | `chat-reward`, `chat-self-play`, `space-invaders`, `score-difference` |
| 週四 | [54:00–60:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3240s) | 5→20 新增15；episode；應用；學生 Markov chain、return、MDP | `score-difference`, `episode`, `applications`, `student-chain`, `student-paths`, `return`, `student-mdp` |
| 週四 | [60:00–66:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3600s) | MDP 的 state/action/transition/reward；Markov 學生問答；value/policy/model | `mdp-model`, `markov`, `components`, `q-value` |
| 週四 | [66:00–72:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3960s) | Qπ 固定第一步 action；未來 reward 期望；Bellman recursive form、Q* | `q-value`, `optimal-value` |
| 週四 | [72:00–78:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=4320s) | Q* 下一狀態後的 max；棋盤狀態爆炸；函數近似與兩種 Q-network 介面 | `optimal-value`, `value-approximation` |
| 週四 | [78:00–84:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=4680s) | 網路參數與 Q-learning；sweep；deterministic/stochastic policy；目標 | `value-iteration`, `value-approximation`, `policy`, `policy-objective` |
| 週四 | [84:00–90:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5040s) | gradient ascent 更正；MC 等整局；兩種 policy gradient；環境 model | `policy-objective`, `rl1-pg-return-to-go`, `rl1-pg-deterministic-chain`, `environment-model` |
| 週四 | [90:00–96:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5400s) | value/policy/model 再整理；迷宮每步−1、格子值、箭頭；model-based/free | `components`, `maze`, `maze-value`, `maze-policy`, `maze-model`, `taxonomy` |
| 週四 | [96:00–102:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5760s) | 分類重疊；real experience/planning；tree search；探索與利用 | `taxonomy`, `learning-planning`, `explore` |
| 週四 | [102:00–108:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=6120s) | 100/10000 探索取捨；apple/rock 多義；MUSE 兩模組、selector、representation | `explore`, `polysemy`, `rl1-muse-two-jobs`, `rl1-muse-selector`, `rl1-muse-representation` |
| 週四 | [108:00–111:45](https://www.youtube.com/watch?v=hcolpnghGBY&t=6480s) | apple/blackberry 各選 sense；交替學習動畫；tie/blackberry 鄰居；作業連接 | `muse-animation`, `muse-neighbours`, `connect-homework` |
| 週一 | [00:00–06:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=0s) | Atari 作業與路線；老師指導、客服結果回饋、credit assignment | `route`, `teacher-feedback` |
| 週一 | [06:00–12:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=360s) | teacher/critics；行動改變資料；deep representations、機器人抓取 | `action-data`, `rl-and-representation` |
| 週一 | [12:00–18:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=720s) | 機器人感測與成功訊號；agent/environment；觀察、動作、回饋歷史 | `rl-and-representation`, `agent-loop`, `time-index`, `history-state` |
| 週一 | [18:00–24:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=1080s) | state/history；environment 私有資訊、agent 表示；Markov 引入 | `history-state`, `whose-state`, `markov` |
| 週一 | [24:00–30:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=1440s) | Markov 分布；fully/partially observable；完整歷史、belief、hidden state | `markov`, `observable`, `partial` |
| 週一 | [30:00–36:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=1800s) | hidden representation；reward hypothesis；長期影響、灑水清理；policy 函數 | `partial`, `reward-design`, `long-term`, `robot-feedback`, `policy-function` |
| 週一 | [36:00–42:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2160s) | 函數與 actor；Go 終局 reward、self-play、Zero；聊天 −10/+3 | `policy-function`, `go-self-play`, `chat-reward` |
| 週一 | [42:00–48:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2520s) | chat self-play 與重複；Space Invaders；0→5→10 分數差；episode | `chat-self-play`, `space-invaders`, `score-difference`, `episode` |
| 週一 | [48:00–54:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2880s) | Monte Carlo 每局更新；應用、模擬駕駛；學生圖、return、MDP | `episode`, `applications`, `student-chain`, `student-paths`, `return`, `student-mdp` |
| 週一 | [54:00–60:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=3240s) | MDP 各項符號；value/policy/model；Qπ 與向後傳回報 | `mdp-model`, `components`, `q-value` |
| 週一 | [60:00–66:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=3600s) | Q*、Bellman max；狀態空間大；函數近似 | `optimal-value`, `value-approximation` |
| 週一 | [66:00–72:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=3960s) | Q-network；i 是更新輪次；兩種 policy；gradient ascent 更正與作業 | `value-iteration`, `value-approximation`, `policy`, `policy-objective` |
| 週一 | [72:00–78:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=4320s) | policy gradient 的 Q／MC return；model；迷宮 value 與 policy 箭頭 | `policy-objective`, `environment-model`, `maze`, `maze-value`, `maze-policy` |
| 週一 | [78:00–84:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=4680s) | value/policy 解讀；model-based/free；真實互動與 planning、MCTS | `maze-policy`, `maze-model`, `taxonomy`, `learning-planning` |
| 週一 | [84:00–90:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5040s) | 探索利用；rock/apple 多義；sense selection 的回饋來源 | `explore`, `polysemy`, `rl1-muse-two-jobs` |
| 週一 | [90:00–96:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5400s) | CBOW selector、P/Q；U/V 配對；動畫；tie、blackberry；alpha 現場 demo | `rl1-muse-selector`, `rl1-muse-representation`, `muse-animation`, `muse-neighbours`, `demo-alpha` |
| 週一 | [96:00–98:09](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5760s) | directional 現場兩組詞義；value/policy 作業連接與本堂結尾 | `demo-directional`, `connect-homework` |

## 問答、口述例子與現場畫面

| 錄影與時間區間 | 保留內容 | 講義節點 |
|---|---|---|
| [週四 00:00–06:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=0s) | 佐為逐步教落子，客服對話只在最後收到不滿：延遲回饋與 credit assignment。 | `teacher-feedback` |
| [週四 06:00–12:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=360s) | 下在 A/B 位置，對手下步與往後收集到的盤面會改變；動作改變資料分布。 | `action-data` |
| [週一 12:00–18:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=720s) | 機器人看影像與觸覺，抓取成功回饋連回多個小動作。 | `rl-and-representation` |
| [週四 18:00–24:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=1080s) | 遊戲可能中途加分，也可能只在最後給分；R_t 與 A_t 的先後索引。 | `agent-loop`, `time-index` |
| [週四 30:00–36:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=1800s) | 兩段不同歷史抵達同一 state；Markov 只需保留影響未來分布的資訊。 | `markov` |
| [週四 60:00–66:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3600s) | 學生問現在 state 是否包含以前資訊；用充分的預測摘要回答，保留隨機轉移。 | `markov`, `mdp-model` |
| [週四 36:00–42:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2160s) | 環境影響、飛行中的攻擊、圍棋犧牲棋子；灑水受責、清理受謝。 | `long-term`, `robot-feedback` |
| [週四 42:00–48:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2520s) | AlphaGo imitation/self-play 與當時新發表 Zero；依原論文補明已知規則、無人類棋譜。 | `go-self-play` |
| [週一 36:00–42:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2160s) | How are you?→Bye bye 得−10，Hello→Hi 得+3。 | `chat-reward` |
| [週一 42:00–48:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2520s) | See you 重複與16歲／12歲延續對話；互聊後仍須一套明確評分。 | `chat-self-play` |
| [週四 48:00–60:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=2880s) | 週四分數0→5→20的 rewards為5、15；片段跨過54分鐘邊界。 | `score-difference` |
| [週一 42:00–48:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2520s) | 週一分數0→5→10的 rewards為5、5；遊戲終止稱episode。 | `score-difference`, `episode` |
| [週一 48:00–54:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=2880s) | 應用入口與在 simulator 學駕駛；學生 Markov chain、discount和MDP。 | `applications`, `student-chain`, `return`, `student-mdp` |
| [週四 54:00–60:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3240s) | 學生圖先有Pass節點的MRP，再改為 action-conditioned MDP；原圖的結構差別留在正文。 | `student-chain`, `student-mdp` |
| [週四 66:00–78:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=3960s) | Q先固定state/action、後續照policy；optimal式以Bellman的下一狀態後max解釋。 | `q-value`, `optimal-value` |
| [週一 66:00–72:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=3960s) | value iteration 的 i 是一次次更新的輪次；不是環境時間 t。 | `value-iteration` |
| [週四 72:00–78:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=4320s) | 黑白空棋盤的組合狀態很多；s,a→scalar 與s→全部離散動作Q兩種網路介面。 | `value-approximation` |
| [週四 84:00–90:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5040s) | 教師把SGD口語改為gradient ascent；作業用整局MC return；連續action的鏈式導數另接DPG。 | `policy-objective`, `rl1-pg-return-to-go`, `rl1-pg-deterministic-chain` |
| [週四 90:00–96:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5400s) | 迷宮每步−1、外部goal、value與policy箭頭；model圖省去左下支路，版本與頁標另說明。 | `maze`, `maze-value`, `maze-policy`, `maze-model` |
| [週四 96:00–102:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=5760s) | learning/planning與MCTS；一萬候選只熟悉一百個的探索取捨。 | `learning-planning`, `explore` |
| [週一 84:00–90:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5040s) | 探索利用的另一版說法；rock/rocks和rock-and-roll、apple多義。 | `explore`, `polysemy` |
| [週四 102:00–108:05](https://www.youtube.com/watch?v=hcolpnghGBY&t=6120s) | MUSE口述sense與cosine須回到原式；selector讀word P/Q，representation用sense U/V和dot-product likelihood。 | `rl1-muse-selector`, `rl1-muse-representation` |
| [週四 108:00–111:45](https://www.youtube.com/watch?v=hcolpnghGBY&t=6480s) | apple與blackberry各自選sense、更新representation、回饋selector；tie與blackberry原鄰居。 | `muse-animation`, `muse-neighbours` |
| [週一 90:00–96:05](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5400s) | alpha_1希臘字母近鄰、alpha_3戶外休閒近鄰；教師餐廳解釋另歸屬口述，入文原幀5740/5752。 | `demo-alpha` |
| [週一 96:00–98:09](https://www.youtube.com/watch?v=yQdD_R_I6vc&t=5760s) | directional_1天線／電子近鄰，directional_3寬窄厚薄近鄰；原幀5760/5776與教師物理／數學說法並列。 | `demo-directional`, `connect-homework` |

## 重跑實驗

[已執行Notebook](../../notebooks/fall2017-rl1.ipynb)含64格、32個程式格、7張內嵌圖。三支程式位於 `experiments/`；數值與訓練結果位於 `experiments/output/fall2017-rl1/`。Notebook重算所有保存policy的精確值、24條軌跡、兩種迷宮學法的全部更新，另算MUSE完整policy reward和交替value更新。
