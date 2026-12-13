# 2018 Imitation Learning 增補互審

- 審稿：fifth_kd_resume
- 作者：final_links_images
- 日期：2026-11-14
- 結論：通過，可交 root 合併與桌機／手機檢查。
- 範圍：`sources/notes/20261114-seventh-imitation2018-additions.json` 的 17 節、32 題；`experiments/imitation_perspectives2018.py`；13 個 code cells 的已執行 Notebook。

## 全文與來源

完整讀取新增 17 節與全部 32 題、既有 `content/lessons/imitation-learning.json` 的 35 節。新增內容與既有講義的銜接合理：停車實訓放在 reward ambiguity 後，課堂問答接 alternating IRL，第三人稱接既有 GAIL 分布訓練，句子生成接片尾延伸。新增的四／五示範權重更新、第三人稱特徵實訓與固定分數的 actor 更新各自帶來可操作的內容。

本次獨立閱讀的原始資料：

- 創作者繁中字幕 595 cues，以及四段 recheck 的 114 cues；完整影片範圍已涵蓋。ASR 的現場空白／播放片段以原幀和可辨識的講者回答對照。
- 官方 IRL (v2) PDF 全 20 頁、PPTX 實質 notes，確認 notes 按 slide relationships 對頁，六份 notes 位於 2、8、10、11、12、17 頁。
- Stadie 等人的 Third-Person Imitation Learning v1 全 16 頁。
- Abbeel 等人的停車論文全 8 頁，經公開 PDF 鏡像閱讀，包含最後一頁 Table I。原研究資料由人駕駛 Junior 收集；每種風格五示範，採四訓練、一留出。新增九節點實驗明確作為另建教學實作。
- SeqGAN 原始論文頁面的摘要，核對以完整序列判別分數、Monte Carlo continuation、policy gradient 銜接中途 state-action 的說法。

來源：
- https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/IRL%20(v2).pdf
- https://arxiv.org/pdf/1703.01703v1
- https://doi.org/10.1109/IROS.2008.4651222
- https://scispace.com/pdf/apprenticeship-learning-for-motion-planning-with-application-43ul7h3xt2.pdf
- https://arxiv.org/abs/1609.05473

## 獨立計算

`sources/notes/20261114-seventh-imitation2018-peer-numerics.json` 保存 1,338 項檢查，涵蓋 3,403 個數值，全部通過。最大絕對差為 1.7763568394002505e-15。審稿 helper 是 `.qa/20261114-seventh-imitation-peer-numerics.py`；以獨立路線列舉、NumPy 解析梯度與動作計數重算，未匯入作者的訓練函式。

1. 停車圖獨立列舉 48 條路線，逐項核對五個特徵。A→H→P 從前進檔出發，確有兩次換檔。三組成本表、初次 hinge 更新、1,600 次更新歷程與增加 A 示範後的權重均相符。
2. B 的成本相等線為 2r+s=6.25，A 為 r+s=7.375；margin=1 的訓練條件分別是 6.75、7.875。四示範得到 r+s=4.0806465，A 短倒車成本 10.411293；加第五示範後成本為 18.000777，高於外圈 17。圖中 margin 0 決策線與文中 margin 1 訓練條件分開標明。
3. 六參數手算確認 gradient reversal 只反轉回特徵的 domain 梯度；domain head 自身仍正常下降交叉熵。λ=0 路也訓練 domain head，回特徵的 domain 梯度為零。
4. 兩路各 2,000 次 SGD 的參數、每 20 次歷程、source/target 評估與換背景的特徵差均相符。輸入明示為手工進展量與背景代號，target 任務標記保留給評估。
5. 固定兩路學到的任務分數，各以 seed 2018、64 個單步回合、120 次 REINFORCE 更新。獨立用 Bernoulli 動作次數計算梯度，逐次 θ、p、期望 reward 與環境進展均相符。最終靠近機率 0.67910625035、0.98146345572。
6. 句子機率 0.324、總 NLL 1.12701176319、平均 token NLL 0.2817529408、第二步 logit 梯度 (-0.25,0.15,0.10) 全部相符。

第三人稱段落把原論文的兩時點共享特徵、expert/novice 任務分支與 domain 分支接線交代清楚。原論文 §5.2 有 -log D_R 的文字，而 Algorithm 1 明列 expert probability；新增 actor 實驗明確採後者，並固定已學分數完成策略更新。完整原流程的交替 novice rollout 與本練習的受控分段訓練也各自交代。

## 原幀、圖表與題目

原尺寸檢視全部 36 張候選原幀：
16、185、260、340、401、448、481、513、580、727、850、1008、1148、1195、1265、1350、1394、1458、1472、1484、1495、1504、1518、1544、1585、1627、1694、1708、1737、1754、1790、1840、1885、1900、1965、2010 秒。

正文採用的 11 張原幀與全部 7 張實算圖逐一對過 alt、圖說、數字及時間連結。另檢視官方 PDF 第 14、15、18、19、20 頁，以及 Stadie 論文第 6、9 頁。兩張「目前畫面」已使用相同顏色與標題；後續畫面才呈現靠近／退遠差異。

全部 32 題已逐題對照正文與數值。選項索引正確、選項無重複，解說中的成本、梯度、互動步數、reward gap、token NLL 均成立。

## 檔案與呈現核對

- 110 個 KaTeX 表達式：使用專案 vendor 實際 render，0 errors。
- 18 張圖片：實際檔案尺寸與 HTML 宣告全部相符。
- 22 個本機連結：檔案全部存在。
- 17 個 insert_after：依指定順序全部可解，與既有內容合為 52 節且 ID 無衝突。
- Notebook：13 個 code cells，保存輸出 0 errors。
- 跟做參數 DOMAIN_LAMBDA、ACTOR_UPDATES、TRAIN_STARTS 在程式與 Notebook 中均可修改，後續更新與圖例使用相應變數。

檢查紀錄：
- `sources/notes/20261114-seventh-imitation2018-peer-structure.json`
- `sources/notes/20261114-seventh-imitation2018-peer-katex.json`
- `sources/notes/20261114-seventh-imitation2018-peer-numerics.json`

## 修正驗收

作者已將 `im2018-actor-results` 標題改為「reward 都接近 0.98，靠近的機率卻不同」，讓標題與單步距離環境一致。已 fresh-read 驗收。本文、實驗數值與圖說目前沒有待修項目；root 接續正式合併與實際頁面檢查。
