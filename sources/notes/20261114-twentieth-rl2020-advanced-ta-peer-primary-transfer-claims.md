# RL 2020：六篇原論文互審

**已通過。** 六篇共 134 頁全文已讀完，涵蓋參考文獻、附錄、表格與圖說；另逐張檢視 21 張關鍵原頁。已對照正式稿第 3、4、13–22、30 節與 13 題題解。

## 來源與閱讀範圍

| 原論文 | 全文頁數 | 原頁檢視 |
|---|---:|---|
| AlphaGo，2016 | 20 | 3、8、13 |
| AlphaGo Zero，2017，UCL unformatted 稿 | 42 | 4、5、6、24、26 |
| AlphaZero，2017，arXiv v1 | 19 | 3、4、12、14 |
| MuZero，arXiv v2 | 21 | 3、12、15 |
| Dreamer，2020，arXiv v3 | 20 | 4、14、20 |
| rlpyt，2019，arXiv v2 | 12 | 3、4、6 |

## 講義內容核對

### 3 · sample-efficiency

環境樣本數與真實時間是兩個成本座標；CPU workers 可搭配 GPU batch action inference。

Figure 1–3 的採樣與更新配置、Figure 8 三個橫軸支持講義。TA 示意數字的歸屬已明列。

來源：rlpyt2019 第 2、3、4、5、6 頁。

### 4 · families

policy gradient、deep Q learning、Q-function policy gradient 三族與延伸方向。

rlpyt 原文三族列表吻合；model/meta/multiagent 被講義作為後續方向，原文 p9 也列為可延伸研究。

來源：rlpyt2019 第 1、2、9 頁。

### 13 · alphago-pipeline

SL policy 學棋譜，RL policy 自我對弈，value 學其結果；搜尋 prior 使用 SL policy，另有快速 rollout。

p3 明列 P=pσ，說明 RL policy 單獨較強而 SL policy 的搜尋效果較好；p8 value 資料使用 SL prefix、uniform move、RL suffix，每局抽一筆。講義概括準確。

來源：alphago2016 第 1、2、3、4、7、8 頁。

### 14 · alphago-zero

雙頭網路 p/v，搜尋 visitsπ 與 terminalz，平方值誤差＋cross-entropy＋L2；400局且勝率>55%才接替best。

loss 見 p6 Eq1，gating 見 p24 Evaluator；原稿公式、勝率方向與角色都正確。引用頁碼已修。

來源：alphagozero2017 第 2、3、4、5、6、23、24、25、26、27 頁。

### 15 · alphazero-rules

每遊戲獨立訓練，規則提供合法動作／轉移／終局；和局值0；800 simulations；latest network replaces gating。

p3–4 明列 continual latest network 並省去 evaluator；p14 明列 800 simulations，規則與方向性對稱敘述吻合。

來源：alphazero2017 第 2、3、4、12、13、14、15 頁。

### 16 · muzero-three-functions

h 表示、g reward/state、f policy/value，學決策所需 latent dynamics。

Figure1 與主文三函數相符，訓練目標未引入像素重建；內部模型及真實環境角色交代準確。

來源：muzero2019 第 2、3、4、13、14 頁。

### 17 · muzero-search

Q+U，U 與 P√ΣN/(1+N) 成比例，係數隨總造訪調整且 Q 正規化；reward+γvalue backup。

Appendix B p12 c1=1.25/c2=19652 與 min-max Q 均吻合。PDF 這幾頁是搜尋／資料產生附錄，已移除引用中『訓練偽碼』字樣。

來源：muzero2019 第 3、4、11、12、13 頁。

### 18 · muzero-unroll-training

K=5 unroll、policy/value/reward 損失對準真實資料與搜尋 targets；Reanalyze 用最新模型重搜舊狀態。

v2 p5 與 Appendix H p15 已明文包含 Reanalyze；80% updates 使用 fresh policy、n=5 與 target value network 是該版本內容，正文敘述成立。

來源：muzero2019 第 3、4、5、12、13、14、15 頁。

### 19 · dreamer-world-model

RSSM deterministic recurrent 與 stochastic latent、posterior/prior、reconstruction/reward/KL，30D Gaussian、H15、γ.99、λ.95。

Appendix A p14 的連續控制設定完全吻合；採用的是 Dreamer（2020，arXiv v3）的版本。

來源：dreamer2020 第 2、3、5、6、13、14、15 頁。

### 20 · dreamer-actor-gradient

在 imagined trajectories 中，actor 透過可微世界模型的輸入導數取得回報梯度，世界模型參數固定。

p4 reparameterized tanh Gaussian、p5 fixed world model/value regression stop-gradient 均對齊；講義鏈式法則解釋正確。

來源：dreamer2020 第 3、4、5 頁。

### 21 · lambda-return

有限 horizon 的 λ-return 混合與遞迴手算。

p4 Eq5/6 符合。r=(1,0,2)、nextV=(.4,.7,0)、γ=.9、λ=.6：G2=2、G1=1.332、G0=1.86328；G0=1.36+.207λ+1.053λ²，導數在 .6 為1.4706。

來源：dreamer2020 第 4、5 頁。

### 22 · search-or-imagined-training

MuZero 模型用於當下搜尋；Dreamer 模型用於 imagined actor training；保留 Finger Spin 弱項。

表格機制吻合。Dreamer p20 Finger Spin498.88、D4PG985.70，環境步數分別5M/100M；講義定性負結果成立，來源補 p17/20。

來源：muzero2019 第 3、4、5 頁；dreamer2020 第 3、4、5、6、7、17、20 頁。

### 30 · large-scale-throughput

平行／非同步採樣和梯度更新時序可各自選擇；比較樣本與牆鐘成本。

p3 synchronous DDP、p4 asynchronous sampling/optimization、p8–9 §6.2 no asynchronous optimization 明確支持；引用補 p8–9。

來源：rlpyt2019 第 2、3、4、5、6、8、9 頁。

## 已同步的引用修訂

- AlphaGo Zero：第 2–4、27 頁改為第 2–6、23–27 頁。損失式在第 6 頁，400 局且勝率超過 55% 的門檻在第 24 頁。
- MuZero：第 11–13 頁是規則模型比較、搜尋與資料產生，原引用的「訓練偽碼」改為這些附錄內容。
- Dreamer：補第 17、20 頁，讓逐任務曲線與 Finger Spin 的表格數字有直接位置。
- rlpyt：補第 8–9 頁，涵蓋 §6.2 對最佳化同步方式的明文說明。

四項均已同步正式稿、作者 draft 與 part2／part3。

## 閱讀記錄

完整頁碼、版本網址與 21 張原頁檢視筆記見 sources/notes/20261114-twentieth-rl2020-advanced-ta-peer-primary-transfer-reading.json；逐項核對見 sources/notes/20261114-twentieth-rl2020-advanced-ta-peer-primary-transfer-claims.json；修訂檔案見 sources/notes/20261114-twentieth-rl2020-advanced-ta-peer-primary-transfer-corrections.json。
