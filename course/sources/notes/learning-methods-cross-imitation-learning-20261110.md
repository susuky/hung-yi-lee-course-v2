# Imitation Learning — learning_methods 完整交叉覆核
日期：2026-11-10
結論：PASS；已提出的操作片段修正完成，沒有待修數學、來源條件或圖說。

## 固定版本與實際閱讀範圍
- 草稿：.qa/math-imitation-learning-draft.json
- 最終 SHA256：8d478650c633f67e04fcdc0b9aa02bd0c8c7b4df9d457eb82f50186e73db01e9
- 初審 SHA256：bd2bb7c46938350838164b7397a7604accbaa887d6cd96c81fe996f28678a174
- 全文逐節閱讀 31 節、全部 20 題與各題解析。
- 程式全文：experiments/math_imitation_examples.py，482 行，SHA256 f6668b3852886c4eb85e7df9e70c3b861ae32f02662a6ef7fbe769a1f025ea91。
- 原始結果：experiments/output/imitation-learning/results.json，2,063 行，SHA256 38ea78280e04224005a1115717cf440c55e1bcc58c154aff64357d4ce585f3f4。
- 20 組結果的全部語義欄位、保存矩陣、機率、訓練 checkpoints、rollout 記錄與 68 項檢查均完整讀完。
- 3 張實算圖以 PNG 原尺寸查看；正文使用對應 SVG。
- 7 張原影片幀以原尺寸查看，秒數為 523、1190、1385、1405、1443、1458、1500。
- 本次原片範圍為以上 7 幀。作者的完整字幕與其他原幀讀取紀錄由作者 reading ledger 提供。

## 獨立數值重算
證據：.qa/learning-methods-imitation-independent-review-20261110.json
SHA256：da46ded81a322523208ae8627c569e4fab851fef6e469feff7a7777f2699a531
獨立使用 JavaScript 閉式、保存策略的確定性 rollout、保存權重的 softmax 與直接次方計算，359 項核對全數通過，最大絕對差 7.496447906873982e-11。原訓練紀錄保持不變。

1. BC 交叉熵、p−onehot 梯度與一步 logits 更新均吻合。兩個相反動作的平方誤差最小值為中間動作，條件化目標可分開兩種示範。
2. 吸收式偏離模型的逐步錯誤率、幾何級數總和 3.712790616、聯集上界 4.2 正確；正文說清楚代價在動作與風之後計算。
3. 用保存的三輪 greedy policy 重新走全部 20 組測試風，平均成本 7.4／2／2 與動作準確率吻合。三份代表軌跡的每個前狀態、動作、後狀態均對上，240→288→336 標註量也和各狀態計數一致。
4. 兩組 IRL 權重都使示範路徑最高，未見過的 idle 路徑卻有不同排序；約束不等式、單位範數 witness 與 reward gap 正確。
5. MaxEnt 初始梯度 (−4/15,1/30)、Hessian、解析權重 (log6,log3)、資料 entropy 均吻合。用每個 checkpoint 的保存權重重新算 softmax／NLL，七個 checkpoints 全相符。
6. Guided Cost Learning 的重要性權重、Z=1.75、未加權平均 0.6875、最佳 proposal 與成本梯度方向正確。最優 proposal 使權重常數化，與方差降至 0 一致。
7. GAIL 的本文標籤約定是 expert=1，得到 D*=expert/(expert+policy)。JS、最優判別目標、判別器梯度、固定 D 的 actor 梯度、一步政策更新與 envelope 有限差分均吻合。
8. GAIL 所存八個 checkpoints 各自的 D*、JS 與機率總和均重新核算。單一持續狀態、entropy coefficient=0、exact expectation 的設定清楚。
9. 圖像像素距離與手定義座標距離、goal relabeling 的 reward 與 TD target、fitted latent prior 的母體均值／變異數均相符。
10. Skew-Fit 按 replay 每筆記錄抽樣，總區域質量含出現次數。α=−1 結果均勻、α=−0.5 的四個機率與 entropy 正確。以 q_i^(1/2^t) 直接算 0–8 輪的分布，與保存迭代全部一致。
11. 四個 goal/state joint distribution 的 H(G)、H(S)、MI 與命中率均獨立加總。交換兩個目標得到 MI=1、命中率=0 的例子，清楚表達多樣性與指定目標到達的條件。

## 第一手來源核對
### Guided Cost Learning
- 正式來源：https://proceedings.mlr.press/v48/finn16.html
- 本機 sources/papers/math-imitation-gcl-finn16-text.json，SHA256 f2bf328442f048305967b0b9c03841a46c9f95ac2ac6b4814e2e1be28990c44a。
- 完整讀 PDF 第 2–4、7–8 頁。
- 核對 p(τ)∝exp(−c)、分割函數重要性估計、成本梯度、局部動態與線性 Gaussian policy、KL 限制及 cost/policy 交替更新。
- §6.2 的實機兩任務為 25–30 kinesthetic demonstrations；Table 1 的 pouring 10.0／84.7／34.0 與影片上的 20%／68% 分開標明，正文一致。
- PDF 第 8 頁對固定 learned cost 再最佳化與直接 policy 表現的差異，正文說明符合原文。

### GAIL
- 正式來源：https://proceedings.neurips.cc/paper/2016/hash/cc7e2b878868cbae992d1fb743995d8f-Abstract.html
- 本機 sources/papers/math-imitation-gail-ho2016-text.json，SHA256 12a2ef25a4f1fbba13dd8f2483829db8361e113d3e640c1eeebae93da84ee634。
- 完整讀 PDF 第 3–7 頁，含 occupancy／regularizer／JS 推導與 Algorithm 1。
- 原文的 D 為 learner=1；講義明定 expert=1，經 D↦1−D 換標籤後的公式與 reward 方向正確。
- 正文以 (1−γ) 正規化 occupancy，有限三動作例的 JS 採 1/2 權重，常數 −log4+2JS 正確。
- 小實驗明列 exact D 與表格政策；原法的 Adam discriminator／TRPO actor 與實驗設定另有來源說明。

### RIG
- 原來源：https://arxiv.org/abs/1807.04742
- 本機 sources/papers/math-imitation-rig-nair2018-text.json，SHA256 44cc8347ae0d8ada5217d303e377a7ec83c9ecec2278b36b45bfe44d2b7dd9f3。
- 完整讀 PDF 第 3–5 頁，核對 encoder mean、β-VAE、TD3、latent Euclidean reward、fitted diagonal Gaussian prior、半 prior／半 future goal 與 goal relabeling。
- 正文的自訂座標 encoder 已清楚標示，沒有當成實際訓練好的 VAE。

### Skew-Fit
- 正式來源：https://proceedings.mlr.press/v119/pong20a.html
- 本機 sources/papers/math-imitation-skew-fit-pong20a-text.json，SHA256 3bec7263bc2a7a18ee74e82e733c03c6d4f733a9ee2a5b3a5c4b2c831e48a377。
- 完整讀 PDF 第 2–4 頁，含 MI 分解、負次方權重、SIR 與 Algorithm 1。
- 本文寫明各狀態皆已出現及 q 等於 replay 真實頻率，精確均勻化算例的前提完整；實際方法的密度估計／重抽／重訓生成模型流程吻合。

## 圖像核對
- covariate-shift-and-recovery.png，SHA256 000c84937b409c9cc68fa195ba08f34a33999a8e50346af2a7f6cd466ce0c2aa：左圖三種代價及 horizon；右圖動作後風造成的狀態索引 4、9，恢復軌跡與數值相符。
- learning-distributions.png，SHA256 6dbf66217524a163d797fcf88f14f6b6807eba6d1fcffce6e90eeb308aa3529e：左右為不同訓練與更新次數，三條資料分布虛線和保存 checkpoints 一致。
- image-goals-and-skewed-replay.png，SHA256 23f7249404e72e8372c697749fdc94859868ecfddd6da43b739f9009fec872f0：三個像素點的 (x,y) 與右側 0／−.5／−1 權重分布一致。
- 523：BC 的示範分布與偏離路線例；1190：GAN／IRL 專家與生成資料交替示意。
- 1385：Demo 1 of 20、手扶機器人與右側目標；1405：autonomous execution、q(u_t|x_t)。
- 1443：RelEnt IRL、20% overall；1458：our method、68% overall。
- 1500：上方列 RIG／Skew-Fit，圖下方本身是 RIG 的 train VAE／self-generated goals／user-specified goal 流程。正文圖說準確。

## 本輪修訂與實際執行證據
初稿的 run-and-extend 叫讀者直接改主程式資料，主程式內固定答案檢查會擋住新設定。作者已改成：
- MaxEnt 獨立 counts→解析權重片段，直接重算機率與梯度。
- Skew-Fit 獨立 counts／alpha 片段，直接重算每筆權重、區域總質量與分布。
- 風的練習沿保存逐步紀錄驗算；兩個可改參數練習直接指向新片段。
- 超過 720px 的表格收至 700px，保留 table-scroll。
以上最終三節及表寬清單已實讀。

實讀 sources/notes/author-math-imitation-learning-render-check.json 全 57 行，
SHA256 049526f64369723c7ba43464f41ae009ffd3f97baf8d67d66e5616a772232361。
該固定最終版本有 400 個 KaTeX 公式、74 個引用、4 個 Python snippets 通過；每段程式與 stdout 已逐段核對。
作者回報原驗證 process 5397b2330fdc40b7abecd7ace4ebe96b，exit 0，cursor 738，輸出讀完。
