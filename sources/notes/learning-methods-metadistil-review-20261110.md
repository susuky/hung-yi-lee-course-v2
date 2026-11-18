# MetaDistil 原始流程覆核（2026-11-10）

覆核者：learning_methods。此檔保存原始來源與梯度推導；完整講義覆核已另存 `.qa/learning-methods-meta-applications-review-20261110.json`。

## 已讀來源

- Zhou、Xu、McAuley，〈BERT Learns to Teach: Knowledge Distillation with Meta Learning〉，ACL 2022：https://aclanthology.org/2022.acl-long.485.pdf
- 已讀 Figure 1、§3.1–§3.2、Algorithm 1、§4.1 的 NLP loss 設定、§5.2 的 temperature 段、附錄 A.1 的 CV loss 與資料切分。
- 原 PDF 暫存：`.qa/learning-methods-metadistil-original.pdf`，SHA-256 `cf3919fffa971d3734cffad08b6e6298de134bf5966fca87eaae16d89bd218ee`。
- Figure 1 與 Algorithm 1 已由 PDF 第 2、5 頁渲染圖逐項核對：`.qa/learning-methods-metadistil-p2.jpg`、`.qa/learning-methods-metadistil-p5.jpg`。

## 原流程

同一輪先複製學生，讓副本在訓練批次試學。副本在 quiz set 的任務損失經過這次試學反向傳回教師；更新教師後，丟棄副本，用新教師與原訓練批次更新原學生。Quiz set 固定從原訓練資料保留，validation 留給模型選擇。CV 附錄採 training／quiz 9:1。

蒸餾目標可依任務選擇：§4.1 的 BERT 設定寫 logit MSE，附錄 A.1 的影像設定用 KL。§3.1.1 的 hidden-state MSE 用詞與 §4.1 不同，講義採各實驗設定的具體敘述。溫度 KL 可作教學算例。

## 獨立梯度推導

令學生參數為 θ、教師參數為 φ，這一輪的原學生 θ 固定。試學一步：
θ′(φ) = θ − η ∇θ L_train(θ,φ)。

令 J = ∂(∇θ L_train)/∂φ，形狀為 dim(θ) × dim(φ)。教師外層梯度為：
∇φ L_quiz(θ′(φ)) = −η Jᵀ ∇θ′ L_quiz。

計算須保留學生更新對教師的依賴。將 θ′ detach 會使這條教師梯度消失。MAML 對共用初始化微分時有 identity 項，這裡是學生／教師兩組參數的混合偏導。

可手算的純 MSE 例子：學生輸出 s=0、教師輸出 t=1，訓練損失 ½(s−t)²，quiz 目標 y=2，η=½、教師步長 β=1。試學得 s′=½，quiz 對教師梯度為 η(s′−y)=−¾；教師更新成 7/4，再以原學生更新得 7/8。若接著更新副本，會得到 9/8，已是另一條訓練路徑。

## 與 compression 的銜接

一般 KD 的學生更新固定教師；本講義 compression 的 T² KL 公式就是這個設定。MetaDistil 的試學步驟保留教師依賴，讓 quiz 梯度更新教師；接著的正式學生更新再使用已更新教師。兩篇可共用溫度符號 T、分清教師參數 φ，並各自明訂混合 loss 的係數約定。

## 講義覆核完成

已讀 `.qa/meta-learning-applications-draft.json` 的 9 節、8 題，另讀課程 PDF 32 頁並逐張檢視 14 張採用原幀。教師梯度、pilot 順序、一維回歸、DG pseudo-target 與新舊任務目標通過；TOPv2 的 exact match 指標與四組增益對照第一手論文通過。作者已接受 SPIS minimum coverage、½ loss 欄名、Reptile 更新說明與 learned_teacher 結果欄位四項精確化。

獨立以二維學生、三維教師檢查混合 Jacobian 的轉置方向，解析梯度與中央有限差分最大差 9.57×10⁻¹²；輸入及數值保存在完整覆核 JSON。
