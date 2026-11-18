# HW9 解釋模型：資料／數值 scoped peer

日期：2026-11-10  
覆核者：learning_methods  
結果：PASS，指定範圍沒有待修項目。

## 實際閱讀範圍

- experiments/explainable_ai_workshop.py：568行全文，SHA70fd9523d2a10b308c1c51b408870f2d3d31d4c6e953d7aeda4799d8951812bf。
- experiments/output/explainable-ai-workshop/checks.json：SHAe2fb81f680a73d7ef565b1e0adec0690d3cbc2821dca172db18363598cb1d3cc。實讀 attribution_arithmetic、lime_arithmetic、pca_arithmetic 全部群組；cnn的目標、第一圖完整logits/probabilities、SG、IG、filter與LIME；bert的十句alignment、statistics、mixed-script counterexample、attention摘要、PCA的tokens/sequence IDs/答案位置/形狀/各層保留變異。大型逐元素距離矩陣與全部PCA座標由root的全文數值覆核涵蓋。
- experiments/explainable_ai_ig_refinement.py：79行全文，SHAa9b4e0821640db97825dc409ed1a83a71007e5c578ca19439ae6ecc84cbb786e。
- experiments/output/explainable-ai-workshop/ig-refinement.json：59行全文，SHA2447b0e2f123a8db3fcdb83e1f0879f6466b09d5fd8480255bc88a76aa091bc6。
- 原始Notebook sources/code/ml2021-hw09.ipynb 的cells22、28、35、58、60、62，讀取原碼核對LIME／SG／IG與字詞選取條件。
- 正式稿 content/lessons/explainable-ai-workshop.json，SHA8ea7ca4a2d9722da45dd6495da83b16f2c6c6097b9a65a08590c6c0117afc5c9。讀12節：lime-segment-ids、lime-target-and-colors、saliency-choose-a-scalar、smoothgrad-noise-is-a-standard-deviation、smoothgrad-absolute-order、hooks-and-input-ascent、integrated-gradients-missing-distance、ig-numerical-integration、pca-from-768-to-two、answer-colors-use-offsets、apple-means-a-character、word-index-and-character-index；12題及解析全部核對。
- 本次依root指定聚焦6組高風險機制；使用獨立JavaScript重算可手算量，沒有重新執行CNN/BERT或訓練。原幀及實驗圖視覺由作者和root另存。

## 六組核對

### 1. LIME 的區塊與目標

原cell22回傳raw logits、原呼叫使用預設top_labels。新實驗以明確softmax probability與labels=(target,),top_labels=None建立類別5的解釋。0.1.1.37的mask欄位索引與segments標號必須一致；兩區標號1/2時，全關遮罩留下第二區，0/1時全關為零。np.unique重排使每區有且只有一個連續欄位。

四開關樣本的目標0.2+0.6z0−0.1z1依序為0.7/0.8/0.1/0.2，無正則的線性擬合回到intercept.2與係數.6/−.1；獨立重算吻合。實際CNN所選8係數加intercept得到local prediction .21025713387613684，原模型probability .5990592241、擾動訓練R² .2595520986，正文已保留這三個讀圖條件。

### 2. logit／probability／CE 梯度

在x=(.5,.25)，logits=(.75,.25)，p0=.6224593312018546。獨立以softmax導數計算：

- logit梯度(2,−1)。
- probability梯度(.7050111366047835,−.940014848806378)。
- CE梯度(−1.132622006394436,1.5101626751925816)。
- 兩筆相同樣本的mean CE，每筆梯度各減半。

與作者輸出最大差1.11e−16。input_gradient使用clone與autograd.grad(score.sum(),x)，所選scalar定義清楚；常數圖正規化改回零矩陣，避免除以零。

### 3. SmoothGrad 的標準差與平均順序

原cell28先算sigma=.4/range，再把sigma²傳進normal_的std參數；range1/.5/.2分別得到.16/.64/4。新的fraction×range定義給.4/.2/.08。原文和程式已把這兩套設定分列。實際圖以15%值域產生約.1458823532的std，與輸入範圍吻合（原張量先以float32相減）。

原課程平均交叉熵梯度的絕對值；新helper可切換logit signed mean或mean absolute gradients。(+1,−1)的mean abs=1，abs mean=0，程式兩種都保存，目標變更在正文明寫。

### 4. IG 的距離因子、完整性與加密

原cell35取黑圖到輸入的左端點平均梯度，少了(x−baseline)因子。仿射例子正確IG為(4,12)，改baseline=(1,1)為(2,9)；二次例子為(6,16)。三個可積分例都獨立核對。

新helper採m+1端點梯形加權，先保留有號全維度attribution，再檢查其和。IG增量程序固定epoch208、同一圖、target5、黑圖、eval與float32前向，使用float64積分累加。513點網格依步長抽出128/256/512子網格，端點權重及除m均正確。

分數差−2.6075429916381836−(−3.3647468090057373)=.7572038173675537。16/32/64/128/256/512的絕對殘差依序1.453527689、1.374983549、.3320217133、.0733591370、.0764746925、.0328868652。獨立由各attribution_sum重算一致。正文保留128→256的非單調變化及float32/64計算條件。

### 5. Hook 與圖片最佳化的狀態

filter_activation_and_ascent從detach().clone()原圖另建leaf x，optimizer只收x；模型參數requires_grad=False，model保持eval。hook輸出參與x的計算圖，通道平均目標取負梯度讓Adam執行ascent；每步以no_grad投影[0,1]，finally移除hook。回傳的原始activation在首次forward後clone，後續captured更新不覆寫它。

輸出驗證原輸入最大差0、剩餘hook0、模型parameter gradients0。cnn[6]是Conv輸出、在BN/ReLU前，初值−1.572984457合理；最終3.357366800與正文相符。每個history記錄該次更新前目標，final另做更新後forward，計數一致。

### 6. BERT 的字元／token與PCA

十句保留原字串，包括來源「發振」；原word index、char_to_token與offset重疊逐句交叉核成同一個「蘋」token。13×10×768選取維度和原作業一致。混合句「今天 bought 蘋果」的字元10對到token6，bought拆成bo/##ugh/##t；word index10則越界，反例成立。

問答輸入29tokens，第一個「貓」的文章字元[11,12)對到token21，第二個在23。seq==1與半開區間重疊條件排除問題及特殊token；12層加embedding共有13組(1,29,768)。

六點PCA的保留比例272/274=.9927007299270073，最後兩點原距離2、投影距離0。各層前兩軸保留26.662158%、27.045751%、32.413186%，共用投影33.551469%，與正文四捨五入相符。逐層各自fit與concat後共用fit的程式分明；層間二維軌跡使用同一basis。組內不重複句對C(5,2)=10，跨組25；cosine與L2的方向、範數定義及題解均正確。

## 證據

獨立數值：.qa/learning-methods-independent-hw9-20261110.json。讀取過程的截斷顯示已從原儲存輸出分段補讀，未將其當成全文顯示。沒有修改作者程式或講義；此紀錄可併入既有production的peer_reviews。
