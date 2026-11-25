# 講義更新紀錄：2026-11-23 以前

[回到閱讀入口](../README.md)

## 2026-11-23 新完成與補充

### Structured Learning：把整個答案一起評分

[結構化學習入門](../index.html#/lesson/structured-learning-introduction-fall-2015)、[結構化線性模型](../index.html#/lesson/structured-linear-model-fall-2015) 與 [Structured SVM](../index.html#/lesson/structured-support-vector-machine-fall-2015) 共 **258 段正文、150 處圖解、120 題選擇題與 36 題完整計算**。122 頁原稿、47 份講者備註、136 段原片章節，加上兩堂 DSP 補充的 40 段講解，都有逐段對照。五支完整影片合計 425 分 17.228 秒，和原稿、引用論文一併收進離線包。

從方框、摘要與排序開始，接到 HMM、Viterbi、forward–backward、感知機、loss-augmented inference、切平面、CRF，以及神經網路與 Structured SVM 的接法。48 組算例列齊分數、所有候選、梯度、限制式與中間值；八個序列模型在原始、預設和自訂設定下都有完整更新、驗證選模與逐句結果。

四本已執行 Notebook 保存 190 個程式儲存格與 96 張輸出圖。主站與離線版全部題解已逐項操作，手機可閱讀寬表、放大原圖、回到相關段落；LeCun 的四段能量曲面動畫和 SPN 原文圖解也可直接閱讀。課中提及的 HW2 完整原題與實作另附在同一份下載中。

[下載 Structured Learning 完整講義與實作](../assets/labs/structured_fall_2015/structured-fall-2015-full-lab.zip)


### 訓練技巧：把 activation、步長與過擬合放回完整計算

[ReLU、Maxout 與交叉熵](../index.html#/lesson/relu-maxout-and-cross-entropy-fall-2015)、[AdaGrad 與動量](../index.html#/lesson/adagrad-and-momentum-fall-2015)、[正則化與 Dropout](../index.html#/lesson/regularization-and-dropout-fall-2015) 共 **195 段正文、117 張圖、120 題選擇題與 36 題完整計算**。83 頁原課與 149 分 0.544 秒原片逐段接到正文；原典中的圖、表、推導與動畫另有可直接閱讀的本地版本。

同一組參數可一路追到前傳、每個梯度及更新；Dropout 列出完整遮罩枚舉，AdaGrad 保留各座標的歷史平方和。十二個 MNIST 模型保存全部 22,680 次原始訓練更新與 validation 選模。四本已執行 Notebook 各附預設與自訂實跑，合計 92 張輸出圖；手機上的原文神經元動畫與 Softmax 滑桿也能操作。

[下載訓練技巧完整講義與實作](../assets/labs/dnn_tips_fall_2015/dnn-tips-fall-2015-full-lab.zip)

### RNN：沿著每個時間點，追清楚記憶與梯度

[有記憶的神經網路](../index.html#/lesson/recurrent-neural-networks-memory-fall-2015) 與 [訓練 RNN](../index.html#/lesson/training-recurrent-neural-networks-fall-2015) 共 **199 段正文、111 張圖、80 題選擇題與 24 題完整計算**。71 頁原稿、36 份講者備註與兩堂完整原片接到逐段索引，包含雙向與多層 RNN、encoder–decoder、beam search、CTC，以及 LSTM、GRU、SCRN、IRNN 的完整前傳與反傳。

48 組算例列齊中間狀態、共享參數梯度和 optimizer 更新；十二個記憶／加法模型保存全部 14,400 次原始更新、驗證選模、較長序列與干擾結果。四本已執行 Notebook 含預設與自訂設定，共 126 張輸出圖。主站與離線版可直接作答、回看相關段落、放大原圖與用鍵盤閱讀寬表。

[下載 RNN 完整講義與實作](../assets/labs/rnn_fall_2015/rnn-fall-2015-full-lab.zip)



### Basic DNN：從四個 XOR 點，走到六個完整訓練模型

[神經網路怎麼表示答案](../index.html#/lesson/neural-network-basic-ideas-fall-2015) 與 [梯度下降與完整訓練](../index.html#/lesson/gradient-descent-and-training-fall-2015) 共 **184 段講解、144 張圖、80 題選擇題與 24 題完整計算**。75 頁原課、34 份講者備註與 140 分 34.432 秒錄影逐段接回正文；LeCun 與 Bengio 兩場完整補充演講的 97 頁資料、現場問答及聲學特徵原文也收進講義。

28 組數學算例把輸入、中間值、導數與每一步更新列出來。六個 MNIST 模型保留全部 16,000 次更新、參數、validation 選模與完整預測，能比較初值、batch 與學習率如何改變同一個網路。

四本已執行 Notebook 分成數學與訓練兩類，各附預設與自訂設定，共 64 張輸出圖；可直接改參數後從頭重跑。網站與離線版的手機、桌面、全部選項解析、左右捲動表格、原圖放大及鍵盤操作都已通過閱讀檢查。離線包保存三支完整原片、原稿、引用來源與全部實驗結果。

[下載 Basic DNN 完整講義與實作](../assets/labs/dnn_basic_fall_2015/dnn-basic-fall-2015-full-lab.zip)


### 2015 秋 HW3：把逐幀分數接成整句音素

[HW3 完整講義](../index.html#/lesson/mlds2015-fall-hw3-structured-acoustic-model) 用 **64 段講解、41 張圖、40 題選擇題與 12 題完整計算**，從 HMM 的開始、轉移與輸出分數，一路走到 Viterbi、Structured SVM、CRF、forward–backward 與 edit distance。42 頁原題與原動畫逐頁對回正文，48→39 音素及字元映射也列出實際使用方式。

24 組算例保存全部輸入與中間值。七組模型包含 HMM、三組各有 480 條限制的 Structured SVM，以及三組 CRF 的完整 600 次更新、63 個 checkpoint 和逐句預測；可以直接追出整條路徑的分數、梯度與最後提交內容。

兩份預設／自訂 Notebook 已在獨立資料夾完整執行，附 40 張輸出圖與完整數表。離線包另外收進官方競賽四頁、歷史 SVM-python 手冊、SVMstruct MATLAB 作者說明、Viterbi 與 Levenshtein 原文等九頁參考，104 個公式、程式範例、圖片和兩段動畫均可直接閱讀。網站與離線版的手機、桌面、全部題解和圖片放大均已操作。

[下載 HW3 完整講義與實作](../assets/labs/mlds2015_fall_hw3/mlds2015-fall-hw3-full-lab.zip)

### 2015 秋 HW2：自己寫 RNN，從 posteriorgram 到音素序列

[HW2 完整講義](../index.html#/lesson/mlds2015-fall-hw2-rnn-speech) 用 **65 段講解、29 張圖、40 題選擇題與 12 題完整計算**，從原始列與 48 音素 map 開始，接到逐時刻前傳、完整／截斷 BPTT、padding、雙向 RNN、RMSProp、平滑與最後提交。原題四頁、原規則、9 頁 TA 投影片與完整 14 分 4.16 秒錄影都有對照入口。

24 組算例保留全部輸入、中間值與梯度。逐 frame 模型、完整 RNN 和截斷 RNN 的六組訓練保存全部 2,880 次更新、366 個 checkpoint 與逐句預測；同一句在一般、加長和加雜訊資料中的結果並排呈現，可以追到錯誤音素是在哪個 frame 出現的。

兩本預設／自訂 Notebook 可改資料、hidden 大小與 activation，並各自在獨立資料夾從頭執行。全部數表與 48 張輸出圖已讀回；網站和離線版的手機、桌面、公式、完整題解與圖片放大均已操作。

[下載 HW2 完整講義與實作](../assets/labs/mlds2015_fall_hw2/hw2-fall-2015-full-lab.zip)

### 反向傳播：一個權重怎麼牽動整張網路的誤差？

[2015 秋反向傳播完整講義](../index.html#/lesson/backpropagation-fall-2015) 用 **46 段講解、59 處圖解、40 題選擇題與 12 題完整計算**，把單一路徑、分岔加總、輸出梯度、隱藏層回傳、bias 與整批平均接成一次完整更新。19 頁原稿、兩份講者備註與 30 分 42.56 秒原片都有對照，38 張關鍵幀保留老師逐步畫出的連線與符號。

原課使用未平方的 L2 距離；講義並排算出 L2、平方誤差與半平方誤差的所有梯度。預設 17 參數與自訂 23 參數網路保存每次前傳、全部支路、參數梯度及 300 次訓練更新。兩本 Notebook 可改輸入、層數與學習率，已在獨立資料夾從頭執行，附 20 張輸出圖和完整數表。

手機與桌面的網站、離線講義均已操作：公式、左右捲動表格、正誤詳解、原尺寸圖片、頁碼和影片秒數入口都可直接使用。

[下載反向傳播完整講義與實作](../assets/labs/backprop_fall_2015/backprop-fall-2015-full-lab.zip)

---

## 2026-11-22 新完成與補充

### Caffe：把網路接好，再讓參數真的更新

[資料、共享參數與多個 loss](../index.html#/lesson/caffe-graphs-and-shared-losses-2015)、[Solver、微調與部署](../index.html#/lesson/caffe-training-and-deployment-2015) 共 **134段講解、79張圖、80題選擇題與24題完整計算**。41頁原稿逐頁接回正文，從 Blob 的 data／diff，一路算到卷積、BatchNorm、共享梯度、六種 Solver 與預訓練模型。

40組算例保留全部輸入、中間值與梯度。原版 LeNet、小版網路及三種平移奇偶模型共保存12,500次更新；可以對照只訓練分類頭、整網微調與從頭訓練的每次參數變化。四本預設／改參數 Notebook 都已完整執行，附86張輸出圖及完整數表。

當年版本的 Caffe、原始教材、論文與模型結果一併放入離線包；手機與桌面的公式、答題詳解、頁碼回鏈和圖片放大均已操作。

[下載Caffe完整離線講義與實作](../assets/labs/caffe_fall_2015/caffe-fall-2015-full-lab.zip)

### 2015秋 HW1：自己寫 DNN，從 frame 到 predict.csv

[HW1 完整講義](../index.html#/lesson/mlds2015-fall-hw1-dnn-acoustic-model) 共 **62節、68張圖、40題選擇題與12題完整計算**。從聲音的 window／shift、ARK與LAB依ID對齊開始，接到每層前傳、反傳、momentum、dropout、validation選模與最後四列提交檔。71頁原題都有對照入口，48→39與1943-state的完整映射也能直接查閱。

20組算例保留中間值；預設27參數網路與自訂38參數網路分別保存160與96次更新。兩份Notebook均在獨立資料夾完整執行，附32張輸出圖及全部數表。手機與桌面的公式、詳解、圖片放大和答題解析均已操作。

[下載HW1完整離線講義與實作](../assets/labs/mlds2015_fall_hw1/mlds2015-fall-hw1-full-lab.zip)

### 2015秋入門：從一個小網路，接到整個學習流程

[課程導讀與作業地圖](../index.html#/lesson/mlds2015-fall-course-guide)、[深度學習與結構化學習導論](../index.html#/lesson/ml-deep-structured-introduction-fall-2015) 共 **127節、52題選擇題、15題完整計算與87張圖**。先用九個參數算完一個小網路，再追輸入編碼、語音特徵、深度與寬度、parity和結構化輸出；每個例子都能沿著輸入、隱藏層與答案逐格看下去。

75頁原講義、23份投影片備註與61分39.84秒原片接到正文；49張關鍵幀和47段連續時間索引保留老師的圖解與口頭轉折。24組固定算例附中間值，12個保存模型與8個Notebook新模型保留31,840次更新、選模與預測結果，方便對照資料量、網路結構和實際學到的邊界。

四本預設／改參數Notebook均在獨立資料夾從頭執行，附52張輸出圖與648份CSV。原書的互動曲線、公式展開、影片時間入口、答題解析與圖片放大都能在離線包使用。

[下載2015秋入門完整講義與實驗](../assets/labs/mlintro_fall_2015/mlintro-fall-2015-full-lab.zip)

### Attention：每次產生答案，都重新決定要讀哪裡

[翻譯、語音與影像](../index.html#/lesson/attention-sequence-vision-fall-2015)、[閱讀問答與多跳記憶](../index.html#/lesson/attention-reading-memory-fall-2015)、[空間轉換與外部記憶](../index.html#/lesson/attention-spatial-external-memory-fall-2015) 共 **298節、120題選擇題、36題完整計算與174張圖**。從來源位置的分數、softmax權重與context開始，走到影像區域、問題導向閱讀、STN座標取樣、NTM讀寫及可微分Stack。

67分59秒原片、33頁PDF、34頁PPTX與25份備註逐段對應；71張選定原片畫面、兩支課堂示範及13份原典的159頁讀回紀錄，接到正文與頁碼、時間索引。48組算例和七個實訓模型保留前傳、梯度、10,500次更新及選模結果，失敗樣本也附上對應狀態。

八本預設／改參數Notebook保存完整表格與74張新增數值圖，四本預設版本另在獨立資料夾從頭執行。網站與離線版的桌面、320px手機、全部答題解析、圖片放大與原片時間入口均已操作。

[下載Attention完整講義與實驗](../assets/labs/attention_fall_2015/attention-fall-2015-full-lab.zip)

### Deep RL：從一張轉移圖，走到學會選動作

[Markov process、MDP與DQN](../index.html#/lesson/deep-reinforcement-learning-foundations-2015)、[Double、Dueling、DDPG與探索](../index.html#/lesson/deep-reinforcement-learning-research-2015) 共 **181節、80題選擇題、20題完整計算與86張圖**。先把每條轉移、reward和Bellman更新算清楚，再追DQN的replay與target、連續動作的actor／critic，以及蒸餾、多agent互動和empowerment。

30頁原稿、31頁PPTX、五份備註及四支原課示範逐一接回講義。25組固定算例、15個實訓模型保存102,000個環境步與101,241次參數更新；原版GridWorld可直接離線操作，課堂上的控制與遊戲影片也附連續畫面和時間入口。

六本預設／改參數Notebook已在獨立資料夾完整執行，保存模型、逐步表格與全部輸出圖一併讀回。網站及離線版的手機、桌面、答題解析、公式和示範播放均已操作。

[下載Deep RL完整講義與實驗](../assets/labs/deeprl_fall_2015/deeprl-fall-2015-full-lab.zip)

### 2015春三份作業：從聲音逐幀分類，到整句推論與補字

[HW1 聲學分類與反向傳播](../index.html#/lesson/mlds2015-spring-hw1-acoustic-model)、[HW2 結構化聲學模型](../index.html#/lesson/mlds2015-spring-hw2-structured-acoustic-model)、[HW3 語言模型與句子補字](../index.html#/lesson/mlds2015-spring-hw3-language-model) 共 **133節、80題選擇題、20題完整計算與31張圖**。從特徵檔與標籤對齊開始，接到每個參數如何更新、Viterbi如何選整條路徑，以及五個候選字如何得到分數。

17組固定算例保留全部輸入與中間值；聲學模型附實際訓練，語言模型用原公開522篇文本與1,040道補字題，保存完整兩輪訓練、選模結果和逐詞分數。原課規則、公告、當年程式介面與論文各有來源卡，日期與版本直接對回原件。

六本預設／改參數Notebook共184格、92個程式格、312個輸出、382份CSV與54張圖，已在獨立資料夾從頭執行。網站與離線版的手機、桌面閱讀、全部答題解析、圖片放大及來源入口均已操作；離線包包含原始資料、保存模型與完整實驗結果。

[下載2015春三份作業講義與實驗](../assets/labs/mlds2015_spring_homework/mlds2015-spring-homework-full-lab.zip)

### 2015春入門：從一個函數，到整個模型怎麼學

[課程與作業怎麼接起來](../index.html#/lesson/mlds-spring-2015-course-guide)、[機器學習在學什麼？](../index.html#/lesson/what-is-machine-learning-spring-2015) 共 **151節、80題選擇題、27題完整計算與86張圖**。70頁原稿、22份講者備註與19張來源卡，逐頁對回正文；原構造動畫可由圖說直接開到相應秒數。

32組算例從最小平方、XOR與完整反傳，一路算到PCA、K-means、autoencoder、回饋、序列、影像分割、階層分類與框重疊。另用15個實際訓練模型比較深度、參數量與資料量，保留初始化、每次更新、validation選模與逐層梯度。原稿與本篇新增算例均標明來源。

四份預設／改參數Notebook共200格、100個程式格、4,592個輸出與72張圖，已在獨立資料夾完整執行。網站與離線版均已檢查手機、桌面、公式、全部答題解析、圖片鍵盤操作及三支原動畫播放。

[下載2015春入門講義與完整實驗](../assets/labs/mlintro_spring_2015/mlintro-spring-2015-full-lab.zip)

### Markov Logic：把規則、機率、取樣與學習接起來

[從邏輯規則到世界機率](../index.html#/lesson/markov-logic-foundations-spring-2015)、[Gibbs、MC-SAT與權重學習](../index.html#/lesson/markov-logic-inference-learning-spring-2015)、[結構搜尋、遷移與共指](../index.html#/lesson/markov-logic-discovery-transfer-spring-2015) 共 **218節、112題選擇題、32題完整計算與116張圖**。148分26秒原課、77頁原稿與35份備註逐段接回講義；71張原課關鍵幀、18張原稿或研究圖與27張計算圖穿插在推導旁。

從Anna和Bob的8個條件世界與32個完整世界開始，逐步算MC-SAT的保留機率、完整轉移矩陣、四類學習目標與隱變數期望差，再走到BUSL、50種關係分群、KL分解、predicate映射、52種共指分群與80步更新。20張來源卡保留原典與閱讀範圍，77頁索引可直接回到相應講解。

24組算例附完整輸入、逐步結果及CSV。三個主題各有預設與改參數Notebook，共108個程式格、576個輸出和54張圖，已在獨立資料夾從頭執行並逐項核讀。網站與離線版的320px手機、1280px桌面、答題解析、圖片放大與影片時間入口都已操作。

[下載Markov Logic完整講義與實驗](../assets/labs/mln_spring_2015/mln-spring-2015-full-lab.zip)

### 圖模型與 Gibbs sampling：從一筆分數走到整張圖

[Factor Graph、MRF 與學習](../index.html#/lesson/graphical-model-factor-mrf-2015) 與 [Gibbs、退火及影像重建](../index.html#/lesson/gibbs-sampling-practice-2015) 共 **137節、80題選擇題、24題完整計算與79張圖**。完整68分22秒原片、47頁原稿、19份備註與13張來源卡逐一接回講義；四個像素的全部16個世界、局部條件機率、實際抽樣順序與權重更新都能逐項追讀。

實作包含40組固定算例、三種損失與平均感知機的完整訓練、十二條長鏈，以及24×24影像重建。兩本Notebook可修改權重、資料、學習率、抽樣與退火參數；118個程式格已在獨立資料夾完整重跑，所有表格與62張輸出圖已讀回。24題詳解的117張表共4,706格也已逐格核對。

手機320px與桌面1280px、網站與離線版都已操作；80題正誤解析、原尺寸圖片、原片跳轉與47頁對照入口可直接使用。

[下載圖模型與 Gibbs sampling 離線講義及實作](../assets/labs/mrf_gibbs_2015/mrf-gibbs-2015-full-lab.zip)

### 摘要怎麼選句：從 MMR 到隱藏分段

[摘要選句與隱藏分段](../index.html#/lesson/summarization-hidden-2015) 共 **86節、60題選擇題、16題逐步算例與59張圖**。完整49分44秒錄影、49頁原稿、30份講者備註與五份方法原典逐一對應；從重要性、重複內容與長度限制，走過背包DP、句對ILP、Structured SVM、段落邊界的交替訓練，再逐項計算ROUGE。

實作保存13組固定算例和十二篇文件的完整訓練。兩份Notebook可直接改MMR、段落位元、C、學習率與更新次數；正式離線包已重新執行42個程式格，全部表格、56份CSV與28張輸出圖完成核讀。桌面與320px手機、網站與離線版本，60題正誤答題、85條顯示公式、原尺寸圖片和原片跳轉均已操作。

[下載摘要離線講義與實作](../assets/labs/summarization_hidden_2015/summarization-hidden-2015-full-lab.zip)

### 隱藏類型怎麼學：從完整 QP 走到 CCCP

[Latent Structured SVM 與 CCCP](../index.html#/lesson/latent-structured-svm-cccp-2015) 共 **89節、60題選擇題、16題逐步算例與84張圖**。完整60分47秒錄影、46頁原稿與30份講者備註逐段對應；從補出正確框的類型，走到上界、凸QP、三輪更新與目標下降，再接隱藏CRF、動作辨識、Latent Perceptron及DC分解。

24組固定算例保存所有候選、限制、對偶解與中間值。四本預設／改參數Notebook已由正式離線包重新執行，64個程式格、34張輸出圖與全部表格完成核讀。網站與離線版的320px手機、桌面、全部答題、114條顯示公式、圖片放大與原片跳轉均已操作。

[下載CCCP離線講義與實作](../assets/labs/hidden_more_2015/hidden-more-2015-full-lab.zip)

### 框選位置與隱藏外觀：完整搜尋、共同訓練與19模型實訓

[Structured SVM：框選位置、QP與Cutting Plane](../index.html#/lesson/structured-svm-localization-2015) 和 [Latent Structured SVM：外觀與對齊](../index.html#/lesson/structured-svm-hidden-2015) 共 **175節、80題選擇題、24題逐步算例與126張圖**。完整54分16秒錄影、47頁原稿與19份講者備註逐一對應，從矩形框的分數一路接到零件樹、音素對齊、情感選句、語法樹、摘要、HMM與排名。

實作保存40組固定算例、19個影像模型，以及兩組各6個改參數模型。四本Notebook已由正式離線包重新執行，全部表格、CSV和78張輸出圖完成核讀；網站與離線版的桌面、320px手機、80題答題、原尺寸圖片與影片時間跳轉皆已操作。

[下載這組離線講義與實作](../assets/labs/structured_hidden_2015/structured-hidden-2015-full-lab.zip)

### 片段標記：先決定哪幾個字是一段，再替整段評分

[Segmental CRF：片段、動態規劃與訓練](../index.html#/lesson/segmental-crf-2015) 共 **67 節、48 題選擇題、14 題逐步算例與 51 張圖**。完整 49 分 49 秒錄影、29 頁原稿及 5 份講者備註已逐段對應，採用 33 張原課畫面；課堂口頭修正畫面數字的地方也在文內說明。

從人名切分一路算到 152 條候選、動態規劃、forward／backward、片段機率與梯度。實作再用同一批句子比較 CRF、感知機與 structured SVM，保留每輪判錯和實際非零更新的差別。預設與自訂 Notebook、完整表格、訓練軌跡及輸出圖已逐一核讀，網站與離線版的桌面、手機排版及全部答題均已操作。

[下載離線講義與實作](../assets/labs/sequence2-2015-full.zip)

### 結構化學習：先替整個答案打分，再更新模型

[計分、推論與訓練的三個問題](../index.html#/lesson/structured-learning-three-problems-2015) 和 [Structured Perceptron](../index.html#/lesson/structured-perceptron-2015) 共 **201 節、110 題選擇題、30 題逐步算例與 105 張圖**。完整 77 分 55 秒錄影、63 頁原稿及 19 份講者備註都已對應；原片從第 12 頁開始，前面的例子與後面的補充頁也依原稿寫進講義。

從翻譯、摘要、排序與影像標記開始，逐步算 joint feature、搜尋空間、AP、能量與機率，再走到感知機的更新、收斂證明、平均權重與不可分資料。Energy-Based Learning 的各種 loss、隱藏變數與對齊問題附原典圖、具體數字和中間步驟。兩本 Notebook 各附預設與自訂版本，四本已從正式離線包重跑；保存模型、表格與全部 42 張輸出圖一併核對。

[下載這組離線講義與實作](../assets/labs/structuredintro2015-full.zip)

### 序列標記：整句推論，以及三種訓練方式

[HMM、Viterbi 與 CRF](../index.html#/lesson/sequence-hmm-crf-2015) 和 [感知機、結構化 SVM 與搜尋](../index.html#/lesson/sequence-perceptron-svm-2015) 共 **154 節、80 題選擇題、24 題逐步算例與 143 張圖**。完整 150 分 35 秒錄影、108 頁原稿與 29 份講者備註均已讀完，文內採用 70 張原課畫面，另有逐頁索引可回到相應段落。

同一條序列一路算 HMM 路徑、Viterbi、forward／backward、CRF 梯度，再比較感知機和 structured hinge 的更新。候選路徑、loss-augmented inference、cutting plane、beam search 與搜尋中的學習都有完整例子。實作保存合成資料與真實詞性標記的 17 個主要模型，以及兩組各 9 個自訂模型；四本 Notebook 的 118 個程式格與 108 張輸出圖已在解壓後完整重跑。

[下載這組離線講義與實作](../assets/labs/sequence1_2015/sequence1-2015-full-lab.zip)

### 語音辨識：從逐幀分數走到整句，再換一個人說話

[HMM、DNN 與 CTC](../index.html#/lesson/speech-acoustic-ctc-2015) 和 [說話者調適、聲學特徵與聲音轉換](../index.html#/lesson/speech-adaptation-features-2015) 共 **132 節、80 題選擇題、24 題逐步算例與 108 張圖**。完整 96 分 27 秒錄影、68 頁原稿及 41 份講者備註逐段對應；原課引用的 17 篇原典也接到相應解釋。

前篇把所有 HMM 路徑、forward／backward、DNN 梯度、CTC 空白與重複字、soft alignment 和 prefix search 算到中間數字。後篇接著比較 KLD、輸入轉換與說話者向量，從波形一路做到頻譜、Mel、DCT、卷積，以及語音增強和聲音轉換；12 段原始聲音示範可在文內直接播放。

兩本 Notebook 各附預設與自訂版本，保存六個模型的資料、訓練步驟、驗證選模、逐句預測與圖表。四本都已從正式離線包完整重跑，120 個程式格與 124 張輸出圖通過核讀。網站與離線版的手機、桌面排版、全部答題、圖片放大、音檔與原片時間點已實際操作。

### 從視覺特徵走到 CNN 與影像分類架構

[色彩、SIFT 與 CNN](../index.html#/lesson/visual-features-cnn-2015) 和 [SPP、NIN、VGG、GoogLeNet 到影像應用](../index.html#/lesson/image-classification-architectures-2015) 共 **157 節、80 題選擇題、24 題完整算例與 81 張圖**。61 張原投影片逐張對到講義，原課引用的語音展示也保留完整錄影與四張關鍵畫面。

色彩直方圖會丟掉什麼、SIFT 的一個像素怎麼把票分出去、卷積與 pooling 怎麼反傳，都附具體輸入與中間量。後篇接著算 SPP 格線、Inception 縮減通道、偵測框的 IoU／AP，以及人臉對齊與特徵比較。原論文的實驗設定、版本變更與結果一併放在相應段落。

兩本 Notebook 與離線包附實際資料、訓練結果、逐步表格和圖。已從正式解壓包執行預設與自訂設定；網站與離線版完成手機、桌面、圖片放大、來源影片時間點及全部 80 題答題檢查。

### RBM、DBN 與 Autoencoder：分布、抽樣與預訓練

[RBM 從 64 個狀態到 CD／PCD](../index.html#/lesson/rbm-inference-learning-2015) 和 [DBM、DBN、Autoencoder 與預訓練](../index.html#/lesson/deep-belief-pretraining-2015) 共 **171 節、100 題選擇題、24 題完整算例與 100 張圖**。完整現存主片、66 頁原稿、39 份講者備註與五部指定補充影片都接回相應段落。

前篇把正規化、條件獨立、正負相、Gibbs、CD 與 PCD 算到具體數值。後篇接著走過 DBM 的 mean-field、DBN 下界、共享權重 AE 的兩條梯度，以及文件和影像檢索；原課學生追問與片尾逐層預訓練也保留完整上下文。

兩本 Notebook 附十三組精確算例、原始 MNIST 的兩個 RBM 與六個分類條件。離線包保留逐步抽樣、權重、選模與全部測試預測，已以保存結果及新設定各自重跑。網站與離線版通過手機、桌面、全部答題、圖片與原片跳轉檢查。

接續製作隱藏分段摘要與圖模型的完整講義。

---

## 2026-11-21 新完成與補充

### 十二篇講義與可重跑實作

本次新增的十二篇合計 **545 節、755 題、391 張圖**。作業篇把原始規則、模型怎麼接、實際輸出與評分放在一起；HTC 三篇把問題定義、資料、標籤、評分與專題提案接起來。

| 講義 | 段落／練習／圖 |
| :--- | :---: |
| [SeqGAN 與聊天機器人](../index.html#/lesson/seqgan-chatbot-2017) | 74／109／53 |
| [Capsule Network](../index.html#/lesson/capsule-2017) | 45／32／24 |
| [2017 問答模型](../index.html#/lesson/advancedtips-qa-2017) | 49／44／34 |
| [秋季 A2：影片描述](../index.html#/lesson/mlds2017-fall-a2-caption) | 49／93／36 |
| [秋季 A3：Pong 與 Breakout](../index.html#/lesson/mlds2017-fall-a3-game-playing) | 50／101／44 |
| [春季 HW2：影片描述](../index.html#/lesson/mlds2017-hw2-caption) | 49／81／33 |
| [春季 HW3：動漫人臉](../index.html#/lesson/mlds2017-hw3-anime) | 41／58／36 |
| [春季 HW4：聊天機器人](../index.html#/lesson/mlds2017-hw4-chatbot) | 57／60／39 |
| [HTC 專題導論與提案](../index.html#/lesson/mlds2017-htc-project) | 15／22／12 |
| [HTC 手部偵測](../index.html#/lesson/mlds2017-htc-hand) | 40／55／35 |
| [HTC 醫學影像分類](../index.html#/lesson/mlds2017-htc-medical) | 43／65／21 |
| [中文聽力問答與 DRCD](../index.html#/lesson/qa-competition-2018) | 33／35／24 |

春季影片描述使用原 2017 資料包的 50 支公開影片，附三組各 12 幀的連續圖；兩個模型、450 列輸出、兩套分數和 16 格 Notebook 都已重新執行。秋季遊戲作業保留原 test.py 的生命段邊界、兩種版本的評分門檻，以及實際訓練曲線。中文問答篇逐題拆開原片的五道例題，再用完整 DRCD 資料做答案位置、字元 F1、檢索與起訖點解碼。

這十二篇已完成來源與獨立內容審閱、實作核對，以及手機與桌面的閱讀、圖片、答題和下載檢查。各篇的來源、Notebook 與跟做包都能從文內開啟。

### Advanced Tips 的兩場完整錄影已補齊

[BatchNorm](../index.html#/lesson/batch-normalization-2017)、[SELU](../index.html#/lesson/selu-2017)、[超參數搜尋](../index.html#/lesson/hyperparameter-search-2017)、[Capsule](../index.html#/lesson/capsule-2017)、[Interesting Facts](../index.html#/lesson/interesting-facts-2017) 與 [問答模型](../index.html#/lesson/advancedtips-qa-2017) 合計 **301 節、345 題、195 張圖**。

兩場完整錄影與 83 頁原教材已核對。補入的口頭說明包含全域 batch 與每張 GPU 的 batch、超參數搜尋範圍、通用近似與知識蒸餾，以及 SELU 現場跑出的訓練／測試結果。原課最後交給學生自讀的問答章節，已依原教材與論文整理成獨立講義。

原課表的 A1／A2 截止日與專題三個學期末節點也已接回對應講義。接續製作 TensorFlow 入門、Word2vec 助教補充與秋季漫畫生成作業。

---

## 2026-11-20 新完成與補充

### 模仿學習三篇已串起來

從 [BC／DAgger／IRL](../index.html#lesson/mlds2017-imitation-bc-irl)，接到 [GAIL／Guided Cost Learning](../index.html#lesson/mlds2017-imitation-gail)，再到 [跨視角、一次示範與多技能](../index.html#lesson/mlds2017-imitation-transfer-skills)：合計126節、170題、110張圖。完整錄影、39頁官方教材與論文已核對；影片結束後的官方章節以投影片、原文與內嵌示範補齊。

共用 Notebook 含12格程式、9張實算圖；4,785個數值重算一致。GAIL另以獨立NumPy核對800次actor／4,000次判別器更新。三篇均通過320px、390px與1280px檢查，下載包、圖片放大與題目互動正常。

### 神經網路是在學規則，還是在死背？

[Interesting Facts 2017](../index.html#lesson/interesting-facts-2017) 已接入：48節、71題、25張圖。從分類錯誤率停住但梯度仍大的例子，走到隨機標籤、有限樣本插值、critical sample與知識蒸餾。原片14分30秒、45張候選幀、8頁官方教材和4篇完整論文已逐段對照。

跟做包含24組實際訓練與11張實算圖；三組teacher/student比較保留全部結果。125件檔案解壓後，Notebook15格程式完整執行，0錯誤；獨立核對86,256個預測、53,910個teacher logits及122,880個擾動座標。手機320px、390px與桌面1280px均完成閱讀及互動檢查。

### 2017 Improved GAN、超參數搜尋、音素辨識與模仿學習

新增四篇，共 **197 節、268 題、147 張圖**。長講保留逐步推導與原片中的例子，跟做包包含已執行 Notebook、資料、程式和實際結果。

| 講義 | 段落／練習／圖 |
| :--- | :---: |
| [GAN 怎麼改才有方向？](../index.html#/lesson/improved-gan-2017) | 72／100／54 |
| [Hyperparameter：下一次訓練，該把預算花在哪裡？](../index.html#/lesson/hyperparameter-search-2017) | 53／64／32 |
| [A1：從逐格音素到整句序列](../index.html#/lesson/mlds2017-fall-a1-phoneme) | 37／64／31 |
| [模仿學習（一）：BC、DAgger 與 IRL](../index.html#/lesson/mlds2017-imitation-bc-irl) | 35／40／30 |

Improved GAN 從原始目標走到 f-divergence、Wasserstein、gradient penalty，再比較配對與未配對影像轉換。超參數篇實際訓練48個候選網路，也保留 optimizer 搜尋時的六次發散。A1把128段真實TIMIT錄音分成不同講者的訓練、驗證與測試集，完成八組訓練和整句音素輸出；頁面可以直接聽到投影片檔名對應的聲音。模仿學習用可重跑的走廊實驗，把偏離路線、重新詢問專家與恢復動作接起來。

四篇完成作者與獨立審閱、跟做包重跑，以及320px、390px、1280px頁面檢查。練習解析、圖片放大、原圖大小、音訊與下載均已操作；所有圖和公式正常載入。模仿學習的GAIL與轉移學習篇、Advanced Tips其餘章節持續製作。

### 2017 GAN 基礎、強化學習、SELU 與第一份作業

新增五篇，共 **231 節、282 題、166 張圖**。GAN 保留完整長講的 AE／VAE、最佳判別器、JS、模式崩塌與條件生成；A3C／DDPG 從回報估計走到每一次更新；SELU 將51層網路的六組實驗和逐層訊號放在一起。

| 講義 | 段落／練習／圖 |
| :--- | :---: |
| [GAN 基礎完整長講](../index.html#/lesson/gan-foundations-2017) | 65／80／68 |
| [A3C：多個分身一起練習](../index.html#/lesson/mlds2017-a3c) | 39／45／22 |
| [Q-learning 到 DDPG](../index.html#/lesson/mlds2017-qlearning-ddpg) | 46／57／27 |
| [SELU 與深層訊號傳遞](../index.html#/lesson/selu-2017) | 51／64／34 |
| [A0 Fashion-MNIST 與作業流程](../index.html#/lesson/mlds2017-fall-a0-fashion) | 30／36／15 |

四份跟做包都包含已執行 Notebook、程式與結果。GAN 保留五次 MNIST 訓練，含四組失敗輸出；強化學習保存200,000步A3C、30,000步DDPG與評估軌跡；SELU保存六種初始化與輸入設定；A0完成線性模型、MLP、CNN的訓練、預測檔和混淆矩陣。

五篇完成來源與獨立審閱，以及1280px桌面、390px手機檢查。22條長公式已按步驟分行；全部圖片、第一題解析、原圖大小、原片時間點與下載均已操作。Advanced Tips 的完整原課列持續補完超參數搜尋及其他章節。

### BatchNorm：從整批資料的計算圖走到推論

[2017 Batch Normalization](../index.html#/lesson/batch-normalization-2017) 共 **48 節、60 題、38 張圖**。用三筆數字逐步算出均值、variance、gamma／beta 與跨樣本梯度，再比較 train／eval、running statistics、epsilon、負倍率與卷積的統計軸。原課 ImageNet 五條曲線附完整數字及訓練設定；六組 CPU 訓練保留所有結果。

配套有八組可執行實驗、18 格 Notebook 與 ZIP。來源與講義完成獨立複核，1,957 個數值重跑一致；三個跟做題可直接改函式參數。桌機與手機的公式、38 張圖、練習與下載已檢查。

### 2017 真人轉動漫與 GAN 評估

新增兩篇，共 **43 節、52 題、31 張圖**。

| 講義 | 段落／練習／圖 |
| :--- | :---: |
| [照片轉動漫：三階段訓練](../index.html#/lesson/anime-face-translation-2017) | 17／20／9 |
| [GAN 評估：likelihood、IS、missing mode](../index.html#/lesson/gan-evaluation-2017) | 26／32／22 |

從原作者程式拆解生成器、逆映射與屬性分類器的更新；用可執行實驗看見「笑臉學反」的原因，再逐步算出 Inception Score 的兩個熵、1% 混合分布、KDE 在高維的誤差，以及平移後的最近鄰。兩支原片與官方 PDF／PPTX／notes 全部讀完；24 張原片幀、1 張官方結果頁與 6 張實驗圖逐一對照。Notebook 已獨立重跑，桌機與手機的圖片、公式、練習與下載均通過。

### 2020 元學習作業與六種 GAN 補充

新增四篇，共 **132 節、170 題、95 張圖**。HW13 把 Omniglot 任務切分、五次 inner update、MAML 的外層梯度與正弦波回歸逐步跑完；GAN 三篇從 attention 的矩陣方向、BigGAN 的訓練設定，接到 SinGAN、SPADE、GANILLA 與 NICE-GAN 的實際更新順序。

| 講義 | 段落／練習／圖 |
| :--- | :---: |
| [HW13 元學習](../index.html#/lesson/ml2020-hw13-meta) | 41／58／36 |
| [SAGAN 與 BigGAN](../index.html#/lesson/gan-attention-scaling-ta-2020) | 28／34／15 |
| [SinGAN 與 GauGAN](../index.html#/lesson/gan-single-image-semantic-ta-2020) | 31／40／24 |
| [GANILLA 與 NICE-GAN](../index.html#/lesson/gan-illustration-reuse-ta-2020) | 32／38／20 |

四篇已完成來源對照、獨立實算審閱、桌機與手機操作。下載包含可執行 Notebook、程式與保存結果；手機公式已分行。

原始網站另補回 MLDS2015 春季、MLDS2017 秋季、DLHLP2018 秋季，以及 2017 年表格外的作業、助教教學與期末專題。新增 93 列來源項目，接回 33 支 YouTube 與 31 支舊版錄影，依原頁保留日期與教材關係。

### 2019 可解釋模型、研究方向與 GAN 複習

三篇新增 **143 節內容、141 題練習、152 張圖**，其中 **125 張為原片關鍵幀**。完整原片、投影片、講者備註與主要論文已逐項對照；三份 Notebook 從下載包解壓後重新執行，37 個程式格均完成，數值與保存結果一致。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [可解釋模型](../index.html#/lesson/explainable-ml-2019) | 局部與整體解釋、梯度、Integrated Gradients、反事實與模型檢查 | 57／53／57 |
| [機器學習的下一步](../index.html#/lesson/machine-learning-next-step-2019) | 未知輸入、信心、資料需求、領域適應、遺忘與元學習 | 35／40／37 |
| [GAN 複習](../index.html#/lesson/gan-quick-review-2019) | 兩網路更新、條件配對、文字、無配對語音與識別率 | 51／48／58 |

桌機與手機的全部圖片均已載入；長公式完成分行，練習解析、原圖放大、原片時間點與下載包已操作。另補入 2019 原課表的 GAN 複習與 Normalizing Flow，校正課表日期及投影片連結；Flow 章節補上正交矩陣保體積的推導與練習。

### 2019 對抗攻擊完整八段

[模型為什麼把貓看成鍵盤](../index.html#/lesson/adversarial-attack-2019) 已收錄完整八段原課：**61 節內容、64 題練習、52 張圖，其中 43 張為原片關鍵幀**。從目標函數、梯度與投影，走到黑箱轉移、實體眼鏡、語音與閱讀攻擊，以及防禦評測。

跟做包含實際訓練的 MLP／CNN、原始資料、攻擊前後圖片、七張結果圖與已執行的 Notebook。獨立審閱重新定義模型與攻擊，完成 229 項數值比對；桌機、手機版的圖片、公式、練習解析與原片連結已逐一操作。

### 元學習、領域適應與 HW12

五篇新增 **170 節內容、169 題練習、158 張圖**，其中 **129 張為原片關鍵幀**。原課、官方投影片、主要論文與實算已交叉審閱；桌面與手機的圖片、公式、練習解析、原圖放大及來源時間點均通過檢查。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [Meta Learning 上半堂](../index.html#/lesson/meta-learning-map-ta-2020) | Support/query、資料集、黑箱記憶、梯度與相似度三條路線 | 16／12／17 |
| [Meta Learning 下半堂](../index.html#/lesson/meta-learning-methods-ta-2020) | MAML 完整梯度、MAML++、iMAML、R2-D2、Meta-LSTM、LEO | 37／43／34 |
| [Domain Adaptation 前半堂](../index.html#/lesson/domain-adaptation-ta-2020) | MMD、CORAL、CMD、confusion、DANN、PixelDA、DSN | 37／36／40 |
| [Domain Adaptation 應用篇](../index.html#/lesson/domain-adaptation-applications-ta-2020) | UNIT、MUNIT、AdaptSegNet、CBST、SPGAN、ECN | 42／42／47 |
| [HW12 完整實作](../index.html#/lesson/ml2020-hw12-transfer) | 照片與塗鴉、Canny、兩階段更新、三組對照、特徵圖與 CSV | 38／36／20 |

元學習五組計算可從 support 一路算到 query；領域適應 Notebook 展開統計距離、梯度、偽標籤與記憶更新。HW12 實跑 source-only、混合兩域且 λ=0、完整 DANN 三組，使用相同資料與初始化。

### Transformer、異常偵測與終身學習

五篇新增 **189 個段落、164 題練習、199 張圖**，採用 **185 張原片關鍵幀**。原片、官方投影片與實作結果已交叉審閱；五篇都已實際操作桌機、390px 手機的練習、原圖放大和來源時間點。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [Transformer 主講](../index.html#/lesson/transformer-2019) | QKV 手算、encoder／decoder、位置與遮罩、逐步生成 | 47／36／47 |
| [Transformer 變體](../index.html#/lesson/transformer-variants-2020) | Sandwich、Universal、RSE、ALBERT、Reformer 與省資源算例 | 58／47／56 |
| [異常偵測助教補充](../index.html#/lesson/anomaly-detection-ta-2020) | PCA、GMM、Isolation Forest、四種 GAN 與 ROC／PR | 48／48／47 |
| [HW14 終身學習](../index.html#/lesson/ml2020-hw14-lifelong) | SVHN／MNIST／USPS、EWC、MAS、SCP 與連續訓練 | 16／15／12 |
| [終身學習助教補充](../index.html#/lesson/lifelong-learning-ta-2020) | 遺忘、評測、正則化、回放與模型擴張 | 20／18／37 |

跟做包包含已執行的 Notebook、數據與圖。Transformer 的有／無位置資訊實驗、變體的參數與注意力成本算例、異常分數的校準與測試，以及四種終身學習方法，都能接著改參數重跑。

### 2020 RNN、對抗樣本與 GAN 作業

三篇新增 **114 個段落、136 題練習、77 張圖**，採用 **44 張原片關鍵幀**。官方作業影片、投影片與原始 Notebook 已逐一對照，跟做包保存了實際執行的數據與圖片。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [HW4 RNN 文字分類](../index.html#/lesson/ml2020-hw4-rnn) | 詞向量、序列長度、雙向模型、BOW 與半監督學習 | 43／42／22 |
| [HW6 對抗樣本](../index.html#/lesson/ml2020-hw6-adversarial) | 梯度符號、擾動預算、PNG 重讀、轉移攻擊與評分版本 | 31／46／27 |
| [HW11 GAN](../index.html#/lesson/ml2020-hw11-gan) | 兩網路更新、WGAN、collapse、固定雜訊與報告重現 | 40／48／28 |

三篇已通過來源交叉審閱，以及 1280px 桌面、390px 手機閱讀與操作檢查；原圖、公式和練習解析均已實際開啟。

### RLHF、Agent survey 與線代學習順序

新增三篇，共 **127 個段落、112 題練習、72 張圖**，含 **52 張原片關鍵幀**。2024 生成式 AI 官方課表的 **43 支影片、22 列教材與作業入口已全部完成對應**。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [RLHF：第三段修練](../index.html#/lesson/llm-rlhf-2024) | 偏好排序、獎勵模型、策略更新、KL、DPO與AI回饋 | 44／44／44 |
| [Agent survey 全篇導讀](../index.html#/lesson/llm-agent-survey-2023) | 大腦、感知、行動、記憶、多代理社會與評測 | 63／48／12 |
| [2021 線代課程地圖](../index.html#/lesson/linear-algebra-course-guide-2021) | 課程符號、教材順序、35/35/30計分與六份作業 | 20／20／16 |

RLHF 的八個程式格已完整執行，下載包可獨立重跑排序、best-of-N、策略更新與獎勵投機；Agent survey 逐頁涵蓋86頁v3原論文、十二張原圖與所有正文主題。三篇來源交叉審閱及桌面、手機閱讀檢查均通過，圖片放大、時間點與三篇練習解析已實際操作。

### 2020 課程、PyTorch 與可解釋性實作

新增四篇，共 **165 個段落、152 題練習、191 張圖**，採用 **158 張原片關鍵幀**。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [2020 課程地圖](../index.html#/lesson/ml2020-course-guide) | 學習順序、十五份作業、課堂安排 | 32／24／37 |
| [2020 作業規則](../index.html#/lesson/ml2020-course-rules) | Python、Kaggle、GitHub、計分與重現 | 23／26／28 |
| [PyTorch 實作](../index.html#/lesson/pytorch-tutorial-2020) | tensor、autograd、資料、完整訓練、混合精度 | 50／42／45 |
| [可解釋性助教補充](../index.html#/lesson/explainable-ai-ta-2020) | 梯度歸因、BERT probing、attention、JEM | 60／60／81 |

PyTorch 與可解釋性各附可重跑的程式、Notebook 及下載包；已從解壓後的資料夾實際執行。四篇完成來源交叉審閱與桌面、390px 手機版驗收；可解釋性的長公式已分行，表格可用鍵盤操作。另補齊 2024 課程 FAQ 全部十四題，以及 2021 中英文課程投影片的講者備註。

### 2024 主講與 2021 課程指南

本批完成 **9 支來源影片、8 篇新講義**，共 **252 個段落、206 題練習、279 張圖**，其中 **266 張為原片關鍵幀**。2024 年的通用模型、提示設計、拆解與工具、預訓練、指令微調、Transformer、可解釋性已接成連續閱讀順序；2021 課程指南整合中英文兩堂介紹。

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [從專才到通才](../index.html#/lesson/genai-generalist-2024) | 任務介面、模型能力與課堂比較 | 22／16／24 |
| [提示設計](../index.html#/lesson/prompt-design-2024) | 提示、示例、推理與長上下文 | 26／24／30 |
| [拆解任務與使用工具](../index.html#/lesson/prompt-decomposition-tools-2024) | 分工、計算、程式執行與工具選擇 | 38／34／50 |
| [語言模型預訓練](../index.html#/lesson/llm-pretraining-2024) | 訓練資料、文字接龍、規模與評測 | 30／22／31 |
| [指令微調](../index.html#/lesson/llm-instruction-tuning-2024) | 人工示範、資料量、LIMA、Alpaca 與參數調整 | 37／32／37 |
| [Transformer 怎麼預測下一個 token](../index.html#/lesson/transformer-next-token-2024) | QKV、遮罩、位置、BPE 與 KV cache | 27／24／34 |
| [看懂語言模型在做什麼](../index.html#/lesson/llm-interpretability-2024) | Attention、probe、因果介入與信心校準 | 38／30／45 |
| [2021 中英文課程指南](../index.html#/lesson/ml2021-course-guide) | 十五份作業、課程安排、計分與繳交規則 | 34／24／28 |

五本新 Notebook 共 **76 個儲存格、38 個程式格**，已全部執行並保存輸出，0 個 error。八篇均已實際檢視桌面與 390px 手機版；檢查原圖放大、公式、來源連結及代表性練習操作。另補入 2024 多 Agent 教材的四種對話失敗情境，以及工具使用章節的官方補充投影片。

### 作業、ChatGPT 三部曲與跨年度補充

本輪完成 **13 支來源影片**：新增 6 篇、擴充 7 篇；採用 **295 張原片關鍵幀**。下表為各篇完整正文的規模，含擴充篇原有內容。

| 講義 | 內容 | 段落／練習／圖 | 本輪原片幀 |
| :--- | :--- | :---: | ---: |
| [HW5 英文翻譯 Part 2](../index.html#/lesson/machine-translation-workshop) | PAD mask、批次大小、attention與解碼 | 75／94／120 | 20 |
| [HW6 GAN 英文實作](../index.html#/lesson/gan-workshop) | 生成器／判別器更新次數、訓練與提交 | 49／42／80 | 35 |
| [HW12 強化學習英文實作](../index.html#/lesson/reinforcement-learning-workshop) | episode、return、正規化與梯度實算 | 58／56／69 | 23 |
| [HW14 持續學習英文實作](../index.html#/lesson/continual-learning-workshop) | EWC、MAS、SI、SCP逐式對照 | 41／32／42 | 29 |
| [終身學習第一個實驗](../index.html#/lesson/continual-learning-qa-2021) | 任務順序與四個評測時間點 | 40／67／36 | 20 |
| [終身學習機制](../index.html#/lesson/continual-learning-mechanisms) | Replay、參數限制、擴張與同容量比較 | 50／74／49 | 18 |
| [2020 HW10 異常偵測](../index.html#/lesson/anomaly-centroids-pca-workshop-2020) | FCN、CNN、群中心、PCA與完整測試集分數 | 32／24／28 | 16 |
| [ChatGPT 三部曲 1：怎麼接話](../index.html#/lesson/chatgpt-misconceptions-2023) | 逐token生成、接龍、限制與課堂例子 | 18／12／17 | 17 |
| [ChatGPT 三部曲 2：預訓練](../index.html#/lesson/chatgpt-pretraining-2023) | 訓練資料、跨任務能力、CoQA F1與規模 | 22／16／20 | 20 |
| [ChatGPT 三部曲 3：研究問題](../index.html#/lesson/chatgpt-research-questions-2023) | 提示、知識編輯、遺忘與偵測算例 | 17／16／15 | 15 |
| [2023 課程指南](../index.html#/lesson/ml2023-course-guide) | 十五份作業、十六週安排與計分算例 | 30／16／23 | 23 |
| [ChatGPT＋Midjourney 文字冒險](../index.html#/lesson/chatgpt-midjourney-text-adventure-2023) | 兩局完整操作、提示、圖像轉換與角色狀態 | 31／26／40 | 40 |
| [2022 GPT 社會化補充](../index.html#/lesson/pretrain-alignment) | SFT、獎勵排序、KL與PPO；三回答實驗 | 57／32／64 | 20 |

本輪五本伴讀 Notebook 共 **58 個程式格**已執行並保存輸出，0 個 error。來源逐段閱讀，轉錄使用 EchoScript 設定的 OpenAI Audio API `gpt-transcribe`，並對照官方教材與原片畫面。三個分工完成交叉審閱後，逐篇驗收桌面、手機、圖片放大、章節跳轉與練習解析。

2023 第一堂的九支影片與六份教材，已由[課程指南](../index.html#/lesson/ml2023-course-guide)串起；六月二日的 HW13–15 公布安排亦接回課表。

---

## 2026-11-19 新完成與補充

| 講義 | 內容 | 段落／練習／圖 |
| :--- | :--- | :---: |
| [EWC、SI、MAS](../index.html#/lesson/continual-learning-regularization-2019) | 2019 第2、3集；損失地圖、重要性估計、逐步更新、課堂梯度問答 | 27／34／22 |
| [評測矩陣與 GEM](../index.html#/lesson/continual-learning-evaluation-2019) | 2019 第6集；ACC、BWT、FWT、投影、GEM與A-GEM實跑 | 32／40／15 |
| [模型擴張](../index.html#/lesson/continual-learning-expansion-2019) | 2019 第7集；PNN、Expert Gate、Net2Net、任務順序與Taskonomy | 27／38／16 |
| [HW10 對抗樣本](../index.html#/lesson/adversarial-attack-workshop) | 整合英文助教全片；200張PNG重讀、轉移評估、ensemble與逐步投影 | 31／25／66 |
| [HW11 領域適應](../index.html#/lesson/domain-adaptation-workshop) | 整合英文助教全片；交替更新、六輪訓練、偽標籤與checkpoint | 40／26／67 |

五份伴讀 Notebook 共 71 個程式格已完整執行並保存輸出。2019 Life Long Learning 七集已依課程原順序接回兩條學習路線。

---
