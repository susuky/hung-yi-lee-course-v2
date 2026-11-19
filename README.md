# 李宏毅學習講義

## 開啟

在資料夾雙擊 **開啟講義.cmd**，或開啟 **index.html**：

`C:\Users\hpisj\learn_cs\李弘毅class`

正文、原片關鍵幀、投影片、公式與互動都保存在專案內，可離線閱讀。原影片、官方作業與外部文件由連結開啟。

目前有 **394 篇可讀講義、15,267 題附解析練習**。正文共 17,842 節，使用 **12,504 張原片關鍵幀**與 4,706 張投影片、實驗及補充圖；共 17,210 張不同圖片、17,251 次引用。

## 製作進度

從首頁的進度區或左側「製作進度」進入 [逐片進度](index.html#/progress)。

| 項目 | 數量 |
|---|---:|
| 去重錄影 | 837 支 |
| 整片圖文完成 | 652 支 |
| 部分整理 | 2 支 |
| 製作中 | 11 支 |
| 尚待製作 | 168 支 |
| 歷年課表項目 | 1,701 項 |
| 已完成課表項目 | 1,040 項 |
| 課程 | 24 門 |

「圖文完成」表示整片內容已讀、所需原幀已檢視並放入講義、正文已覆核。講義篇數按主題計算，一篇可以整併多支影片。自己的讀完標記保存在「我的筆記」與閱讀進度中。

可以按年份、課程、類型、狀態篩選，重開頁面會保留篩選。跨年重用同一支影片只算一次；課程列表保留各年的出現位置。

「課程目錄・作業・助教」分頁保留講課、作業、助教補充與沒有公開連結的課表項目。教材列也接上從官方PDF找到的Colab、GitHub與資料集入口。

## 從哪裡開始

| 學習路線 | 主要內容 |
|---|---|
| [機器學習基礎](index.html#/route/foundations) | 模型與神經網路、Keras 手寫數字、Ensemble、損失與驗證、投影與回歸、PyTorch、音素與影像作業、CNN 特徵地圖與 t-SNE、對抗樣本與 JPEG、元學習與HW15、持續學習、策略梯度、PPO、DQN與Rainbow、Actor-Critic、稀疏獎勵與模仿、月球登陸及壓縮作業 |
| [看懂本機模型與推論](index.html#/route/local-llm) | Attention、Transformer與解碼、大模型資料與 kNN-LM、KV Cache、FlashAttention、RoPE、長文本、Mamba、對比解碼、推論加速、推理計算、模型編輯與合併 |
| [訓練與調整小模型](index.html#/route/train-small-model) | 梯度與最佳化、Keras、Ensemble、訓練診斷、Attention與Transformer、機器翻譯、半監督、元學習、預訓練與對齊、微調與遺忘、攻擊轉移與 JPEG、強化學習與模仿、推理計算與訓練、模型壓縮與編輯 |
| [設計與改善 Coding Agent](index.html#/route/coding-agent) | 工具循環、故事規劃與工具執行、上下文、RAG、多代理、ReAct、Reflexion 與 AI 村莊、Harness、對比解碼、自我修正、AI工程師作業與Teaching Monster |
| [線性代數與降維](index.html#/route/linear-algebra) | 投影、最小平方、行列式、特徵值、對角化、對稱矩陣、PCA、SVD與矩陣分解、LLE與t-SNE |
| [影像生成](index.html#/route/generation) | CNN、Autoencoder、異常分數與決策、HW8異常偵測、VAE、GAN、Normalizing Flow、視覺token、生成順序、Diffusion、Flow Matching與連續token生成 |
| [語音與語言](index.html#/route/speech) | 音素分類、RNN／LSTM、Attention與Transformer、Seq2seq解碼、機器翻譯與BERT問答作業、說話者辨識、自監督演進、語音表示、生成與SpokenLM作業 |

點圖片可開啟大圖，按「原尺寸」後可在圖內上下、左右捲動；再按一次回到完整畫面。原片幀的視窗也能直接開啟對應秒數。公式旁有手算或程式例子，章末題目選完會顯示解析。

上方搜尋查講義正文。找原始課程與教材時，使用「來源」或製作進度中的課表。

## 2026-11-18：Agent、平行生成與表示學習

這批完成 5 篇講義，涵蓋 8 支原片，共 199 節、173 題附解析練習。正文放入 135 張原片關鍵幀，另有 24 張官方說明圖與實算圖，合計 159 張圖片；More Auto-encoder 保留一段 98 秒的原始換聲示範音訊。五篇各附已執行、可修改參數的 Notebook。

| 講義 | 讀完可以跟著做什麼 | 節／題 | 原幀／全部圖片 |
|---|---|---:|---:|
| [AI Agent 的起點：計畫、環境變化與會留下來的經驗](index.html#/lesson/agent-principles-2024) | 追蹤訂餐與機器人任務的環境回饋，實算有無記憶的工具呼叫，理解 ReAct、Reflexion 與兩種 RL 分工。 | 29／14 | 26／26 |
| [讓語言模型一起做事：分流、討論、裁判與角色分工](index.html#/lesson/agent-collaboration-2024) | 從五次片名提案追完整交接，比較四種訊息流，重算模型分流、討論文字量與裁判案例。 | 37／26 | 28／28 |
| [平行生成一句話：fertility、插入編輯、CTC 與 Imputer](index.html#/lesson/non-autoregressive-generation-2020) | 逐步算 fertility、知識蒸餾、插入／刪除、CTC 路徑與 Imputer 區塊更新；23 個 Notebook 程式格保留結果。 | 60／69 | 42／51 |
| [More about Auto-encoder 2019：讓表示能配對、換聲音，也能寫摘要](index.html#/lesson/more-autoencoder-2019) | 算正負配對、IN／AdaIN、Gumbel-Softmax、VQ 三項梯度與 policy gradient，對照四個原片摘要和兩類樹狀表示。 | 45／32 | 30／34 |
| [PM2.5 回歸作業：把九小時觀測變成可重新預測的模型](index.html#/lesson/regression-air-quality-2020-workshop) | 從 CSV 重組到月內切窗、標準化、AdaGrad、固定月份驗證、模型保存和新檔推論，完成官方四題 report 的比較。 | 28／32 | 9／20 |

同時補完 [從 WGAN 到 EBGAN：分數、距離與重建能量](index.html#/lesson/gan-wasserstein)：新增 16 節、22 題、26 張原片關鍵幀與 5 張實算圖，整篇現在為 54 節、79 題。LSGAN、三種梯度懲罰、搬運配對、DRAGAN、EBGAN 與 Loss-Sensitive GAN 都有逐步計算；完整 D／G 更新程式已從正文擷取執行。這六份 Notebook 合計 67 個程式格已實際執行。

官方投影片、PPTX 講者備註、原始 Colab、report 題目與引用論文已接進相應講義。轉錄沿用作者字幕、OpenAI Audio API 的 gpt-transcribe 與 Whisper。原片中的故事、失敗例子和操作先後都接回正文；實算結果另外標明輸入、設定與數值。

## 2026-11-18：GAN 系列與兩份作業補完

本輪新增7篇、深化2篇，共216節、149題；正文使用205張原片關鍵幀、41張官方投影片與實算圖，另有7段課堂原始音訊。

| 講義 | 內容 | 節 | 原幀／全部圖片 | 題 |
|---|---|---:|---:|---:|
| [AI 工程師 Agent 實作：讓程式、錯誤與分數接成下一輪](index.html#/lesson/ai-engineer-agent-workshop) | 逐行理解CNN、draft/debug/improve、評分器與最佳程式保存，跑完官方Agent整個循環。 | 16 | 27／27 | 16 |
| [推論加速作業：從猜 token 到公平計時](index.html#/lesson/fast-inference-workshop) | 把KV Cache、FlashAttention與投機解碼的公式、論文及官方Notebook接起來。 | 26 | 24／30 | 22 |
| [Conditional GAN：照著條件畫圖，從文字到語音與影片](index.html#/lesson/conditional-generation-2018) | 從條件配對與三類判別資料，走到StackGAN、pix2pix、語音及影片生成。 | 19 | 25／26 | 16 |
| [沒有配對答案，怎麼把照片變成另一種樣子](index.html#/lesson/gan-unsupervised-conditional-2018) | 追蹤無配對映射、CycleGAN、StarGAN及共享表示，直接比較七段原始音訊。 | 31 | 22／28 | 16 |
| [GAN 修圖：從屬性向量到畫筆編修、超解析與補圖](index.html#/lesson/gan-photo-editing-2018) | 依連續原幀看懂屬性向量、畫筆編修、超解析與補圖的每個操作。 | 19 | 23／32 | 9 |
| [GAN 也能學表示：從 InfoGAN 控制數字，到拆開聲音裡的內容與說話者](index.html#/lesson/gan-representation-learning-2018) | 讀懂InfoGAN控制變數、VAE-GAN梯度、BiGAN聯合分布與語音表示。 | 28 | 23／30 | 11 |
| [文字 GAN 與 Policy Gradient：讓整句回饋教會模型怎麼接話](index.html#/lesson/gan-sequence-generation-2018) | 從MLE推到Policy Gradient，以八種結局實算baseline、逐詞回饋與取樣成本。 | 25 | 25／26 | 21 |
| [沒有配對答案，怎麼學改寫、摘要、翻譯與語音辨識？](index.html#/lesson/gan-unsupervised-sequence-2018) | 逐組解讀情緒改寫和新聞摘要，接到非配對翻譯與語音辨識的實驗條件。 | 30 | 22／28 | 22 |
| [GAN 評估：漂亮的圖、漏掉的人臉與生日悖論](index.html#/lesson/gan-evaluation-2018) | 實算IS、FID、生日悖論、mini-batch discrimination與OT，讀出分數背後的生成行為。 | 22 | 14／19 | 16 |

GAN系列可依表內順序，從Conditional GAN讀到評估。六支2018原片已完整整理，序列生成拆成前後兩篇；兩份2026作業另對照完整原音、官方投影片與Notebook。新增語音轉錄使用OpenAI Audio API的 gpt-transcribe。

## 本輪新增與補完

| 講義 | 讀完可以跟著做什麼 | 節／題 |
|---|---|---:|
| [最小平方實作：用前幾小時的空氣資料，預測下一小時 PM2.5](index.html#/lesson/least-squares-workshop) | 從手算回歸到四版作業，追出每筆預測、時間窗與共同評分時刻 | 44／30 |
| [把方向拆開來算：正交映射、正定矩陣與譜分解](index.html#/lesson/orthogonal-operators-positive-definite-exercises-2021) | 從反射與保長度，算到正定判準、譜分解和矩陣立方根 | 74／60 |
| [正交補習題：拆開向量，再把投影接起來](index.html#/lesson/orthogonal-complement-exercises-2021) | 把向量拆成正交分量，推完投影矩陣與四個基本空間 | 60／60 |
| [沿特徵方向計算：矩陣多項式、開根與不變子空間](index.html#/lesson/eigenbasis-diagonalization-exercises-2021) | 沿特徵方向算多項式、立方根、共同基底與不變子空間 | 74／60 |
| [特徵值習題：從一條方向，算到重根與相似矩陣](index.html#/lesson/eigenvalue-polynomial-exercises-2021) | 從特徵方向算到Gram零分支、四階與五階原題、左右對偶基底；附可改值Notebook | 88／96 |
| [換了基底，怎麼算同一個向量與映射](index.html#/lesson/coordinates-and-linear-maps-exercises-2021) | 從換座標到投影、反射，逐步組出線性映射 | 71／60 |
| [期中題串起來：從通解與反矩陣，看懂秩和三個空間](index.html#/lesson/linear-algebra-midterm-review-2021) | 從通解與反矩陣，算到子空間平移、基底替換、左右零空間及五階行列式；兩份可改值Notebook逐步重算 | 99／96 |
| [行列式怎麼算：從列運算到分塊與反對稱](index.html#/lesson/determinant-exercises-2021) | 用列運算、分塊與性質完整算出行列式 | 62／60 |
| [基底怎麼接起來：換基底、直和與列空間分解](index.html#/lesson/basis-direct-sum-exercises-2021) | 把基底接起來，算出換基底、直和與欄列空間 | 64／60 |
| [一群向量經過矩陣：子空間、像與逆像習題](index.html#/lesson/subspace-image-preimage-exercises-2021) | 實算像與逆像、等值集合及子空間分解 | 54／40 |
| [乘積、轉置與換座標：矩陣秩習題](index.html#/lesson/matrix-rank-transpose-exercises-2021) | 追蹤乘積秩、轉置、右側方程與消去矩陣 | 74／60 |
| [可逆矩陣怎麼用：獨立性、消去與秩的標準形](index.html#/lesson/invertibility-rank-exercises-2021) | 追蹤可逆變換、秩損失與兩輪列消去 | 54／60 |
| [換一組向量，仍組出相同目標：span 與列運算習題](index.html#/lesson/linear-combinations-span-exercises-2021) | 用係數改寫理解span，追蹤列消去與列空間 | 64／60 |
| [把 Ax=b 看成向量配方：線性系統、消去法與完整解集](index.html#/lesson/linear-combination-systems-2021) | 把基底輸入、矩陣欄與全部解接起來 | 69／60 |
| [矩陣乘法怎麼少算幾次：從 Strassen 到 AlphaTensor](index.html#/lesson/alphatensor-matrix-multiplication-2022) | 親算Strassen的七次乘法，執行官方76次實數與47次模二方案，追蹤張量殘差和搜尋成本 | 71／60 |
| [矩陣乘法怎麼證：串接、零乘積與對稱條件](index.html#/lesson/matrix-products-exercises-2021) | 追蹤變換順序，完成零乘積、trace與對稱矩陣的證明 | 46／60 |
| [先看有沒有解，再看解有多少：rank 與 RREF 習題](index.html#/lesson/rank-and-solution-exercises-2021) | 判斷有解與解的個數，從RREF追出rank、自由變數及行列關係 | 60／60 |
| [線性獨立怎麼證：換向量、唯一係數與投影反例](index.html#/lesson/linear-independence-proofs-2021) | 用零組合證明獨立，解出唯一係數並看懂投影反例 | 46／60 |
| [Colab 操作：從跑一格程式，到把作業完整存好](index.html#/lesson/colab-linear-algebra-tutorial-2021) | 從程式格、工作目錄到保存成果，接上2022範例的歷史編號 | 47／36 |
| [PageRank 作業：從一條連結、固定分數到 300 頁排名](index.html#/lesson/pagerank-homework-2021) | 把連結方向、停止誤差與五頁排名接回官方程式，改圖重跑 Notebook | 93／96 |
| [SVD 圖片壓縮作業：照片、國旗與被捨掉的奇異值](index.html#/lesson/svd-image-compression-homework-2021) | 從四個像素到完整圖片，接起 SVD、明暗拉伸、整數轉型與 JPEG | 66／84 |
| [把餘弦變成座標：從頻率篩選到 JPEG 的 8×8 算例](index.html#/lesson/cosine-transform-homework-2021) | 從兩個餘弦看半格取樣、頻率座標與重建誤差，接上官方程式與原資料 | 99／80 |
| [Hill Cipher：從一段文字，算到找回加密矩陣](index.html#/lesson/hill-cipher-homework-2021) | 沿文字排欄、模反矩陣與金鑰還原，跑完官方兩題和答案檔 | 93／80 |
| [Cycle Detection 作業：把有向環寫成列相加與矩陣冪](index.html#/lesson/cycle-detection-homework-2021) | 從兩種矩陣表示、相接列相加到 Boolean 矩陣冪與原作業重跑 | 105／104 |
| [線性代數的第一堂：從三條方程式走到系統、濾波與影像壓縮](index.html#/lesson/linear-algebra-introduction-2016) | 用矩陣串起電路、訊號、換座標與各章問題 | 61／60 |
| [機器學習第一堂課：從一封信、sigmoid 到兩層網路](index.html#/lesson/machine-learning-first-lecture-2016) | 從信件特徵算出機率，親算梯度更新、XOR 與錯誤成本 | 80／84 |
| [Beyond Vectors：把矩陣與函數放進同一套幾何](index.html#/lesson/beyond-vectors-2016) | 從矩陣與函數、微分及轉置到函數內積、正交多項式與 Fourier 展開 | 90／60 |
| [PageRank：從網頁連結到固定分數、隨機跳轉與收斂](index.html#/lesson/pagerank-2016) | 從超連結分數、固定分布到隨機跳轉、收斂證明與程式實作 | 60／60 |
| [期末複習：把特徵向量、子空間、微分與內積的條件看清楚](index.html#/lesson/final-review-2016) | 逐題拆解特徵值、函數空間與內積題，用反例和完整演算判斷條件 | 72／84 |
| [ChatGPT 線代考古題：判讀回答，再把五道算子題算完](index.html#/lesson/linear-algebra-chatgpt-exams-2022) | 五道算子題、2023五道判斷與三向量題完整解答，附可改矩陣與向量的Notebook | 47／28 |
| [SVD：從方向與伸縮到低秩近似、影像壓縮與降維](index.html#/lesson/singular-value-decomposition-2016) | 從因子尺寸、秩與截斷誤差，接完整手算、影像重建與儲存量 | 60／60 |
| [正交與對稱矩陣：從保長到譜分解](index.html#/lesson/orthogonal-symmetric-matrices-2016) | 沿指定方向構造正交矩陣，逐步算完共軛內積、正交對角化與譜投影 | 74／60 |
| [正交基底：從內積座標到 Gram–Schmidt 與 QR](index.html#/lesson/orthogonal-basis-2016) | 從內積讀出座標，逐步完成 Gram–Schmidt、QR、投影與四維算例 | 74／80 |
| [正交投影：從正交補到最小平方與多項式擬合](index.html#/lesson/orthogonal-projection-2016) | 用正交分解找最近點，完整算過投影矩陣、最小平方、多項式與原始回歸資料 | 75／60 |
| [正交向量：獨立性的證明與單位化](index.html#/lesson/orthogonal-vectors-2016) | 逐對算內積，完整走過非零正交集合的獨立性與單位化 | 29／32 |
| [正交：p 範數、內積與長度不等式](index.html#/lesson/orthogonality-2016) | 從 p 範數的同向量比較走到等距輪廓、最大分量、內積不等式與投影證法 | 76／80 |
| [線性算子的對角化：換座標、矩陣冪與 PageRank](index.html#/lesson/linear-operator-diagonalization-2016) | 用換座標計算線性算子，解讀廣義特徵向量鏈與PageRank | 65／60 |
| [對角化：特徵基底、矩陣冪與狀態轉移](index.html#/lesson/diagonalization-2016) | 從特徵基底算到矩陣冪；參數 c 的重根情況、基底退化與可改值 Notebook | 86／80 |
| [特徵多項式：從根走回特徵空間](index.html#/lesson/characteristic-polynomial-2016) | 從多項式根求零空間，判讀重根與幾何重數，操作位移矩陣互動圖 | 74／60 |
| [特徵值與特徵向量：方向、零空間與反覆相乘](index.html#/lesson/eigenvalues-eigenvectors-2016) | 從不變方向求特徵空間，算出換座標、反覆相乘與浮點殘差 | 68／60 |
| [秩、乘積與旋轉：追出消失的方向](index.html#/lesson/rank-review-complement-2016) | 算出合成時損失的方向，串起秩、行列式、旋轉與投影 | 74／60 |
| [線性函數換座標：鏡射、相似矩陣與恢復映射](index.html#/lesson/linear-function-coordinate-2016) | 函數的矩陣表示與換基底 | 68／60 |
| [基底用在機器學習：PCA、非負部件與圖片辨識](index.html#/lesson/basis-machine-learning-2016) | 用PCA與NMF重建手寫數字，追蹤字典尺度如何改變最近鄰分類 | 48／60 |
| [座標系統：換基底與旋轉曲線](index.html#/lesson/coordinate-system-2016) | 座標、換基底與旋轉曲線 | 68／60 |
| [矩陣的三個子空間 2016：主元、零方向與秩－零度](index.html#/lesson/matrix-associated-subspaces-2016) | 欄、列、零空間與秩－零度 | 40／60 |
| [基底與維度：從刪減、擴充到唯一座標](index.html#/lesson/basis-dimension-2016) | 從原欄選基底、維度與刪減擴充到指定子空間的判定 | 70／60 |
| [子空間 2016：零方向、可達輸出與整個解集合](index.html#/lesson/subspace-2016) | 從封閉條件、零空間與欄空間到完整解集合 | 40／60 |
| [自監督學習：把資料變成問題，從遮字走到對比表示](index.html#/lesson/self-supervised-ta-2020) | 親算遮罩、重建與對比目標，追蹤四個小模型的表示如何改變 | 80／60 |
| [HW9 非監督式學習：從重建圖片到分群，讀懂每一步的變化](index.html#/lesson/unsupervised-hw9-2020) | 從重建圖片走到分群，親算Kernel PCA、t-SNE並比較表示尺度 | 64／72 |
| [行列式：從面積的方向，算到排列、逆矩陣與方程](index.html#/lesson/determinants-2016) | 伴隨矩陣、Cramer公式與行列式性質 | 80／60 |
| [2020 HW8 Seq2seq：把英文翻成中文，從資料走到解碼](index.html#/lesson/seq2seq-hw8-2020) | 完成英文到中文翻譯，實算注意力、teacher forcing、排程與beam search | 64／72 |
| [逆矩陣：把映射還原，從物料需求走到解方程](index.html#/lesson/matrix-inverse-2016) | 逆矩陣、列運算與線性方程 | 79／60 |
| [矩陣乘法：合成映射、分塊、外積與實際計時](index.html#/lesson/matrix-multiplication-2016) | 矩陣乘法、外積與區塊 | 76／60 |
| [把學生模型裝進小檔案：2020 HW7 的剪枝、蒸餾與量化](index.html#/lesson/network-compression-hw7-2020) | 依原作業搬移通道、修正 optimizer，訓練小模型並寫出可載入的量化檔 | 64／72 |
| [從 RREF 看懂矩陣：欄關係、rank 與所有可能的解](index.html#/lesson/rref-structure-2016) | 從主元、欄關係與零空間，讀出可達目標及解的結構 | 70／60 |
| [模型縮小之後，究竟省在哪裡？剪枝、蒸餾、量化與提早退出](index.html#/lesson/network-compression-2019) | 訓練並比較剪枝、蒸餾、量化、分離式卷積與提早退出的實際成本 | 84／72 |
| [解線性方程組：把消去步驟走完，再讀出全部解](index.html#/lesson/solving-linear-equations-2016) | 從可逆列運算、階梯形與自由變數，接到完整解與區塊消去 | 66／60 |
| [線性獨立與解的個數：從兩組配方找到整條解線](index.html#/lesson/linear-independence-solutions-2016) | 從兩個答案走到整族解、零空間、rank 與 nullity | 65／60 |
| [把新任務當成一串輸入：LSTM、外部記憶與 SNAIL（2019）](index.html#/lesson/train-test-rnn-meta-2019) | 追蹤支援資料如何留下記憶，實跑 LSTM、TC、attention 與 SNAIL 的少樣本任務 | 60／60 |
| [線性組合與 Span 2016：方程有沒有解，從圖片與向量看起](index.html#/lesson/span-linear-combinations-2016) | 從三個方程組、可達直線與平面，接到圖片的線性組合 | 62／60 |
| [讓 LSTM 學會更新參數：梯度、記憶與新任務（2019）](index.html#/lesson/lstm-learned-optimizer-2019) | 實跑逐座標更新器，追蹤門、梯度路徑、長程震盪與少樣本尾端失敗 | 83／72 |
| [只給幾張圖，模型怎麼認出新類別？Siamese、Prototype 與 Relation（2019）](index.html#/lesson/metric-meta-learning-2019) | 用同一批支援圖比較中心、注意力與可學比較器，追出 Relation 的 0.2 常數解 | 72／72 |
| [向量與矩陣 2016：從逐格計算到辨認線性系統](index.html#/lesson/vectors-matrices-products-2016) | 向量、矩陣與線性組合 | 62／60 |
| [給模型十個點，它怎麼學會新任務？MAML、FOMAML 與 Reptile（2019）](index.html#/lesson/maml-2019) | 手算內外層梯度，用十個點比較 MAML、FOMAML、Reptile 與共同訓練 | 80／72 |
| [Structured Prediction 與 Gibbs：從候選打分、權重更新，到一格一格抽樣](index.html#/lesson/structured-gibbs-2017) | 手算候選分數與 Gibbs 抽樣，比較整張答案、逐像素決策與機率品質 | 90／72 |
| [矩陣分解 2017：問號怎麼補，電影評分怎麼學](index.html#/lesson/matrix-factorization-2017) | 手算遮罩與偏差，訓練推薦模型，比較隨機切分與時間切分 | 68／72 |
| [Keras 2016：資料怎麼分批，網路又學到了什麼？](index.html#/lesson/keras-mini-batch-2016) | 手算mini-batch、比較shuffle，讀懂權重圖、t-SNE與Reuters分類結果 | 60／72 |
| [機器學習導論：把資料變成一個會預測的函數](index.html#/lesson/machine-learning-introduction-2017) | 用原始PM2.5作業串起函數、損失、梯度、切分與驗證選模 | 75／75 |
| [回歸 2017：從一條直線，走到特徵與正則化](index.html#/lesson/regression-2017) | 從寶可夢回歸算出步長、基底、類別交互項與ridge | 72／72 |
| [Keras四段實作：讀懂loss、batch、Dropout與FizzBuzz的訓練結果](index.html#/lesson/keras-training-demos-2017) | 實跑loss、batch、尺度、Adam、Dropout與FizzBuzz並追查錯例 | 72／72 |
| [從全連接層走到記憶：RNN、LSTM、GRU](index.html#/lesson/fully-connected-rnn-2017) | 手算全連接、RNN與各種閘門，實跑標記加總和延遲標籤 | 80／72 |
| [CNN 與 Pooling：從共享權重到語音前端](index.html#/lesson/cnn-pooling-2017) | 用平移、位置與詞表實驗理解局部連接、權重共享和pooling | 66／64 |
| [Language Modeling 2017：句子的分數，從哪個詞開始改變？](index.html#/lesson/language-modeling-2017) | 從句子機率與NCE走到HW1填空，拆開詞表、前文與後文的影響 | 73／72 |
| [Highway 與 Grid LSTM：讓資訊沿深度走下去](index.html#/lesson/highway-grid-lstm-2017) | 逐項計算捷徑梯度，追蹤Grid的時間與深度狀態及長度外推失敗 | 56／56 |
| [一個參數走兩條路，梯度要怎麼算？](index.html#/lesson/computational-graph-2017) | 逐邊算反向傳播，實作共享權重、RNN展開與Hessian-vector product | 68／68 |
| [深網路怎麼學得動：BN、SELU、Highway 與 Grid LSTM](index.html#/lesson/deep-network-training-2018) | 實跑31層網路，比較BN、SELU、Highway與殘差連接的訓練曲線 | 78／72 |
| [讓模型幫你挑設定：從隨機搜尋到共用權重](index.html#/lesson/learning-to-learn-2018) | 用固定預算比較搜尋方法，追蹤NAS控制器與共用權重的排名 | 70／64 |
| [Attention 2018：一邊找線索，一邊讀寫記憶](index.html#/lesson/attention-based-model-2018) | 從逐輪讀取到外部記憶，手算NTM與Stack並訓練問答模型 | 85／72 |
| [梯度接近零之後：Hessian、駐點與 100 次實驗](index.html#/lesson/stationary-points-2018) | 從二維手算走到100次訓練，追蹤梯度、Hessian與負曲率方向 | 72／72 |
| [損失曲面2018：鞍點、路徑與同一個函數的不同模樣](index.html#/lesson/loss-surface-geometry-2018) | 畫出八條訓練軌跡、插值與PCA，看同一個函數如何呈現不同曲面 | 80／80 |
| [連亂標籤都記得住，為什麼新題還能答對？](index.html#/lesson/generalization-capability-2018) | 實跑固定亂標籤與重新洗牌，追蹤記憶能力、寬度和錯題信心 | 60／60 |
| [Generalization Indicator 2018：敏感度、平坦度與 batch size](index.html#/lesson/generalization-indicator-2018) | 實算輸入敏感度、平坦度與batch size，追蹤指標何時有用 | 72／72 |
| [淺層網路能逼近任何函數嗎？從折線到571個參數](index.html#/lesson/universal-approximation-2018) | 從兩個ReLU手算折線，建構誤差上界，再訓練571參數的小網路 | 54／54 |
| [Potential of Deep 2018：用少量神經元反覆折疊](index.html#/lesson/deep-network-expressivity-2018) | 14個ReLU反覆折疊成128段直線，實跑同參數MNIST、平方與乘法 | 80／72 |
| [深層究竟省下多少？從 x² 的最佳直線算起](index.html#/lesson/deep-vs-shallow-2018) | 從x²最佳直線與h⁵/180算出淺層成本，再比較深層建構與真實訓練 | 56／56 |
| [進階強化學習：模型怎麼規劃，經驗怎麼重用，對手怎麼變強](index.html#/lesson/reinforcement-learning-advanced-ta-2020) | 實跑世界模型、記憶與多代理，逐步讀懂MuZero、Dreamer與機器人動作 | 80／80 |
| [Policy Gradient 補講：把一次動作變成一筆加權分類資料](index.html#/lesson/policy-gradient-supplement-2018) | 把PG梯度逐項換成加權分類，實跑正負權重、舊資料與baseline的影響 | 36／36 |
| [Recursive Network：先組哪兩個詞，會改變整句意思](index.html#/lesson/recursive-network-2018) | 從詞的組合順序算到RNTN與Tree-LSTM，實跑SST並改變句子樹結構 | 50／50 |
| [Q-learning：先替下一步打分，再從示範學目標](index.html#/lesson/q-learning-2018) | 六個狀態一路跑表格Q、DQN、DDPG與模仿學習，逐項拆開target與bootstrap | 68／68 |
| [Sequence-to-sequence 2018：讓影片變成一句話](index.html#/lesson/seq2seq-2018) | 實跑原HW2-1影片描述，用七支影片對照attention、scheduled sampling、beam與coverage | 74／72 |
| [深一點為什麼可能更省？共享特徵、摺紙與609參數實驗](index.html#/lesson/why-deep-2016) | 共用特徵、摺紙與同609參數的深淺比較，接上聲學模型與特徵鄰居實驗 | 74／74 |
| [Sequence Labeling：從一個詞的猜測，走到整句一起決定](index.html#/lesson/sequence-labeling-2016) | 從HMM與Viterbi到CRF、結構化SVM及雙向LSTM，實做七組詞性標註模型 | 50／16 |
| [Reinforcement Learning：最後才拿到分數，前面的動作怎麼學](index.html#/lesson/reinforcement-learning-2016) | 用三步遊戲實跑六條訓練路線，逐項算回報、baseline、MC／TD與policy improvement | 63／63 |
| [Gated RNN 與序列生成：記住什麼，下一字又該看哪裡](index.html#/lesson/gated-rnn-sequence-generation-2017) | 拆開LSTM與GRU的記憶，實算生成、attention、beam search與序列回饋 | 66／66 |
| [換一批資料，模型會變多少？Bias、Variance 與選模實驗](index.html#/lesson/bias-variance-2016) | 換資料、模型與正則化，實算偏差變異、選模樂觀與最後一次測試 | 62／62 |
| [Autoencoder：從壓縮與重建，走到去噪、檢索與生成](index.html#/lesson/autoencoder-2016) | 從壓縮、去噪與檢索一路算到轉置卷積，實訓後比較重建圖和特徵鄰居 | 68／68 |
| [詞向量怎麼長出語意？從共享查表到句子與文件表示](index.html#/lesson/word-embedding-2016) | 追共享查表的梯度，實訓詞向量並比較語境、座標旋轉、類比與文件表示 | 58／58 |
| [Transfer Learning：換了資料，舊模型要怎麼接著用](index.html#/lesson/transfer-learning-2016) | 用16筆標籤微調，再實跑DANN、多任務與屬性零樣本，檢查舊知識幫到哪裡 | 58／60 |
| [同一段聲音，換個問題：DLHLP課程導讀與第一個語音實驗](index.html#/lesson/dlhlp-course-guide-2020) | 從聲音與文字的六種介面接到五份作業，實訓數字／講者分類並聽新講者與雜訊錯例 | 68／68 |
| [RNN 怎麼一句句寫下去：注意力、記憶與生成時的錯誤](index.html#/lesson/seq2seq-rnn-attention-2017) | 手算注意力、記憶與覆蓋梯度，實訓四條生成路線並比較長序列、排程與beam search | 63／64 |
| [聊天機器人怎麼控制人設與語氣：從 Persona、CTRL 到 PPLM](index.html#/lesson/controllable-chatbot-2020) | 實訓小型Transformer與控制頭，追人設、詞袋與PPLM如何改變同一個問題的回應 | 60／60 |
| [統計式語音轉換：從條件高斯到直接改波形](index.html#/lesson/statistical-voice-conversion-2019) | 實訓GMM聲音轉換，沿DTW、MLPG、GV與直接波形修改逐步計算並播放九段聲音 | 72／72 |
| [BERT 作業工作坊：分類、斷詞、句法樹與中文問答](index.html#/lesson/bert-workshop-2020) | 實作中文分類、BMES斷詞、52個句法探針與QA切窗，沿真實錯例完成三份作業報告 | 81／72 |
| [問答的第一步：找答案、留白，再去搜尋](index.html#/lesson/question-answering-foundations-2020) | 實訓SQuAD 2.0模型，手算答案與留白門檻，再看取回更多段落時如何選錯答案 | 54／56 |
| [問答模型怎麼接線索：從雙向注意力到多跳與對話](index.html#/lesson/question-answering-advanced-2020) | 實訓一跳、三跳與只看問題的三條基線，逐跳讀注意力並換掉情境追查答案 | 72／72 |
| [對話狀態追蹤：「車子改去旅館」，模型改了哪一格？](index.html#/lesson/dialogue-state-tracking-2020) | 實訓兩種中文對話追蹤模型，觀察跨輪複製、KEEP沿用與欄位換序造成的失敗 | 56／56 |
| [「先不要預訂」怎麼讀？從NLP任務一路做出訂房模型](index.html#/lesson/nlp-tasks-2020) | 從輸入與輸出認識NLP任務，實訓訂房意圖與slot模型，再用改期與否定句找失敗原因 | 72／72 |
| [ELMo、BERT、GPT：同一個 bank，為什麼要有不同向量？](index.html#/lesson/elmo-bert-gpt-2019) | 實訓雙向與單向語言模型，用14個probe追同一個bank的向量，手算MLM、答案區間與條件分布 | 53／53 |
| [BERT 入門與微調：同一個模型，五種更新方式](index.html#/lesson/bert-introduction-finetuning-2020) | 用同一份SST-2資料實跑五種BERT更新方式，追蹤凍結、adapter、完整微調與權重回復 | 48／48 |
| [BERT 家族：遮住、換掉、打亂之後，模型究竟在學什麼？](index.html#/lesson/bert-family-2020) | 逐步拆解遮罩、置換、排列與重建目標，實訓MLM與RTD，再比較POS及重複資料敏感度 | 60／60 |
| [「他」到底是誰？從一條代名詞連線跑到整篇共指群組](index.html#/lesson/coreference-resolution-2020) | 追蹤mention、先行詞與群組，實訓1,400次更新，再縮小候選預算觀察漏字如何改變分組 | 56／56 |
| [MultiBERT：英文教會的答案，換成中文還找得到嗎？](index.html#/lesson/multilingual-bert-2020) | 實際抽取mBERT表示，對照跨語POS、語言辨識、句子檢索與中心平移 | 54／56 |
| [Constituency Parsing：把一句話組成一棵樹](index.html#/lesson/constituency-parsing-2020) | 實訓span模型並用CKY組樹，逐步手算分割點、空標籤與交叉括號 | 48／48 |
| [Dependency Parsing：替每個詞找 head，再把整句接成樹](index.html#/lesson/dependency-parsing-2020) | 實訓biaffine模型，對照greedy、MST及單ROOT解碼，再把600次更新減半重跑 | 48／48 |
| [沒有逐句答案，怎麼學會改寫、摘要、翻譯與辨識？](index.html#/lesson/text-style-transfer-2020) | 從Gumbel與REINFORCE追到摘要、回譯和GAN-HMM，實訓3,200次更新並保留回譯退步的輪次 | 83／83 |
| [HW5 文字風格轉換：把模型跑起來，再看懂它怎麼改寫](index.html#/lesson/text-style-transfer-workshop-2020) | 跑完2,300次更新，逐項讀原始作業程式、改寫樣本、控制組與評估指標 | 50／50 |
| [Audio BERT：遮住聲音後，模型學到了什麼？](index.html#/lesson/audio-bert-pretraining-2020) | 讀完105頁助教教材，實作遮罩聲學預訓練，對照18組下游結果與擾動測試 | 48／48 |
| [Audio BERT：共用一組參數，再看注意力保留了什麼](index.html#/lesson/audio-bert-models-2020) | 重算共享層梯度、注意力指標與音素關係，對照head／span刪除如何改變任務 | 53／56 |
| [Tacotron：從一行文字，走到 attention、頻譜與停止訊號](index.html#/lesson/tts-tacotron-2020) | 從文字、CBHG與注意力跑完1,600次更新，對照4段原課音訊與停止判斷 | 44／44 |
| [Beyond Tacotron：把發音、長度和風格變成可控制的輸入](index.html#/lesson/tts-beyond-tacotron-2020) | 實訓duration與GST，算Speech Chain梯度、長度調整和未配對語音訓練 | 48／48 |
| [說話者驗證：新聲音來了，門檻該放哪裡？](index.html#/lesson/speaker-verification-2020) | 用200位不同說話者訓練TDNN，逐筆比較CE、GE2E與門檻的誤收／誤拒代價 | 48／48 |
| [HMM 自修：從 27 條隱藏路徑，算到前後向、Viterbi 與參數更新](index.html#/lesson/hmm-foundations-ocw2016) | 從27條路徑手算forward/backward、Viterbi、scaling與五輪Baum–Welch | 50／50 |
| [HMM 怎麼練出來：期望次數、LBG 與 Baum–Welch](index.html#/lesson/hmm-estimation-ocw2016) | 算gamma/xi、GMM與LBG，實跑五次重分段與24次Baum–Welch | 48／48 |
| [語音分離：把兩個聲音拆開，從Deep Clustering、PIT到Conv-TasNet](index.html#/lesson/speech-separation-2020) | 聽原課音訊、算遮罩與PIT，實訓Conv-TasNet並追資料外失敗 | 66／66 |
| [語音分離作業：用原始混音跑完Conv-TasNet，聽PIT與參數改動的結果](index.html#/lesson/speech-separation-workshop-2020) | 跟原作業資料跑六組30epoch、比較21段音訊並產出完整report/ZIP | 41／44 |
| [HMM 語音辨識：讓聲音走過狀態，再接上神經網路](index.html#/lesson/asr-hmm-2020) | 算六框十條對齊與posterior/prior，實跑GMM、DNN、重新對齊與Tandem | 44／44 |
| [同一句 cat，三種對齊走法：HMM、CTC 與 RNN-T](index.html#/lesson/asr-alignment-2020) | 列出HMM、CTC、RNN-T的244條範例路徑，手算blank、重複字與機率總和 | 35／44 |
| [RNN-T 訓練：把所有對齊的機率，變成兩個網路的梯度](index.html#/lesson/asr-rnnt-training-2020) | 算forward-backward與γp−ξ，實訓756參數模型，追長字串漏字與beam前綴加總 | 44／44 |
| [N-gram語言模型：一句話的機率，怎麼走到平滑、詞類與中文斷詞？](index.html#/lesson/ngram-smoothing-ocw2016) | 手算PP、Good–Turing、Katz、Brown與中文斷詞，聽兩種聲源並跑20格Notebook | 48／48 |
| [語音辨識從哪裡開始：把聲音與答案表示清楚](index.html#/lesson/asr-overview-2020) | 把真實WAV算成logmel、MFCC與delta，實訓三字辨識器並追新說話者的47筆錯誤 | 38／44 |
| [Listen, Attend, Spell：模型怎麼邊看聲音、邊拼出文字？](index.html#/lesson/asr-listen-attend-spell-2020) | 手算attention、beam與梯度，實訓12,725參數LAS，逐字追對齊與長句漏字 | 44／44 |
| [CTC 到 RNN-T、MoChA：聲音還在進來，文字怎麼接著長？](index.html#/lesson/asr-ctc-transducers-2020) | 從81條CTC路徑算到梯度，實訓615參數模型，再算RNN-T、RNA與MoChA | 44／44 |
| [語音辨識作業：把 WAV、CTC、語言模型一路接到 CSV](index.html#/lesson/end-to-end-asr-workshop-2020) | 沿真實HW1錄音跑attention、joint CTC、LM與beam，保存1000筆CSV及失敗對齊 | 43／44 |
| [稀疏獎勵的下一步：讓練習起點和子目標自己長出來](index.html#/lesson/sparse-reward-curriculum-2018) | 從輔助任務的梯度，實跑反向課程與階層子目標，保留起點集合清空的實際結果 | 34／40 |
| [Voice Conversion 2：CycleGAN 轉得回來，途中保留了什麼？](index.html#/lesson/voice-conversion-cyclegan-stargan-2020) | 實訓兩組CycleGAN、算Patcher更新與20參數flow，追內容配對、條件與可逆性 | 38／40 |
| [語言模型怎麼幫語音辨識：從 N-gram 算到三種 Fusion](index.html#/lesson/asr-language-modeling-2020) | 從N-gram手算與九句RNN實訓，走完beam裁切、LM接口及三種Fusion的分數與梯度 | 44／44 |
| [2018 Pong作業：從兩張畫面到一次策略更新](index.html#/lesson/pong-policy-gradient-hw2018) | 對照官方作業，從兩張畫面算回報與策略更新，實跑128局訓練和原測試30局 | 32／36 |
| [HW4-2：把 Breakout 的畫面、DQN 與報告接起來](index.html#/lesson/breakout-dqn-hw2018) | 走完原始Atari包裝、DQN/DDQN訓練、生命段落評估與PER sum-tree手算 | 31／36 |
| [A3C 與 DDPG：把梯度交回中央，讓 actor 學會連續動作](index.html#/lesson/a3c-ddpg-2018) | 算entropy、非同步舊梯度與兩筆DDPG更新，再實跑6500次連續控制互動 | 36／40 |
| [Voice Conversion：把一句話的內容和音色拆開，重組成另一個聲音](index.html#/lesson/voice-conversion-disentanglement-2020) | 沿原片拆解內容與音色，手算IN/AdaIN並比較兩個實訓模型、五段聲音 | 38／40 |
| [Voice Conversion HW2：從五張 embedding 到一條真的會更新生成器的 loss](index.html#/lesson/voice-conversion-workshop-2020) | 讀五張embedding、兩語者StarGAN與WORLD流程，實算通道參數和生成器分類梯度 | 35／40 |
| [知識蒸餾助教課：學生要學答案、特徵，還是關係](index.html#/lesson/knowledge-distillation-ta-2020) | 從溫度與KL算到DML、FitNet、關係蒸餾，實際比較39參數學生的七種訓練法 | 45／48 |
| [強化學習與策略梯度：把未來的分數算回現在](index.html#/lesson/reinforcement-basics) | 從兩步遊戲算策略梯度、baseline與credit assignment；比較9600局的有記憶與單畫面策略 | 47／50 |
| [Vocoder：從 WaveNet 的下一個 sample，走到 WaveGlow 的整段聲音](index.html#/lesson/neural-vocoders-2020) | 逐段看WaveNet、FFTNet、WaveRNN與WaveGlow，聽相位對照、訓練小型WaveNet並手算flow | 38／40 |
| [連續動作 Q-learning：從抽樣找動作，到直接讀出 μ](index.html#/lesson/q-learning-continuous-actions-2018) | 比較抽樣與梯度找動作，手算NAF矩陣並實際訓練兩狀態的連續控制 | 33／36 |
| [PPO：舊資料怎麼重用，更新又該走多遠](index.html#/lesson/ppo-policy-updates-2018) | 重算 importance ratio、KL 與 clip，固定採樣預算比較多輪更新，追舊 log-prob 的梯度 | 37／44 |
| [Q-learning 與 DQN：讓未來回報一段段傳回現在](index.html#/lesson/q-learning-dqn-2018) | 從三狀態世界算 Policy Iteration、MC／TD，再用兩組 12,000 次互動比較探索與 DQN | 40／44 |
| [Q-learning 進階：從估高的分數，一路算到 Rainbow](index.html#/lesson/q-learning-advanced-2018) | 親算 Double DQN、Dueling、PER、n-step、NoisyNet 與分布投影，再做一次 Rainbow 更新 | 29／40 |
| [剪枝助教課：四種分數怎麼算，通道又該怎麼刪](index.html#/lesson/network-pruning-ta-2020) | 用同一個四通道模型算四種剪枝分數，實體縮網路、重估輸出層，追 mask 與重訓預算 | 38／44 |
| [用 Keras 辨認手寫數字：從 784 個像素跑到第一次預測](index.html#/lesson/keras-mnist-workshop-2017) | 把 MNIST 從 784 像素跑到預測，追參數、每批更新、驗證曲線與真實誤判 | 25／32 |
| [Ensemble：讓模型互補，從 Bagging 算到 AdaBoost 與 Stacking](index.html#/lesson/ensemble-2016) | 親算三輪 AdaBoost，追三十輪 margin，再跑 Random Forest 與 Stacking 的資料切分 | 41／42 |
| [梯度下降為什麼停住？狹谷、鞍點、Batch 與 Momentum](index.html#/lesson/gradient-optimization) | 重跑十筆資料示範，比較四條更新路徑，算穩定步長與標準化的作用 | 40／47 |
| [CNN：從滑動內積、共享梯度到 DeepDream 與風格轉換](index.html#/lesson/cnn) | 逐格算卷積與共享梯度，固定網路改輸入，再算 Gram matrix 與風格梯度 | 55／71 |
| [自監督學習：從遮字梯度到 BERT、GPT 與跨語言表示](index.html#/lesson/self-supervised) | 算遮字更新、問答視窗座標、跨語言平均位移、表示塌縮與因果遮罩 | 52／74 |
| [長序列 attention：少算配對、壓縮 K／V，或改寫聚合](index.html#/lesson/attention-variants-2022) | 用八個token比較稀疏、Sinkhorn、Linformer與核聚合，實算路由及Synthesizer更新 | 44／52 |
| [2019 HW2：從資料欄位到收入分類](index.html#/lesson/income-classification-workshop-2019) | 對照兩份助教原碼，從標準化、梯度和共享covariance走到CSV與報告 | 30／36 |
| [f-GAN：從分布的差異，推回判別器的目標函數](index.html#/lesson/gan-f-divergence-2018) | 把凸共軛、判別器下界與生成器更新，接成可重跑的三格分布實驗 | 32／36 |
| [GAN：從兩步更新，看懂生成器怎麼學會畫圖](index.html#/lesson/gan) | 逐步看D/G更新與人臉訓練；補相加輸入的資訊碰撞和三種loss的梯度 | 30／32 |
| [WGAN：讓分布靠近的每一步都有訊號](index.html#/lesson/gan-wasserstein) | 從搬運距離算到GP、LP及CT-GAN，重做固定dropout遮罩的兩參數更新 | 32／37 |
| [Structured Perceptron：把每次猜錯變成權重更新](index.html#/lesson/structured-perceptron-2016) | 跑完五次權重更新，親算可分條件、更新次數上界與特徵縮放 | 24／24 |
| [Structured SVM：把答案拉開距離，逐輪找出最難的候選](index.html#/lesson/structured-svm-2016) | 從三個候選框算 hinge 與梯度，再跑 cutting plane、序列訓練與 Viterbi | 42／44 |
| [RNN 與 LSTM：前面的資訊留在哪裡？](index.html#/lesson/rnn) | 算共享參數、雙向狀態、切段與 padding，再逐步比較 LSTM 和 GRU | 21／35 |
| [GPT-3：把範例放進輸入，模型怎麼接著做？](index.html#/lesson/gpt3-in-context-learning-supplement-2020) | 重算候選答案機率、示範歧義與 K 的選擇，追到 Image GPT 的像素接續 | 26／34 |
| [BatchNorm 與 LayerNorm：一起算哪些值，梯度又怎麼走？](index.html#/lesson/normalization) | 沿英文原片算BatchNorm的平均、變異與反向梯度，再比較白化 | 28／24 |
| [Pointer Network：從凸包選點，到把原文的詞帶進摘要](index.html#/lesson/pointer-network-2017) | 跑30參數的凸包選點模型，再算摘要的copy gate與coverage | 36／40 |
| [Autoencoder：壓縮、去噪、表示學習與異常偵測](index.html#/lesson/autoencoder-anomaly) | 從瓶頸、去噪走到VQ查表，親算距離、內積與soft/hard梯度 | 29／37 |
| [模型很有信心，資料卻很陌生：異常偵測的分數與決策](index.html#/lesson/anomaly-detection-decisions-2019) | 重現Twitch玩家高斯分數，算信心訓練、門檻成本與Isolation Forest | 45／56 |
| [Transformer 怎麼讀懂輸入，再一步步產生輸出？](index.html#/lesson/transformer-generation) | 追Encoder/Decoder每個張量，再算集合標籤順序與OCD的一步更新 | 21／24 |
| [Seq2seq 怎麼學，怎麼選出完整一句話？](index.html#/lesson/seq2seq-training-decoding) | 把token loss、padding、beam search與整句reward接成可重算的流程 | 16／16 |
| [把 BERT 用到沒看過的資料](index.html#/lesson/bert-three-stories-2022) | 手算 MRR、跨語言轉換與語音答案時間，接上 DUAL 和人工預訓練 | 29／26 |
| [PLM 助教補充：提示、微調與提早退出](index.html#/lesson/plm-efficient-adaptation-ta-2022) | 沿 LM-BFF、PET、T0 算資料量，再算 Adapter、LoRA、Prefix 與早退門檻 | 38／45 |
| [SVM：hinge、margin 與 kernel](index.html#/lesson/support-vector-machines-2016) | 算次梯度、slack、support vector、二次 kernel 與 RBF，實跑 train/dev/test 選參數 | 27／30 |
| [結構化預測：替完整答案打分](index.html#/lesson/structured-prediction-2016) | 列出八條序列，親算 Viterbi 的分數、前驅與回溯 | 14／20 |
| [深度的用處：把一個小動作反覆組起來](index.html#/lesson/why-deep-composition-2022) | 親算三角波反覆摺疊、平方逼近與parity，追寬度、深度與誤差各怎麼改變 | 32／36 |
| [Spatial Transformer：讓網路自己決定到哪裡取樣](index.html#/lesson/spatial-transformer-2017) | 從仿射座標、四鄰點插值算到定位網路梯度，再跑80參數小模型 | 44／44 |
| [PyTorch：Tensor、DataLoader與autograd](index.html#/lesson/pytorch-tensor-data-workshop) | 對照2022原片與官方Notebook，追Tensor形狀、參數登錄及每批資料 | 39／52 |
| [壓縮模型前，先選對要省的東西](index.html#/lesson/network-compression-decision-workshop-2021) | 追剪枝、蒸餾、量化與矩陣分解各自改了哪個運算，重算參數與算量 | 32／25 |
| [提示與微調](index.html#/lesson/prompting-and-finetuning-2023) | 沿2023三支主講和完整直播，拆開任務、提示、參數更新及資料條件 | 39／33 |
| [2022 HW9：CNN、LIME 與 BERT 解釋](index.html#/lesson/explainable-ai-workshop) | 接上2022原始程式與報告，逐步看輸入改動怎麼改變解釋圖 | 65／72 |
| [2022 HW11：照片到塗鴉](index.html#/lesson/domain-adaptation-feature-report-2022) | 讀特徵分布、t-SNE及域對齊報告，跟著實際圖表比較模型 | 26／16 |
| [2022 HW12：baseline 與 MuZero](index.html#/lesson/reinforcement-learning-report-2022) | 手算return、advantage與搜尋分布，沿h/g/f追一次MuZero更新 | 24／16 |
| [2022 HW13：十萬參數怎麼分配](index.html#/lesson/network-compression-workshop-2022) | 跑蒸餾、剪枝與驗證，對照參數、MACs、mask及實際準確率 | 35／26 |
| [2022 HW14：旋轉MNIST與MAS](index.html#/lesson/rotated-mnist-mas-workshop-2023) | 接上2022任務順序、原始Notebook與報告，追舊任務能力如何保留 | 52／76 |
| [AACL：預訓練到底學到了什麼](index.html#/lesson/pretrained-language-models-analysis-aacl2022) | 從probe控制組、d90、跨領域與人工資料實驗，判讀預訓練的效果 | 34／32 |
| [AACL：句子對比學習](index.html#/lesson/pretrained-contrastive-learning-aacl2022) | 算InfoNCE、溫度與梯度，再走到SimCSE、DiffCSE、PromptBERT、RankEncoder | 40／32 |
| [AACL：Adapter、LoRA、Prefix與Soft Prompt](index.html#/lesson/parameter-efficient-finetuning-aacl2022) | 算更新矩陣、第一步梯度、attention分母與四種方法的參數量 | 28／28 |
| [AACL：少量標註怎麼用](index.html#/lesson/few-shot-prompting-aacl2022) | 算資料預算、verbalizer、原型與教師soft labels，再串起PET、STraTA、T0 | 42／32 |
| [元學習：讓下一個任務學得更快](index.html#/lesson/meta-learning) | 接上英文版 MAML，逐項算 Hessian、內層更新與外層梯度 | 28／26 |
| [Meta Learning 在語音上怎麼用](index.html#/lesson/meta-learning-speech-2021) | 從語音辨識、說話者與聲音分離追到任務切分、CTC 與 PIT | 31／30 |
| [四種影像生成方法怎麼分工](index.html#/lesson/image-generation-model-families-2023) | 以同一組小例子算 autoregressive、VAE、flow 與 GAN，接上完整直播問答 | 39／36 |
| [機器翻譯與 HW5 直播](index.html#/lesson/machine-translation-workshop) | 接上 2023 現場訓練和翻譯問題，追句對、批次、loss 與解碼 | 74／90 |
| [Diffusion 直播中的幾個難點](index.html#/lesson/diffusion-live-questions-2023) | 重算邊際分布、跨時間關係與跳步噪聲，對照現場圖解 | 34／30 |
| [稀疏獎勵：怎樣走才有回饋](index.html#/lesson/sparse-reward-shaping) | 接上完整中文版，把活著、移動、靠近目標的 reward 逐項相加 | 30／22 |
| [生成順序：逐步填寫與一次生成](index.html#/lesson/generation-strategies-2024) | 接上 2023 AR/NAR、語音 token 與 AudioLDM，算序列長度和儲存量 | 37／56 |
| [模型何時該叫工具](index.html#/lesson/tool-use-webgpt-toolformer-2023) | 沿 New Bing、WebGPT、Toolformer 追工具資料、結果篩選與 loss | 40／36 |
| [圖神經網路的助教補充](index.html#/lesson/graph-neural-network-ta) | 從鄰接矩陣算 GCN、GAT、GraphSAGE，再看平滑、任務與圖的建法 | 59／55 |
| [把優化器拆開：步長、記憶與參數衰減](index.html#/lesson/optimization-ta-workshop-2020) | 重算 Adam、RAdam、AdaBound、Lookahead、SWA 與學習率排程 | 42／36 |
| [學習的三個決定：模型、loss 與更新](index.html#/lesson/learning-three-decisions-2023) | 用同一組參數追三個決定，算相似度、梯度與學習率 | 30／38 |
| [神經網路如何從輸入走到答案](index.html#/lesson/neural-network-modeling) | 接上2016與2021英文版，手算分類、反向更新，追參數排列錯位後仍下降的loss | 44／50 |
| [梯度下降的幾何：坡度、曲率與特徵縮放](index.html#/lesson/gradient-descent-geometry-2016) | 用AOE與Minecraft讀懂局部坡度、交叉項、有限步長和特徵縮放 | 44／50 |
| [音素分類與 3/3 現場作業說明](index.html#/lesson/phoneme-classification-workshop) | 接上 2023 直播七個位置，從特徵、資料切分追到訓練與提交 | 55／63 |
| [把作業跑完，也把成果帶走：Colab、Kaggle 與 JudgeBoi](index.html#/lesson/course-tools-workshop) | 2018 Windows起步、Colab環境與成果保存 | 69／94 |
| [跟讀2022機器學習：十五份作業的地圖](index.html#/lesson/ml2022-course-guide) | 對照輸入、輸出與訓練訊號，重算背景線索、遺忘與public/private分數 | 28／32 |
| [從點雲到分類：Gaussian、共享covariance與sigmoid](index.html#/lesson/generative-classification-2016) | 由八點資料算MLE、QDA/LDA與prior，再用真實寶可夢CSV比較五種模型 | 42／44 |
| [同一個sigmoid，為什麼會得到不同答案？](index.html#/lesson/logistic-generative-discriminative-2016) | 重算13點Naive Bayes與conditional訓練，再追XOR表示、九參數梯度與一次更新 | 34／36 |
| [把問題變成模型：從一次更新到逐日預測](index.html#/lesson/ml-problem) | 跟75筆原始Pokémon資料算物種回歸、ridge與測試誤差的來源 | 48／67 |
| [AdaGrad、RMSprop與Adam：每一步縮放了什麼](index.html#/lesson/adaptive-optimizers) | 對照原片歷史平均、初始化、bias correction與warmup的數字 | 21／14 |
| [模型學不好時，先查哪裡？英文版增補](index.html#/lesson/training-diagnosis) | 依完整時間對照讀訓練診斷，區分分類錯誤率與loss並追交叉驗證的九次訓練 | 18／12 |

2016 結構化學習可照「[SVM](index.html#/lesson/support-vector-machines-2016) → [結構化預測](index.html#/lesson/structured-prediction-2016) → [Structured Perceptron](index.html#/lesson/structured-perceptron-2016) → [Structured SVM](index.html#/lesson/structured-svm-2016)」讀。從單一分類一路走到整串標籤，會沿用同一個問題：怎麼評分、怎麼找答案，猜錯時又該更新哪裡。

這兩批共新增七篇講義，補強 Attention 基礎、Attention 應用與 RNN 三篇；新增214節、265題，正文採用240張原片關鍵幀、6張官方投影片圖與11張實算圖。九份Notebook的86個程式格均已執行並保存輸出，可從各篇的跟做入口開啟。

AACL完整錄影拆成四篇，共144節、124題、131張原片幀，另有7張實算圖與3張官方PDF補充圖。從2023課表3/10的補充入口可以找到四篇、完整錄影與261頁投影片。三本跟做Notebook已保存實際執行輸出，第一篇另附八組可直接重算的程式例子。

2023 HW3 的影像裁切示範已改接當天直播的實際畫面；提示篇與HW3之間保留對應閱讀連結。

## 2022 作業講義

HW1～HW15都已完成來源對讀與圖文整理，從課表或下表進入即可。

| 作業 | 講義 |
|---|---|
| HW1 Regression | [回歸：驗證切分與完整訓練](index.html#/lesson/regression-workshop) |
| HW2 Classification | [音素分類：特徵、時間窗與資料批次](index.html#/lesson/phoneme-classification-workshop) |
| HW3 CNN | [影像分類：增強、模型與訓練](index.html#/lesson/image-classification-workshop) |
| HW4 Self-attention | [說話者辨識：聲音序列與分類頭](index.html#/lesson/speaker-identification-workshop) |
| HW5 Transformer | [機器翻譯：句對、訓練與生成](index.html#/lesson/machine-translation-workshop) |
| HW6 GAN | [從噪聲生成人臉](index.html#/lesson/gan-workshop) |
| HW7 BERT | [BERT與Whole Word Masking實驗](index.html#/lesson/bert-pretrained-model-comparison-workshop-2022) |
| HW8 Autoencoder | [VAE損失、取樣與異常排序](index.html#/lesson/vae-loss-and-sampling-workshop-2022) |
| HW9 Explainable AI | [把CNN、LIME與BERT解釋圖讀成一次實驗](index.html#/lesson/explainable-ai-workshop) |
| HW10 Attack | [攻擊轉移與JPEG防禦](index.html#/lesson/transfer-and-jpeg-attack-workshop-2022) |
| HW11 Adaptation | [照片到塗鴉的特徵報告](index.html#/lesson/domain-adaptation-feature-report-2022) |
| HW12 RL | [登月器baseline報告與MuZero](index.html#/lesson/reinforcement-learning-report-2022) |
| HW13 Compression | [蒸餾、剪枝與完整實作](index.html#/lesson/network-compression-workshop-2022) |
| HW14 Life-long | [旋轉MNIST與MAS](index.html#/lesson/rotated-mnist-mas-workshop-2023) |
| HW15 Meta Learning | [少樣本任務、MAML與ANIL](index.html#/lesson/meta-learning-workshop) |

## 先前完成的講義

| 講義 | 讀完可以跟著做什麼 | 節／題 |
|---|---|---:|
| [2022 HW8：VAE 的 mean、sum 與異常分數](index.html#/lesson/vae-loss-and-sampling-workshop-2022) | 改 KL 的加總方式、固定或重抽潛在變數，追重建分數與排序怎麼變 | 37／52 |
| [大模型＋大資料](index.html#/lesson/large-model-data-2023) | 計算得分門檻、重複資料的讀取比例、固定運算預算，以及直播中的實體與關係評分 | 58／84 |
| [kNN-LM：用記憶改變下一個 token](index.html#/lesson/knn-language-model-2023) | 從鄰居距離算到機率混合，重跑 frozen-Qwen 的 12 題調參與 12 題測試 | 38／54 |
| [低資源訓練聊天模型](index.html#/lesson/instruction-distillation-2023) | 追老師資料、response-only loss、GPU-hours 與多數決，對照 Alpaca、Vicuna、Dolly | 17／12 |
| [自我反思、ReAct 與 Reflexion](index.html#/lesson/self-reflection-agents-2023) | 檢查雞鴨兔方程式，把工具觀察與跨次記憶接回下一步 | 23／13 |
| [AI 村民怎麼過一天](index.html#/lesson/generative-agents-village-2023) | 重算三筆記憶的排序，追邀請如何經過反思與改計畫，走到共同出席 | 21／16 |
| [2022 HW10：攻擊轉移與 JPEG 防禦](index.html#/lesson/transfer-and-jpeg-attack-workshop-2022) | 跑 200 張圖的 FGSM／I-FGSM，對照 10 步、20 步、PNG 保存、跨模型結果與 JPEG | 34／34 |
| [Colab、Kaggle 與作業成果保存](index.html#/lesson/course-tools-workshop) | 新增三月直播的程式引用、檔案保存、壓縮方式與執行入口 | 69／94 |

HW10 在「訓練與調整小模型」接在 2021 對抗作業之後，下一篇是 2023 的動量、輸入變換與集成；「機器學習基礎」也能直接讀到這篇。

## 2023 課程與作業增補

| 內容 | 講義 | 節／題 |
|---|---|---:|
| HW1 | [五日與三日回歸：id、尾批權重與驗證切分](index.html#/lesson/regression-workshop) | 69／82 |
| HW2 | [音素分類：拼接時間窗、尾批與實際特徵](index.html#/lesson/phoneme-classification-workshop) | 55／63 |
| HW2 補充 | [分類 loss：Cross-entropy、標籤與計算圖](index.html#/lesson/ml-problem) | 33／35 |
| HW2 環境 | [Colab 與 Kaggle：資料、執行與輸出](index.html#/lesson/course-tools-workshop) | 69／94 |
| HW3 | [兩份報告：影像增強與 CNN 特徵地圖](index.html#/lesson/image-representation-workshop-2023) | 40／64 |
| HW3 先備 | [把鄰居放回身邊：LLE、Laplacian Eigenmaps 與 t-SNE](index.html#/lesson/neighbor-embedding) | 44／64 |
| HW4 | [同一批聲音：年份切分、分類頭與完整訓練](index.html#/lesson/speaker-identification-workshop) | 46／54 |
| HW5 | [英中翻譯：真實句對、暖身排程與生成結果](index.html#/lesson/machine-translation-workshop) | 74／90 |
| HW6 | [從噪聲生成人臉：擴散模型的訓練與取樣](index.html#/lesson/diffusion-image-generation-workshop) | 34／42 |
| HW7 | [BERT 問答與提示實驗：答案視窗、梯度累積與逐題輸出](index.html#/lesson/bert-question-answering-workshop) | 57／72 |
| HW8 | [人臉異常排序與三維編碼：ROC、門檻、改碼與生成](index.html#/lesson/face-anomaly-latent-workshop-2023) | 54／72 |
| HW9 | [把解釋圖讀成一次實驗：CNN、LIME 與 BERT](index.html#/lesson/explainable-ai-workshop) | 65／72 |
| HW10 | [讓攻擊跨過模型：動量、輸入變換、集成與 JPEG](index.html#/lesson/momentum-diversity-attack-workshop-2023) | 46／64 |
| HW10 NLP 先備（2022） | [換一個字，模型就改判？文字攻擊的搜尋、語意與實跑](index.html#/lesson/nlp-adversarial-attacks-2022) | 54／84 |
| HW11 | [照片到塗鴉的三階段報告：特徵、t-SNE 與域對齊](index.html#/lesson/domain-adaptation-feature-report-2023) | 42／64 |
| HW12 | [LunarLander：從每一步獎勵到整局回報與基線](index.html#/lesson/reinforcement-learning-workshop) | 55／48 |
| HW12 先備 | [Actor-Critic：估值、分支與實際看過多少資料](index.html#/lesson/actor-critic) | 30／20 |
| HW12 先備 | [模仿學習：共用容量、迷宮價值與示範資料](index.html#/lesson/imitation-learning) | 35／28 |
| HW13 | [蒸餾與剪枝：參數、運算量與真正縮小的網路](index.html#/lesson/pruning-distillation-workshop-2023) | 64／75 |
| HW14 | [旋轉 MNIST 與 MAS：五個任務如何留下舊能力](index.html#/lesson/rotated-mnist-mas-workshop-2023) | 52／76 |
| HW14 先備 | [終身學習問答：訓練順序、資料衝突與遺忘](index.html#/lesson/continual-learning-qa-2021) | 39／64 |
| HW15 | [兩張實驗圖：任務池、多步 MAML 與 3,200 個預測](index.html#/lesson/meta-learning-report-workshop-2023) | 42／64 |
| 用 AI 解釋 AI | [從神經元描述到模擬分數與反例](index.html#/lesson/llm-neuron-explanations-2023) | 46／64 |
| 規劃與執行 | [Re3、動作轉譯、模型串接與網頁操作](index.html#/lesson/llm-planning-execution-2023) | 51／72 |
| FrugalGPT | [模型級聯：逐題決定何時停止、成本怎麼算](index.html#/lesson/frugalgpt-cascade-2023) | 42／64 |

## 2024 生成式 AI 作業講義

| 作業 | 講義 | 節／題 |
|---|---|---:|
| HW1 | [四十題生成式 AI 體驗：從直覺判斷到格式實驗](index.html#/lesson/ai-generated-media-workshop-2024) | 42／40 |
| HW2 | [AI 作文怎麼改到有內容：從兩篇作業到評分與重試](index.html#/lesson/ai-essay-writing-workshop-2024) | 43／60 |
| HW3 | [把聊天模型接成自己的工具：API、對話記憶、匯出與評分](index.html#/lesson/genai2024-hw3-api-apps) | 50／64 |
| HW4 | [AI 催眠大師：把數學提示、兩階段作答與三次計分跑清楚](index.html#/lesson/ai-hypnosis-workshop-2024) | 44／64 |
| HW5 | [讓模型接唐詩：從一筆資料到真正的微調結果](index.html#/lesson/tang-poem-finetuning-2024) | 52／60 |
| HW6 | [把模型教成支持派或反對派：DPO 從一對答案到四組實驗](index.html#/lesson/human-preference-dpo-workshop-2024) | 50／60 |
| HW7 | [模型為什麼寫出這個字：翻譯歸因、Attention 與自我解釋](index.html#/lesson/token-attribution-workshop-2024) | 46／64 |
| HW8 | [安全分數怎麼來：從 TOXIGEN 續寫走到 BBQ 選項評測](index.html#/lesson/genai2024-hw8-safety-lab) | 52／64 |
| HW9 | [把演講整理成摘要：從 Whisper 逐字稿追到最後一段文字](index.html#/lesson/lecture-summary-workshop-2024) | 44／64 |
| HW10 | [讓模型記住一個人：LoRA、換衣服與三種評分](index.html#/lesson/face-personalization-workshop-2024) | 52／64 |

## 2025 秋季作業講義

2025 秋季官方課表的 23 項公開教材已完成對讀，包括十講主線、直播、Extra、十份作業、兩份操作指南與 Bonus。

[課程導覽與十講地圖](index.html#/lesson/genai-ml2025-course-guide)整理了學習順序、原始課表、十份作業與對應閱讀入口。

[官方課程與作業目錄](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)。

| 作業 | 講義 | 節／題 |
|---|---|---:|
| Guide | [Colab、Kaggle 與秋季 JudgeBoi](index.html#/lesson/course-tools-workshop) | 69／94 |
| Guide | [PyTorch 訓練迴圈](index.html#/lesson/pytorch-training-loop) | 31／36 |
| HW1 | [Token、抽樣與對話](index.html#/lesson/genai-fundamentals-2025-workshop) | 26／28 |
| HW2 | [檢索、RRF 與完整 RAG prompt](index.html#/lesson/rag-workshop) | 27／30 |
| HW3 | [Logit Lens、Function Vector 與 Patchscopes](index.html#/lesson/generative-model-interpretability-workshop) | 28／40 |
| HW4 | [惡意指令防禦](index.html#/lesson/malicious-instruction-defense-workshop) | 29／32 |
| HW5 | [Steam 回歸與特徵比較](index.html#/lesson/steam-regression-workshop) | 35／40 |
| HW6 | [MyGO 角色分類與錯誤分析](index.html#/lesson/mygo-image-classification-workshop) | 34／51 |
| HW7 | [LLM 微調](index.html#/lesson/finetuning-workshop) | 35／26 |
| HW8 | [資料截斷、LoRA 與遺忘](index.html#/lesson/finetuning-forgetting-2025-workshop) | 35／41 |
| HW9 | [Diffusion 客製化與指令遵循](index.html#/lesson/diffusion-customization-workshop) | 42／46 |
| HW10 | [Mimi 語音換層、重建與 CSM](index.html#/lesson/speech-generation-workshop) | 35／40 |
| Bonus | [NVIDIA DLI 選課與完課證明](index.html#/lesson/nvidia-dli-self-paced) | 15／12 |

## 2025 春季作業講義

[官方課程與作業目錄](https://speech.ee.ntu.edu.tw/~hylee/ml/2025-spring.php)。

| 作業 | 講義 | 節／題 |
|---|---|---:|
| HW1 | [RAG：問題截斷、搜尋、網頁整理與完整上下文](index.html#/lesson/spring-rag-agents-workshop) | 36／42 |
| HW2 | [AI Agent2：資料、驗證分數、搜尋節點與提交檔](index.html#/lesson/tabular-agent-workshop-2025) | 47／60 |
| HW3 | [Gemma 觀察：模板、抽樣、attention、快取與 SAE](index.html#/lesson/gemma-observation-workshop-2025) | 53／74 |
| HW4 | [Transformer：240格前綴、官方50輪曲線與Qwen2實作](index.html#/lesson/training-transformer-workshop) | 33／32 |
| HW5 | [100 筆資料微調：選樣、mask、訓練順序與生成](index.html#/lesson/data-selection-finetuning-2025) | 43／58 |
| HW6 | [數學微調與遺忘：7,473 題、動態長度、訓練與 504 次回答](index.html#/lesson/spring-finetuning-forgetting-2025) | 38／52 |
| HW7 | [RLHF：偏好、DPO、獎勵、長度與選答](index.html#/lesson/rlhf-ghibli-2025-spring-workshop) | 37／50 |
| HW8 | [模型編輯：ROME、MEMIT、FT位置與失敗結果](index.html#/lesson/model-editing-workshop) | 31／29 |
| HW9 | [LoRA 合併：低秩增量、SVD、TIES、DARE 與推論](index.html#/lesson/lora-merging-workshop-2025) | 37／52 |
| HW10 | [六物件生成：BLIP、Custom Diffusion、分數與實際成本](index.html#/lesson/diffusion-six-objects-workshop-2025) | 40／60 |
| Bonus | [卑南語翻譯：評分、檢索、文法與對齊](index.html#/lesson/puyuma-low-resource-translation-2025) | 44／64 |

## 2026 作業講義

[官方課程與作業目錄](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)。以下各篇都附原片時間、例子、實作結果與題目解析。

| 作業 | 講義 | 節／題 |
|---|---|---:|
| HW1 | [Tag Guardian：規則、攻防、評分與原始介面](index.html#/lesson/tag-guardian-workshop) | 23／24 |
| HW2 | [AI 工程師：資料、搜尋樹、實驗紀錄與評估修正](index.html#/lesson/ai-engineer-agent-workshop) | 13／8 |
| HW3 | [推論加速：推測解碼、FlashAttention、快取與量化](index.html#/lesson/fast-inference-workshop) | 11／8 |
| HW4 | [Transformer：逐像素生成、注意力遮罩與實際訓練](index.html#/lesson/training-transformer-workshop) | 33／32 |
| HW5 | [微調與遺忘：資料整理、LoRA、loss mask與舊能力評估](index.html#/lesson/finetuning-forgetting-workshop) | 32／24 |
| HW6 | [模型編輯：ROME、MEND、MEMIT、WISE與原始評分程式](index.html#/lesson/model-editing-workshop) | 31／29 |
| HW7 | [模型合併：Linear、SLERP、TIES、DARE、SCE與LS-Merge](index.html#/lesson/model-merging-workshop) | 34／36 |
| HW8 | [推理時計算：抽樣、投票、加權、DeepConf與成本](index.html#/lesson/test-time-scaling-workshop) | 31／30 |
| HW9 | [Flow／MeanFlow：速度場、JVP、訓練與步數比較](index.html#/lesson/flow-matching-workshop) | 36／33 |
| HW10 | [語音語言模型：Mimi、RVQ、語音生成與情緒表示](index.html#/lesson/spoken-language-model-workshop) | 26／16 |
| Bonus | [Teaching Monster：教學規劃、API、旁白、字幕與教材生成](index.html#/lesson/teaching-monster-workshop) | 31／30 |

## 最近補完的講義

| 講義 | 可以跟著算到哪裡 |
|---|---|
| [2025 春生成式 AI 導論](index.html#/lesson/genai-breakthroughs-2025-spring) | 提示、學習、推理與工具，從原始案例接到實算；54節、72題 |
| [2024 HW1：辨認 AI 生成內容](index.html#/lesson/ai-generated-media-workshop-2024) | 40份文字、音訊與影像題目，混淆矩陣、基準線及實際頻譜；42節、40題 |
| [模型評估與人類偏好](index.html#/lesson/llm-evaluation-pitfalls-2025) | 題目變體、ARC與Arena風格控制，重跑官方偏好擬合；42節、60題 |
| [GPT-4o 語音對話](index.html#/lesson/gpt4o-speech-dialogue-2024) | 語音單元、CRA、雙聲道訓練與接話時機；44節、73題 |
| [2024 圖片與影片生成](index.html#/lesson/image-video-generation-2024) | 空間／時間 attention、壓縮與 Imagen Video；40 節、60 題 |
| [四種生成方法、Genie 與 GAIA-1](index.html#/lesson/generative-world-models-2024) | 動作碼本、ΔPSNR、610 個位置與 26→101 格；47 節、64 題 |
| [影片 Diffusion 綜述](index.html#/lesson/video-diffusion-temporal-2024) | 時間條件、注意力與重疊片段的加權合併；38 節、60 題 |
| [讓語言模型看圖](index.html#/lesson/vision-language-understanding-2024) | 固定小 Llama 訓練投影、Q-Former、VQA、Winoground 與 POPE；47 節、68 題 |
| [2025 春 Bonus 卑南語翻譯](index.html#/lesson/puyuma-low-resource-translation-2025) | BLEU／chrF、詞條檢索、文法資料與 CSV 對齊；44 節、64 題 |
| [2025 春 HW6 微調與遺忘](index.html#/lesson/spring-finetuning-forgetting-2025) | 動態 padding、TRL 更新批次、LoRA 參數與 optimizer；38 節、52 題 |
| [2025 春 HW9 LoRA 合併](index.html#/lesson/lora-merging-workshop-2025) | 合併增量、因子交叉項、秩與 SVD；37 節、52 題 |
| [2025 春 HW10 六物件生成](index.html#/lesson/diffusion-six-objects-workshop-2025) | 尾批次、雙門檻、16 個視覺向量與 PNDM 呼叫成本；40 節、60 題 |
| [2024 推測解碼補充](index.html#/lesson/speculative-decoding-reference-2024) | 驗證接受率、草稿成本、LLMA 與來源比對；30 節、48 題 |
| [2025春 HW3 Gemma觀察](index.html#/lesson/gemma-observation-workshop-2025) | 逐對Self-BLEU、padding平均、HybridCache欄位、hidden-state與SAE索引；53節、74題 |
| [2025春 HW5 100筆資料微調](index.html#/lesson/data-selection-finetuning-2025) | 52,002筆資料選樣、原版mask與抽樣、SGD順序和Long Is More；43節、58題 |
| [2024 生成策略](index.html#/lesson/generation-strategies-2024) | 聯合分布、共享隨機狀態、影像/音訊碼率、有限平行容量；32節、48題 |
| [SpecInfer 多路草稿](index.html#/lesson/specinfer-token-trees-2024) | 11節點樹、祖先遮罩、深度位置、MSS完整枚舉與KV成本；44節、60題 |
| [語言模型的偏見怎麼量](index.html#/lesson/llm-bias-measurement-2023) | LPBS、StereoSet、毒性分母、子群差距、INLP與DExperts順序；41節、58題 |
| [2025春 HW4 Transformer](index.html#/lesson/training-transformer-workshop) | 原50輪loss與補圖分數、Qwen2真實更新、K/V共用與160格生成；33節、32題 |
| [2025春 HW8 模型編輯](index.html#/lesson/model-editing-workshop) | 原FT如何共用一個輸出位置、多token梯度、單筆與80筆編輯；31節、29題 |
| [模型能力怎麼測](index.html#/lesson/llm-capability-tests-2024) | 題目與提示、推理成本、排行榜、pass@k、污染與原始分母；42節、58題 |
| [2025春 HW1 RAG](index.html#/lesson/spring-rag-agents-workshop) | 90筆問題、實際網頁篩選、三角色流程與8192-token預算；36節、42題 |
| [2025春 HW2 AI Agent2](index.html#/lesson/tabular-agent-workshop-2025) | CSV、OLS／Ridge實算、節點評分與最佳程式/提交檔對照；47節、60題 |
| [2025春 HW7 RLHF](index.html#/lesson/rlhf-ghibli-2025-spring-workshop) | Trainer實際步數、DPO手算、reward曲線與best-of-N反轉；37節、50題 |
| [AI Agent 規劃與搜尋](index.html#/lesson/agent-planning-2025) | 積木狀態、旅行預算、PlanBench、搜尋樹與世界模型；50節、62題 |
| [AI 回答中的事實、偏見與文字來源](index.html#/lesson/llm-facts-bias-detection-2024) | 事實查核、偏見、文字偵測與原論文數值；37節、52題 |
| [越獄、資料重建與提示注入](index.html#/lesson/llm-prompt-hacking-2024) | ASCII逐字解碼、分數讀取、連續片段與成功率分母；30節、40題 |
| [解剖語言模型](index.html#/lesson/llm-anatomy-workshop) | hidden state、Logit Lens、SAE、Function Vector 與 Patchscopes；57節、74題 |
| [機器學習的完整流程](index.html#/lesson/ml-course-duration-2025) | 模型、損失、梯度、驗證切分與從四筆資料追參數更新；39節、43題 |
| [大型語言模型的學習歷程](index.html#/lesson/llm-learning-journey-2025) | 預訓練、SFT、資料挑選、偏好學習與策略梯度；41節、46題 |
| [通用模型與終身學習](index.html#/lesson/foundation-lifelong-learning-2025) | 遺忘、回放、參數隔離、LoRA、任務定義與直播問答；51節、46題 |
| [神經網路怎麼學會分類](index.html#/lesson/training-neural-networks-2025) | 梯度、激活、正規化、Adagrad 與訓練資料如何改變 loss；44節、50題 |
| [從寶可夢看學習理論](index.html#/lesson/pokemon-learning-theory) | 八筆母體、抽樣、訓練／測試誤差與模型選擇；32節、40題 |
| [AI 腦科學](index.html#/lesson/ai-brain-science-2025) | 方向介入、SAE、特徵與神經元、Function Vector 的實際矩陣；56節、60題 |
| [語音與影像的自監督學習](index.html#/lesson/self-supervised-speech-image-2022) | wav2vec 2.0、HuBERT、InfoNCE、影像對比與真實數值例；41節、48題 |
| [Self-attention完整算例](index.html#/lesson/attention-basics) | QKV、多頭與mask、56參數實訓查表、完整反向梯度與錯誤分析；37節、42題 |
| [Diffusion基礎與實訓](index.html#/lesson/diffusion-basics) | 固定batch手算、兩組6000步MLP、七組配對生成與局部收縮；32節、36題 |
| [連續token生成頭](index.html#/lesson/continuous-token-generation) | Point/Flow真實訓練、外內層trace、快取與MAR/NextStep/FlowAR/Fluid；34節、49題 |
| [Diffusion取樣](index.html#/lesson/diffusion-sampling) | DDIM角度收縮、24組配對取樣、masked posterior與實訓條件補格；36節、36題 |
| [MLA逐步快取](index.html#/lesson/latent-attention) | 真實cache陣列、矩陣吸收、RoPE位置、分塊遮罩與容量算量；33節、38題 |
| [影像逐格與逐尺度生成](index.html#/lesson/autoregressive-image-generation) | 兩個Transformer實訓、逐碼與遮罩trace、VAR殘差和影片級聯；33節、44題 |
| [Diffusion後驗與噪聲目標](index.html#/lesson/diffusion-posterior) | Gaussian後驗、KL、加權MSE、共享及分時SGD與生成變異；33節、36題 |
| [影像token與碼本](index.html#/lesson/visual-tokenization) | 真實digits VQ、逐碼解碼、ST梯度、RVQ、EMA與重建品質；31節、42題 |
| [PyTorch：把一輪訓練跑清楚](index.html#/lesson/pytorch-training-loop) | 親算zero_grad放置位置、第一步更新與兩個官方網路的參數數目 | 37／48 |
| [元學習應用](index.html#/lesson/meta-learning-applications) | 教師試教與還原、跨語言圖、MetaMix、可學更新與元遺忘；31節、42題 |
| [Attention跨領域應用](index.html#/lesson/attention-applications) | 98幀語音、patch位置真實訓練、三head卷積與圖上兩跳；28節、32題 |
| [Diffusion訓練目標](index.html#/lesson/diffusion-objective) | 固定q反例、完整E/M、取樣梯度、二元擴散實際訓練與生成；29節、35題 |
| [研究型Agent](index.html#/lesson/agent-research) | 四格二十組真實訓練、逐筆錯誤、BPB與研究提案追蹤；30節、38題 |
| [行列式：面積、體積與矩陣的可逆性](index.html#/lesson/determinants) | 從面積、餘因子與列運算到 Cramer 法則；附 2018／2019 教材頁碼對照 | 18／26 |
| [正交投影](index.html#/lesson/orthogonal-projection) | 四維分解、換基底、QR、斜投影、仿射與加權回歸；26節、30題 |
| [模型合併](index.html#/lesson/model-merging) | 三域真實訓練、TIES逐格、DARE精確期望與排列反例；25節、30題 |
| [模型編輯](index.html#/lesson/model-editing) | ROME推導、連續編輯、共同限制、MEND與真實編輯器訓練；26節、32題 |
| [多代理互動](index.html#/lesson/agent-collaboration) | 真實分類協作、MacNet交接、劇本殺與社群統計判讀；28節、36題 |
| [PCA與線性自編碼器](index.html#/lesson/pca) | 中心化、SVD、變異與分類線索、真實線性AE訓練；28節、30題 |
| [矩陣分解與補值](index.html#/lesson/matrix-factorization) | 遮罩梯度、非唯一補值、NMF部件與完整CPU訓練；26節、32題 |
| [對稱矩陣與二次型](index.html#/lesson/symmetric-quadratic-forms) | 譜定理、平方根、白化、ridge、Hessian與曲率；17節、22題 |
| [SVD與低秩近似](index.html#/lesson/svd-low-rank) | 四子空間、最優性證明、偽逆、影像選秩與浮點精度；23節、30題 |
| [半監督學習與EM](index.html#/lesson/semi-supervised) | 後驗機率、共享共變異、四點EM手算與兩種標記世界；20節、22題 |
| [Pseudo-label與熵](index.html#/lesson/pseudo-labeling) | 硬標籤／固定軟標籤／熵的梯度、信心錯誤與CPU訓練；20節、24題 |
| [圖上的標籤傳播](index.html#/lesson/graph-label-propagation) | Laplacian、調和解、孤立分量、稀疏／密集圖與收斂差異；24節、26題 |
| [特徵值與特徵向量：矩陣裡哪些方向會留下來？](index.html#/lesson/eigenvalues) | 從幾何方向、零空間與行列式找倍率，接相似變換、重根與完整算例 | 21／26 |
| [對角化：換一組座標，讓矩陣只剩各軸縮放](index.html#/lesson/diagonalization) | 換座標、斜交基底、矩陣次方與Markov收斂速率、2019原片逐步推導；23節、28題 |
| [長任務的情境與記憶](index.html#/lesson/context-memory) | 五種歷史處理、完整prompt、實際token預算與七篇原論文；30節、36題 |
| [AI Agent工具迴圈](index.html#/lesson/agent-tool-loop) | 完整工具訊息、訂單錯稿與修正、三種停止結果和互動程式修法；22節、26題 |
| [2025秋 HW2 RAG](index.html#/lesson/rag-workshop) | BM25、E5、RRF、六題真實檢索、完整prompt與Gemma接法；27節、30題 |
| [終身學習機制](index.html#/lesson/continual-learning-mechanisms) | EWC、SI、回放、參數隔離、五組CPU訓練與跨任務成績；29節、30題 |
| [多GPU訓練](index.html#/lesson/multi-gpu-training) | 兩程序Gloo、梯度平均、TP／PP、ZeRO狀態與原始估算程式；32節、34題 |
| [FlashAttention](index.html#/lesson/flash-attention) | 分塊、線上softmax、前後向、IO量與真實測速；35節、30題 |
| [Linear Attention與Mamba](index.html#/lesson/linear-attention-mamba) | 遞迴狀態、SSM離散化、選擇機制、掃描與數值實作；42節、42題 |
| [2025秋 HW4惡意指令防禦](index.html#/lesson/malicious-instruction-defense-workshop) | 攻擊字串、token預算、評分介面與實際算例；29節、32題 |
| [語音模型演進](index.html#/lesson/speech-model-evolution) | AudioWord2Vec、切段、未配對ASR、Mockingjay／APC與SUPERB；37節、38題 |
| [2022 HW2音素分類](index.html#/lesson/phoneme-classification-workshop) | 特徵、視窗、標籤、梯度與真實CPU訓練；33節、27題 |
| [2022 HW3影像分類](index.html#/lesson/image-classification-workshop) | Food-11資料、增強、CNN、驗證與錯誤分析；31節、29題 |
| [2023 HW4說話者辨識](index.html#/lesson/speaker-identification-workshop) | 年份切分、遮罩、128／64幀成對訓練、選模與全句推論；46節、54題 |
| [2021–2023 HW5機器翻譯](index.html#/lesson/machine-translation-workshop) | 句對、詞表、位置編碼、梯度、600步成對訓練與完整譯文；74節、88題 |
| [2022 HW6 GAN動漫人臉](index.html#/lesson/gan-workshop) | BCE／WGAN／GP四組訓練、BN、detach與1000張JPG輸出；42節、33題 |
| [2022 HW7 預訓練模型比較](index.html#/lesson/bert-pretrained-model-comparison-workshop-2022) | BERT base／WWM-ext、答案座標、原始分數、合法區間與長度變體；34節、53題 |

## 互動練習

| 元件 | 可以改動、觀察的內容 |
|---|---|
| 正交投影 | 改方向與向量、拖曳橘點，觀察投影、殘差與距離 |
| PCA方向 | 轉動投影軸，對照保留變異與重建誤差 |
| SVD秩 | 改保留的奇異值數量，觀察低秩重建與誤差 |
| 元學習起點 | 改共同起點、步長與曲率，比較更新後損失、完整梯度與一階近似 |
| ZeRO記憶體 | 改參數量與GPU數，算各階段每卡訓練狀態 |
| RRF | 改兩路排名、平滑常數與選入數，追合併排名 |
| Tensor形狀 | 改batch與運算，看每個軸和元素數怎麼變 |
| Attention | 改Q、V與可見位置，對照權重和輸出 |
| KV Cache | 改層數、KV heads、序列長度與型別，算容量 |
| 梯度下降 | 改學習率，觀察更新路徑 |
| 微調與遺忘 | 改舊能力權重，同時計算新、舊任務損失 |
| Agent工具循環 | 逐步追模型、工具與回傳結果 |
| 自我修正 | 比較原答案、修正決策與實際結果 |
| RoPE | 改位置與角度，觀察相對距離與內積 |
| Streaming softmax | 改分塊方式，追合併過程與輸出 |
| Rank-one編輯 | 改目標向量，看三組輸入的輸出一起變化 |
| Task vector合併 | 改任務向量權重，計算合併參數 |
| Diffusion | 改雜訊程度與預測誤差，觀察還原訊號 |
| Flow Matching | 改Euler積分步數，和精確路徑比較 |
| 語音token | 比較表示、序列長度與分塊 |
| 條件FID | 移動兩類生成結果，同時比較整體FID與按條件計算的FID |

## 筆記與閱讀進度

每篇底部可以寫筆記、標記讀完。首頁接回上次的章節與閱讀位置。

筆記與讀完標記保存在目前瀏覽器。換瀏覽器或開啟方式時，到「我的筆記」匯出JSON，再到新位置匯入。

## 內容與來源

| 主題 | 可讀講義 |
|---|---:|
| 基礎與訓練 | 56 篇 |
| 推論與架構 | 18 篇 |
| 模型訓練與調整 | 31 篇 |
| Agent與評估 | 32 篇 |
| 影像生成 | 26 篇 |
| 語音與語言 | 16 篇 |
| 深入專題 | 13 篇 |
| 數學 | 8 篇 |
| 大型語言模型 | 2 篇 |
| 訓練與資料 | 1 篇 |

來源索引收錄 24 門課程、749 支YouTube影片、75 支舊站錄影及 873 個教材網址。已核對官方首頁課程導覽、頻道Videos頁與 7 個課程播放清單；完整課表共 1,688 項。

語音篇附可直接播放的音訊，可比較原音、不同碼率的還原、語音層替換與混音。Teaching Monster 另附兩部實際生成的短片、字幕與各五頁 PDF，正文保留畫面和完整流程說明。

各篇實際閱讀範圍保留在來源抽屜及 sources/notes。逐片完成條件與剩餘內容保存在 sources/production。最後 strict build 為 2026-11-13 11:55:39 UTC，warnings=[]；統計見 [build-report.json](data/build-report.json)。本輪新增內容的兩批桌面與手機驗收已完成：[提示、壓縮與年度作業](sources/notes/root-first-batch-browser-review-20261113.json)、[AACL與HW12／HW13](sources/notes/root-aacl-hw12-hw13-browser-review-20261113.json)。

## 修改後更新網站

在專案目錄執行：

```powershell
.\.venv\Scripts\python.exe scripts\build_site.py --strict
```

內容格式見 [CONTENT_SCHEMA.md](CONTENT_SCHEMA.md)，接續工作見 [PROJECT_NOTES.md](PROJECT_NOTES.md)。

| 路徑 | 內容 |
|---|---|
| content/lessons/ | 正文、來源、題目、閱讀順序 |
| assets/frames/ | 實際原片關鍵幀 |
| assets/slides/ | 原始PDF頁圖 |
| sources/catalog.json | 跨年度課程、去重影片與教材 |
| sources/course-outline.json | 課表、作業與助教補充 |
| sources/assignment-code-links.json | 官方程式與資料入口及出處 |
| sources/pdf/、sources/text/ | PDF與逐頁文字 |
| sources/transcripts/ | 公開字幕、本機ASR與區間重讀 |
| sources/production/ | 每支影片的製作紀錄 |
| sources/notes/ | 全文閱讀、數值與原圖核對紀錄 |
| data/ | 建置後的閱讀資料、進度與檢查結果 |
| experiments/、content/examples/ | 可執行教學例子 |
| tests/ | 閱讀器與互動驗收 |

## 接續影片轉錄

新轉錄優先使用 OpenAI 音訊轉錄 API 的 `gpt-transcribe`，金鑰沿用 `C:\Users\hpisj\echoscript\.env`。現有工具按原片區間保存完整文字；先讀已有字幕，需要補轉時再指定起訖秒數：

```powershell
.\.venv\Scripts\python.exe scripts\transcribe_openai_clip.py VIDEO_ID --start 0 --end 600 --model gpt-transcribe --env-file "C:\Users\hpisj\echoscript\.env"
```

長影片按概念段落接續下一個區間，完成後通讀各段文字並對照投影片與原片畫面。`gpt-transcribe` 已在 2026-11-18 用現有 API 金鑰查到可用；此命令走 `audio.transcriptions.create`。

本機 Whisper 路線使用專案 ASR 環境。原始媒體放在 `sources/audio/VIDEO_ID.*` 或 `sources/video/VIDEO_ID.*` 的第一層，將命令中的 `VIDEO_ID` 換成影片 ID：

```powershell
.\.qa\asr-env\Scripts\python.exe scripts\transcribe_lessons.py VIDEO_ID --model medium --threads 4 --batch-size 16
```

目前預設為 medium、CUDA、float16、batch 16。RTX 4090 已實際完成直播續轉：保留原先 120 段，從 56:48 接到 2:20:20；剩餘約 83 分 32 秒用 44.7 秒辨識完。配置與各輪範圍見 [GPU 轉錄紀錄](sources/notes/stt-gpu-migration-20261113.json)。

字幕保存在 `sources/transcripts/VIDEO_ID.asr.json`。保留這份檔案與 `.qa/asr-audio/` 的暫存音訊，重新執行同一條命令就會從最後一筆 cue 的結束時間接續；完成的檔案會略過。程式每 40 段保存一次，整片處理完才標記 complete，之後通讀全文並更新 reviewed 與實際閱讀範圍。

需要補轉一小段問答時，指定原片秒數：

```powershell
.\.venv\Scripts\python.exe scripts\transcribe_openai_clip.py VIDEO_ID --start 120 --end 180 --env-file "C:\Users\hpisj\echoscript\.env"
```

金鑰由程式唯讀取用 `C:\Users\hpisj\echoscript\.env` 的 `OPENAI_API_KEY`。補段另存為 `sources/transcripts/VIDEO_ID.openai-000120-000180.json`，保留原片區間與整段文字；已保存的補段可直接接著閱讀。完整操作與路線說明見 [本輪續做交接](sources/notes/session-handoff-draft-20261113.md)。

## 執行教學例子

純Python例子：

```powershell
.\.venv\Scripts\python.exe experiments\attention_lab.py
.\.venv\Scripts\python.exe experiments\rag_retrieval_core.py
.\.venv\Scripts\python.exe experiments\reasoning_scaling_examples.py
.\.venv\Scripts\python.exe experiments\reasoning_training_examples.py
```

PM2.5作業、訓練診斷與泛化例子使用專案的NumPy環境：

```powershell
.\.venv\Scripts\python.exe experiments\least_squares_workshop.py
.\.venv\Scripts\python.exe experiments\math_generalization_examples.py
```

專案另備好含PyTorch與NumPy的執行環境：

```powershell
.\.qa\torch-env\Scripts\python.exe experiments\pytorch_training_loop.py
.\.qa\torch-env\Scripts\python.exe experiments\orthogonal_projection.py
.\.qa\torch-env\Scripts\python.exe experiments\meta_learning_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\phoneme_classification_workshop.py --threads 2
.\.qa\torch-env\Scripts\python.exe experiments\speaker_identification_workshop.py --threads 2
.\.qa\torch-env\Scripts\python.exe experiments\attention_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_transformer_seq2seq.py
.\.qa\torch-env\Scripts\python.exe experiments\machine_translation_workshop.py --threads 2 --steps 300
.\.qa\torch-env\Scripts\python.exe experiments\diffusion_objective_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_cnn_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\generation_strategy_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\flow_matching_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\bert_question_answering_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\anomaly_detection_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\normalizing_flow_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\math_gradient_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\contrastive_decoding_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\self_correction_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\explainable_ai_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\explainable_ai_ig_refinement.py
.\.qa\torch-env\Scripts\python.exe experiments\math_normalization_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_activation_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_regularization_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\adversarial_attack_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\domain_adaptation_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\self_improving_training_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\self_improving_experience_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\test_time_entropy_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_modeling_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\finetuning_forgetting_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_reinforcement_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\reinforcement_learning_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\math_actor_critic_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\network_compression_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\pretrain_alignment_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\math_reward_shaping_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\continual_learning_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\math_imitation_examples.py
.\.qa\torch-env\Scripts\python.exe experiments\meta_learning_workshop.py
.\.qa\torch-env\Scripts\python.exe experiments\catalog_cycle_consistency_step.py
.\.qa\torch-env\Scripts\python.exe experiments\math_gan_evaluation_conditional_examples.py
```

結果分別保存在data或experiments/output。各篇的程式連結也可下載閱讀。

## 以本機網址開啟

```powershell
.\.venv\Scripts\python.exe scripts\serve.py
```

開啟 [http://127.0.0.1:8795/](http://127.0.0.1:8795/)。程式執行時保留終端機；按Ctrl+C結束。


## 線性代數 HW5：2018／2021／2022

[最小平方實作：用前幾小時的空氣資料，預測下一小時 PM2.5](index.html#/lesson/least-squares-workshop)：39節、30題、35圖。2018版附[可改參數的Notebook](notebooks/20261118-la-regression2018.ipynb)與[原作業完成版](experiments/downloads/la2018-hw5-completed.zip)；2022版附[Notebook](notebooks/20261117-la-regression2022.ipynb)。

## 2026-11-18：Deep Linear、2021 HW1 與 Colab

| 講義 | 段落 | 練習 | 圖片 |
|---|---:|---:|---:|
| [把線性模型拆深之後：鞍點、平坦區與 ReLU 的局部最小值](index.html#/lesson/deep-linear-loss-landscape-2018) | 33 | 9 | 27 |
| [2021 HW1：把三天問卷資料接成一條 PyTorch 迴歸流程](index.html#/lesson/regression-covid-workshop-2021) | 32 | 26 | 44 |
| [Colab 跟做：從下載一張圖片，到看懂 PyTorch 的錯誤](index.html#/lesson/colab-notebook-workflow-2021) | 30 | 37 | 30 |

三篇合計95節、72題、101圖，包含84張原片關鍵幀。各篇附原片時間、來源材料與已執行Notebook；桌面和手機已逐頁檢查。

2021 HW1保留三組實跑結果與893筆測試預測；Colab從下載圖片、掛載Drive一路接到PyTorch文件、張量形狀與常見錯誤，19個程式格可直接執行和改值。


## 2026-11-18：Parsing、PyTorch 2021 與 HW4 英文版

這批完成 4 支影片的完整讀源與講義整合，共新增 75 節、110 題、105 張原片關鍵幀與 6 張實算圖。來源、可重跑程式、逐段覆蓋與獨立互審紀錄都已接回課程目錄。

| 講義 | 這次完成的內容 | 跟做檔案 |
|---|---|---|
| Unsupervised Parsing 2019 | 新增完整 46 節、64 題；PRPN 與 ON-LSTM 的逐步計算、句法樹、完整實驗表與原句。37 張原幀、6 張實算圖。 | [Notebook](experiments/unsupervised_parsing_2019_follow_along.ipynb) |
| PyTorch：Tensor、DataLoader、autograd／訓練迴圈 | 兩篇新增 19 節、28 題、51 張 2021 原幀；涵蓋兩片、61 頁 PDF、37 格官方 Notebook。另用 385 參數模型跑完 65／19／11 筆資料、80 輪訓練與模型載回。 | [Notebook](notebooks/pytorch-tutorial-2021.ipynb)、[程式](experiments/pytorch_tutorial_2021.py)、[結果](experiments/output/pytorch-tutorial-2021/results.json) |
| HW4：600 人語者分類 | 英文版新增 10 節、18 題、17 張原幀；兩筆真實 Mel 的裁切、padding、換軸、CE 梯度、mean+std、六步更新與完整句推論 CSV。 | [Notebook](notebooks/speaker-hw4-english-2021.ipynb)、[程式](experiments/speaker_hw4_english_2021.py)、[結果](experiments/output/speaker-hw4-english-2021/results.json) |

三份新跟做本合計 49 個程式格已實際執行。互審另改參數重跑，對照梯度、分批平均、模型參數與保存／載入結果。四個閱讀頁都經過桌面 1280px 與手機 390px 實際查看；表格／程式碼可用鍵盤橫向捲動，題目解析、原圖放大與影片秒數連結已檢查。

閱讀紀錄：[Parsing](sources/notes/20261118-unsupervised-parsing-2019-reading.json)、[PyTorch 2021](sources/notes/20261118-pytorch-tutorial2021-reading.json)、[HW4 英文版](sources/notes/20261118-hw4-english-2021-reading.json)。

## 2026-11-18：Lifelong Learning 與 HW9 英文版

這批完成 3 支影片的整合，新增 17 節、27 題、26 張原片關鍵幀與 5 張實算圖。三份可改參數 Notebook 共 36 個程式格都已實際執行，並經另一位代理改值重跑、核對全文與原幀。

| 講義 | 這次補齊的內容 | 跟做檔案 |
|---|---|---|
| [終身學習：學新任務時，怎麼留住舊本領](index.html#/lesson/continual-learning-mechanisms) | 2019 第 5/7 段完整知識遷移論證；7 節、12 題、6 張原幀與 2 張實算圖。用單參數雙任務對照獨立訓練、複製保留與共享更新，逐步算 FWT、BWT 和一千個模型的儲存量。 | [Notebook](notebooks/lifelong-transfer-2019.ipynb)、[程式](experiments/lifelong_transfer_2019.py)、[結果](experiments/output/lifelong-transfer-2019/results.json) |
| [HW9：CNN 與 BERT 解釋實作](index.html#/lesson/explainable-ai-workshop) | 2021 英文程式與投影片兩支全片；10 節、15 題、20 張原幀與 3 張實算圖。補齊圖片排序、BHWC↔NCHW、batch 梯度、QA 保存輸出、MLM head、全詞表 softmax 與 attention head 的索引。 | [預設 Notebook](notebooks/hw9-english-2021.ipynb)、[head 8 Notebook](notebooks/hw9-english-2021-head8.ipynb)、[程式](experiments/hw9_english_2021.py)、[結果](experiments/output/hw9-english-2021/results.json) |

2019 官方 4/11 的 Lifelong Learning 七段系列已接回正確課表；2021 HW9 英文播放清單的兩支影片也都連回原作業。桌面 1280px、手機 390px 的兩篇完整頁面共 147 張圖片全部載入，表格與程式碼可用鍵盤捲動，題目解析、原圖放大、影片秒數及跟做下載均已查看。嚴格建置通過，warnings 為空。

閱讀與複核紀錄：[Lifelong 2019](sources/notes/20261118-lifelong-part5-2019-reading.json)、[HW9 英文版](sources/notes/20261118-hw9-english-2021-reading.json)。

## 2026-11-18：Domain Adaptation 英文版

- 完成英文 Lecture 27（8AKqH6V9kjE，36分05秒），接入「換了資料來源，模型要適應什麼？」；原15節6題保留，新增17節48題，整篇32節54題。
- 完整讀過903段作者字幕、16頁官方PDF、16張PPTX與11頁講者備註，逐段串起課堂問答。DANN、MCD、DIRT-T及TTT的推導補充對應原論文。
- 新增20張原片關鍵幀、7張實算圖。DANN的三組梯度、lambda變化、筆畫/背景權重，MCD的A/B/C訓練與單張L/T圖片的TTT，均附逐步數值與可執行程式。
- notebooks/domain-adaptation-english2021.ipynb 共31格、15格程式，全部執行並保留11張當次產生的圖。將背景0.45改成0.30後整份再跑，圖與計算一起變動；兩個分類頭在TTT過程保持固定。
- 獨立複核完成；桌面1280px與手機390px實看，43張圖片、358個公式均正常載入，54題可作答。寬表格、程式碼、公式可用鍵盤捲動；圖片放大、Esc關閉與五個下載連結已確認。
- 官方2021「Domain Adaptation」影片/投影片區塊及2022重用影片課次已正確連回講義。閱讀紀錄：sources/notes/20261118-domain-adaptation-english2021-reading.json。
- 嚴格建置於2026-11-18T06:25:11Z通過，warnings=[]；當時全站394篇可讀、589支影片完成。

## 2026-11-18：HW13 Network Compression 英文版

英文影片 VnAAMj-xlAY（13:54.114）已接回 2021 官方 HW13。完整 320 段字幕、狗／貓與 teacher capacity gap 兩段 gpt-transcribe 音軌複核、18 頁作業投影片、28 格官方 Notebook 及其 80 輪保存輸出均完成核讀。

既有 network-compression-workshop 保留原 29 節、12 題；新增 13 節、20 題、22 張 1920×1080 原片關鍵幀與 3 張實算圖。新增內容包含 soft-target 梯度與最適分布、DW/PW 感受野、兩處原碼修正、連動通道剪枝、TAKD、順序更新的 DML、RKD 距離與角度、三張真實 Food11 的 KD 更新及歷史作業規則。

跟做本 notebooks/network-compression-english2021.ipynb 共 25 格、14 格程式，全部執行完成，3 張圖由當次參數產生。獨立複核改 KERNEL_SIZE=5 重跑，確認感受野為 [25,0]、[25,25]、[81,81]；DML 另以 NumPy 重算。桌面 1280px、手機 390px 讀圖、138 個公式、表格/程式鍵盤捲動、練習題、原圖放大及 8 個下載均通過。手機版的 batch shapes 改成逐列呈現。

閱讀與複核紀錄：sources/notes/20261118-hw13-english-2021-reading.json。

## 2026-11-18：Adversarial Attack 英文上下篇

英語 Lecture 23／24（xw6K4naFWFg、kRmBiV2X810）已完成，並接回 2021 原始課程及 2022 重用位置。兩集 1,844 段作者字幕、39 頁投影片、39 張 PPTX／25 頁講者備註、原課引用的主要方法與表格已逐段核讀。

adversarial-examples 保留原 15 節、9 題，新增 24 節、49 題、30 張原片關鍵幀、1 張官方投影片及 8 張實算圖。內容從三類模型的非目標／指定目標梯度、投影、1000 維方向累積與完整五模型轉移矩陣，延伸到單座標、共享擾動、語音／文字、實體路牌、reprogramming、資料投毒，再逐步重算 smoothing、BPDA、EOT 與對抗訓練。歷史表格的分母、像素單位、指定／非指定成功條件均寫入正文。

notebooks/adversarial-attack-english2021.ipynb 共 29 格、14 個程式格，保存 9 張當次計算圖。獨立複核把 EOT identity 機率改成 .2，重跑全部程式格；梯度另以 NumPy／中央差分核對，並重現 41/256 與 256/256 的玩具模型 robust accuracy。完整 39 節、58 題已回讀。桌面 1280px、手機 390px 的 66 張圖、262 個公式、表格／程式／長公式捲動、練習題、原圖放大及 5 個下載均通過；手機上的長梯度改為按座標分組敘述。

閱讀與複核紀錄：sources/notes/20261118-adversarial-attack-english2021-reading.json。

## 2026-11-18：Lifelong Learning 第4集生成式回播

UgLx4rjcCO8 全片 4:38.709116 已完成 OpenAI Audio API gpt-transcribe、34 頁官方 PDF、34 張 PPTX／15 頁非空備註、14 張動畫候選原幀與四篇論文相關方法頁的閱讀，並接回 2019 官方 4/11 課程列。官方 PDF／PPTX 的顯示名稱也改為實際的 Life Long Learning (v9)。

continual-learning-mechanisms 保留原 36 節、42 題，加入 13 節、28 題、6 張原片關鍵幀與 7 張實算圖。新增內容逐步算完舊 G 出輸入、舊 S 給 target、新 G/S 兩條更新路徑、每階段回播權重、三任務 VAE／MLP、10＋20 類的 head 擴張、LwF warm-up／joint 與溫度梯度、iCaRL 的 sigmoid targets、herding、固定總預算與 prototype 重算。

notebooks/lifelong-replay-2019.ipynb 共 28 格、14 個程式格，保存 5 張當次內嵌圖。預設比例使用新任務權重 1/t；另完整重跑固定 .5，只有 solver 回播組的 Task 1 從 400/400 變成 389/400，完整 G/S 回播仍為 400/400。兩份生成樣本與成績都保留，固定各半的結果另有下載。獨立複核改 SCALAR_R=.25、LWF_T=1、EXEMPLAR_BUDGET=3 全本執行；50 項 Fraction／NumPy／中央差分與樣本計數對照通過。

講義現共 49 節、70 題、47 張圖、287 個公式。桌面 1280px、手機 390px 的閱讀、表格／程式／長公式鍵盤捲動、題目回饋、640×480 原圖放大、10 個下載與兩張變參圖連結均通過。手機上的 head 權重改為四列矩陣，數字與公式完整保留。

閱讀與複核紀錄：sources/notes/20261118-lifelong-part4-2019-reading.json。

## 2026-11-18：HW8 Anomaly Detection 英文版

pKMJK2gldiI 完整 14:12.774 已完成 OpenAI Audio API gpt-transcribe 與兩段補聽，逐項對照 28 頁官方 PDF、36 格官方 Notebook 和 27 張採用原幀，接回 2021 HW8（4/30–5/21）課表。原片約數與官方實際 shape、ROC 表格順序、MSE／L2 分數、best／last 儲存與第一輪後中斷的輸出均有直接說明。

anomaly-detection-workshop 保留原 23 節、12 題，新增 14 節、20 題、27 張英文原幀與 7 張實算圖。從五張圖的 5/6 AUC 和 19/30 平均 accuracy，走到保留正常資料選模、像素分數尺度、輸入複製路徑、固定 AE 生成 D(E(x))／D(z)、817 參數分類器、BCE 梯度、保留資料排序及 CSV。

notebooks/anomaly-detection-english2021.ipynb 共 30 格、15 個程式格，保存五張當次產生的圖。預設 AE 保留測試 AUC=1；新增分類器合成訓練 AUC=1，保留圖片 AUC=.6015625。獨立複核把 NOISE_STD 從 1 改成 .25，完整重跑後得到 .59375；直接逐對計數為 154/256 與 152/256，BCE 中央差分誤差 3.49e-11。變參後的兩張圖和完整結果已加入講義。

講義現有 37 節、32 題、65 張圖、134 個公式。桌面 1280px 與手機 390px 閱讀、表格／程式／長公式鍵盤捲動、題目正誤回饋、852×480 原幀放大和九個本地檔案連結均通過。閱讀與複核紀錄：sources/notes/20261118-hw8-english-2021-reading.json。

## 2026-11-18：Explainable AI 英文上下篇

Lecture 25／26（4rVD1EOaAX4、5VPy7OGlGMQ）的 1,899 段創作者英文字幕已完整讀完，對照官方 42 頁 PDF、42 張 PPTX 與 26 份備註。35 張新增原片關鍵幀接回 Hans、路燈與決策樹、影印機、三組遮擋、寶可夢背景、語音逐層重建、影像最佳化與 LIME，最後的「非數字」類別問答也已保留。

interpretability 現為 37 節、60 題、69 張圖。原 18 節與 10 題保留，新增 19 節、50 題，並擴充 14 個既有段落。同一張 6×6 小圖串起三種梯度、等面積遮擋、SmoothGrad、兩種基準的 IG 與四遮罩 LIME；接著用 PCA、attention、XOR probe、像素與 latent 最佳化把中間步驟算完。影印機原研究的請求大小、語音重建 EER 的條件、IG 論文版本與原圖 regularizers 都直接放在對應例子旁。

伴讀程式 experiments/interpretability_english2021.py 與 Notebook notebooks/interpretability-english2021.ipynb 已實際執行。Notebook 共 27 格、13 個程式格、10 張當次圖；正式講義使用 9 張計算圖。獨立複核另把背景從 .6 改為 .3，完整重跑 13 格，110 項 NumPy／stdlib 獨立核算最大差 1.34e−14。改值後的四方法比較表與 background-03-results.json 已放入正文。

兩集已接回 2021 block 038／039／041 與 2022 Lecture 9。桌面 1280px 與手機 390px 均載入 69 張圖和 215 個公式；16 個比較表、長公式與程式鍵盤捲動、答題正誤回饋、960×720 原幀放大與 19 個本機教材連結通過。九張實際畫面已逐張檢視。完整紀錄：sources/notes/20261118-interpretability-english2021-reading.json。

