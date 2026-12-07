# Bengio 2015：理論動機與原片對照

已完整閱讀 45 頁 PDF 文字與原尺寸圖、16 段 STT（0–5538.56 秒）、40 張接觸圖的 634 個候選，以及 31 張關鍵原幀。

## 原件身分

- 講座：Yoshua Bengio，Deep Learning: Theoretical Motivations，Montreal DLSS 2015。原 PDF 封面日期 2015-08-03；官方 API date 另記 2015-09-13。
- 原頁：https://www.videolectures.net/videos/deeplearning2015_bengio_theoretical_motivations
- 本地 PDF：sources/papers/dnn-basic2015-bengio2015.pdf
- 完整逐頁／逐段／逐幀記錄：sources/notes/20261122-dnn-backprop-fall-2015-full-basic-bengio-independent-primary-reading.json

## 影像與口述的範圍

| PDF 頁 | 官方顯示範圍（秒） | 教材處理 |
|---|---:|---|
| 20 | 3584.331–3585.783 | 短暫展示，文字展開沿 PDF |
| 31 | 4923.995–4924.854 | 已用 4924.3 秒原幀確認直方圖 |
| 32 | 4924.854–4925.841 | 已用 4925.3 秒原幀確認 SFN 圖 |
| 40 | 5294.702–片尾 | 口述 Bayes 與兩成分白板；5485 秒圖可讀 |
| 41–45 | 無對應 player 事件／口述段 | PDF 延伸閱讀 |

## 可直接接入講義的解說

### 先看資料如何佔據輸入空間（PDF 8,9,10）

若每個座標都切成十格，d 個座標共有 10^d 個格子。局部方法要靠鄰近樣本傳遞資訊，因此重點是目標函數在資料所在區域變化多少。第 10 頁把樣本點、局部鄰域和流形依序加到畫面，讓我們看到表示學習想完成的工作：讓原本彎曲的結構在新座標中更容易建模。

### 把 Gaussian 的結論寫成可檢查條件（PDF 9）

對共同寬度的 Gaussian 核展開，若指定誤差要求沿某條直線至少變號 2k 次，至少需要 k 個非零基底。另一個 parity 結果把中心限定在 {0,1}^d 的頂點，要求全部頂點分類正確；加上 bias 後，非零基底下界為 2^(d−1)。這個中心限制決定了結論適用的模型族。

### 三條線的七區，三個因素的八種組合（PDF 15）

平面中的第一條線增加一區，第二條一般位置直線增加兩區，第三條增加三區，所以總數為 1+1+2+3=7。若輸入直接由三個自由二元因素組成，就有八種配置。新增算例以 red、round、large 三個因素和 y=2r−q+.5l+.25 列出完整八列；同一個權重會在多列中重用。

### 用共享中間量解釋深度（PDF 23,24,25）

原圖的多項式是 (x1x2+x2x3)(x2x3+x3x4)。先算 a=x1x2、b=x2x3、c=x3x4，再算 (a+b)(b+c)，其中 b 只算一次。完全展開為 ab+ac+b²+bc，值相同。若另取教學輸入 (1,2,3,4)，就得到 a=2、b=6、c=12，兩條路徑都等於144；這組數字是新增手算輸入。

### 依曲率讀懂鞍點（PDF 29,30,31,32）

在臨界點附近，Hessian 的正特徵方向向上彎，負特徵方向向下彎。index 是負方向數除以總維度。原圖把這個比例與訓練錯誤相對照；講者在問答中也指出，理論使用特定隨機函數與 spin-glass 假設。訓練平台圖同時顯示 loss 和 gradient norm，兩個縱軸的尺度各自標明。

### 把 saddle-free 更新逐項算出來（PDF 32）

新增例令 H=diag(2,−1)、theta=(.4,.3)，梯度是(.8,−.3)。eta=.2 的梯度下降到(.24,.36)；unit Newton 到(0,0)；|H|=diag(2,1) 的 unit saddle-free 更新到(0,.6)。後者保留了負曲率方向的離開趨勢。實作使用 |H| 的特徵分解定義；含零特徵值時需把 damping 寫進公式。

### 共享因素與半監督學習（PDF 34,35,36,37,38,39,40）

如果標籤對應生成輸入的因素，未標記樣本的群聚形狀可幫助估計這些因素。講者用兩個密度成分示意先選 Y、再產生 X，並由 Bayes rule 寫回 P(Y|X)。模型中的兩個成分可以交換名稱而保持相同 P(X)；少量標籤能協助決定成分與任務標籤的對應。原白板未指定數值參數。

## 使用條件與原式細節

### gaussian-zero-crossings

模型為以訓練點作中心的 Gaussian 核展開。若達到指定誤差必須在某條直線上變號至少 2k 次，則至少 k 個非零基底。這裡的誤差門檻與必要變號次數需一併給定。

依據：Bengio2005 NIPS p2 Eq1/2、p3 Theorem2.1/Corollary2.2；本次文字 p2–6，原尺寸 p2–5。

### gaussian-parity

在所有 {0,1}^d 頂點上正確分類 parity、各 Gaussian 同寬且中心限於這些頂點時，無 bias 需全部 2^d 個非零基底；有 bias 至少 2^(d−1)，此界可達。原文另明列自由移動中心時 d+1 個即可構造；教材需保留中心限制。

依據：同論文 p4 Lemma2.3、p5 Theorem2.4 與緊接文字。

### gaussian-source-conventions

Eq2 寫 exp(−||u−v||²/σ²)，後文 proof 用 2σ²；重算時統一 bandwidth 定義即可。Eq7 原印 k²，但相差 k 個二元位元的平方 Euclidean 距離是 k；同寬標準式的 row sum 為 sum_k C(d,k) exp(−k/(2σ²))。常數 row-sum 的論證不受此印刷係數影響。

依據：NIPS2005 原 p2 Eq2 與 p3–5 proof 的 sigma 尺度不同；p5 Eq7 已原尺寸讀回。

### hyperplane-dimension

先寫 R(n,d)=sum_{j=0}^{min(n,d)} C(n,j)，一般位置達最大值。n=3,d=2 得7；d>=n 時可達2^n。固定 d 的區域數按 n 多項式增加。

依據：STT 1800–2165 秒明說 2D 三線只有七區；PDF p15。

### distributed-reuse

共享因素能組合成新配置，效果取決於因素在新配置中的含義及輸出模型。group27 的三位元有八種輸入，四參數線性輸出施加加法結構；八項 lookup 則可各自指定。講者在實務 vision 問答中未聲稱已觀察到指數樣本優勢。

依據：STT 2160–2885 的問答；固定 group27 完整輸入／結果。

### nonparametric-family

固定寬度／固定深度網路的參數數目有限；講者以資料增加時可擴大模型族的使用方式解釋 non-parametric。正文直接指明採哪種設定。

依據：STT 1080–1805。

### depth-size

表達效率以函數族、可用運算及表示大小計量；淺層可逼近性另指在相應條件下存在近似。多項式重用例可逐項驗證，但各類深度分離定理需保留自身假設。

依據：STT 3600–4325、原頁特定函數族與算術圖。

### index-and-saddles

index=n_negative/N 是負特徵值比例。隨機函數理論採特定 ensemble 與高維極限；近駐點實驗另有搜尋方法。講者承認可人工構造壞局部極小。曲線中的平台搭配非零梯度是觀察資料，需沿所測路徑解釋。

依據：STT 4320–4685 問答；Dauphin2014 p2 的 random Gaussian ensemble；本次對讀 p2/5/6。

### spin-glass

以單輸出 ReLU 模型、固定深度的大規模極限、隨機變數獨立化、參數冗餘／均勻性及球面限制連到 spin-glass 模型；報告把此條件模型、實際網路實驗、作者猜想分列。

依據：Choromanska2015 p1–3 本次全文對讀；PDF p31 短暫展示。

### saddle-free

對稱 H=Q diag(lambda)Q^T，|H|=Q diag(abs(lambda))Q^T。可逆時 −|H|^{-1}g；含零／近零曲率可明定 damping。精確 g=0 時上述梯度型方向為0，負曲率逃逸例需非零方向分量或擾動。

依據：Dauphin2014 p5–6；固定 group28；本次原片4925.3秒。

### causality-and-identifiability

若標籤是生成輸入的因素、模型族把該因素與輸入分布連結，未標記資料可協助估計共享結構。混合模型對成分置換仍有相同邊際分布；標籤名稱對應與潛在因素的可識別性須由標籤／模型假設確定。

依據：STT5040–5538.56、p35頁首Hypothesis、p40及5485秒白板。

### time-and-version-scope

p20僅1.452秒、p31僅.859秒、p32僅.987秒；p41–45為PDF延伸。報告的時間採官方切頁欄位，口述主題定位採365秒STT片段，不把片段文字虛配到未提供的逐字時間。

依據：官方40個player timestamps、16 STT、634候選與31原幀。

### analogy-transcript

教材採 Paris−France+Italy≈Rome、King−Queen≈Man−Woman。轉錄的一句 country/capital 次序有歧義，報告只標STT與原式差異，不推定是講者口誤。

依據：PDF原式、STT3240–3605、3435秒原幀。

## 新增手算與現成算例

- 固定 group27：完整八個輸入的輸出為 0.25、0.75、−0.75、−0.25、2.25、2.75、1.25、1.75；lookup 八參數，線性輸出四參數。
- 固定 group28：初值 J=0.115；GD 之後 −0.0072、Newton 之後0、SFN之後−0.18。GD 的 η=.2，另兩者用 unit curvature step。
- 原多項式的 (1,2,3,4)→144 是本報新增手算輸入，非演講量測。

## 新增可引用來源

Gaussian 下界精確條件已保存官方 NIPS2005 原件：sources/papers/dnn-basic2015-bengio2005-local-kernels.pdf。本次完整讀 p2–6，原尺寸讀 p2–5；其餘頁保存供後續使用。

## 交接

本報新增來源與閱讀紀錄，凍結數值、Notebook、正文、catalog 均保持。作者可沿 group27/28 與原片頁次接入解說。
