# Liao–Poggio 2017 來源互審

已全文閱讀 45 頁（含 references、附錄），並逐張檢視 27 頁原尺寸圖。來源為 [1703.09833v2](https://arxiv.org/abs/1703.09833v2)，本地 PDF：`sources/papers/loss-surface2018-liao2017.pdf`。

## 可直接放進講義的條件

### architecture｜p. 7, 16

CIFAR-10 實驗採 6-layer CNN，計數含輸入層；參數層為 3×3 convolution、stride 2，無 pooling；hidden-layer BN 無 learned scale/shift；188,810 parameters；50,000 training examples，無 data augmentation。實驗 loss 是 cross-entropy。

**教材處理：**把 6 層的計數、BN 與資料條件放在原實驗圖旁。原文未列此處各層 channel widths，不補造。

### mds｜p. 7, 16, 18, 20, 23

原文使用 strain-based multidimensional scaling (MDS)；全程多以 layer 2 weights 投影，另有 layer 5 及後續 layer 2/4/6。距離文字寫 one minus cosine distance；另報告 Euclidean distance 有類似結果。

**教材處理：**將論文投影稱為 MDS；自製 PCA 圖標成自己的實驗。原文 cosine 用語有歧義，保留文字描述，不補寫未給出的精確距離公式。2D 軸是投影座標。

### sgd｜p. 8, 17, 18, 20, 23

SGD batch size 100、learning rate .01；12 stages，每個 stage 8 runs × 10 epochs。1–4 從同一 P 出發，5–8 從加入 Gaussian perturbation 的 P 出發；每層 sigma=.01*S，S 是該層權重標準差。P 接前 stage trajectory 1 的終點。

**教材處理：**全程 MDS 圖上的數字為 training classification error 百分比；晚段 stages 5–12 重新 fit MDS，以看細節。原文未清楚說明 5–8 是否各自獨立抽一份 perturbation，圖說維持原有粒度。

### bgd｜p. 9, 17, 24, 25, 26, 27

BGD 從頭訓練，於 epoch 0、10、50、200 分支。Fig4/14 的 layerwise sigma=.25*S；附錄另試 .5*S 與 1*S。Fig16 同時改為 layer3 與 sigma=1*S。兩支逐 epoch 權重平均後，在全訓練集評估。NaN 是作者省略隨機初始模型的評估。

**教材處理：**將 NaN 說明為未評估，並保留 layer/perturbation 兩項條件。作者報告約 BGD 40% test error、SGD 32%，這是該組設定的結果。

### large-perturbation｜p. 9, 10, 27, 28, 29, 30, 32, 36, 37, 38, 39

B.4 baseline 為 60 SGD epochs + 400 BGD epochs；M5、M30 分別取 SGD 第5、30 epoch，Mfinal 取最終模型。每層 sigma=.1*S，perturb 後 BGD 200 epochs，重複4次。

**教材處理：**和 Appendix E 小擾動實驗分開列。Fig5 的 C1/C2 使用 layer4；四支合併 MDS 與單支重新 fit MDS 有不同尺度。

### error-vs-ce｜p. 10, 32, 39, 43

Fig5/31 的 training classification error 可下降至0，同時 cross-entropy 仍為正。Fig37 retraining 後的 interpolation training classification error 皆0，CE 呈淺谷。Appendix E Fig41 的 training classification error 全程0，training CE 約 .0039→.0028，test CE 約1.64→1.70。

**教材處理：**逐圖指出 classification error 與 cross-entropy 的軸；用零分類錯誤的附近解描述實驗。

### small-perturbation｜p. 32, 33, 34, 43, 44, 45

Appendix E 另用 60 SGD epochs + 372 BGD epochs 到0 training classification error。Fig41 加 Gaussian noise，sigma=.01*m，m 是 average weight magnitude；再 BGD 400 epochs、四次。Fig42–44 的點皆0 training classification error。

**教材處理：**sigma 的基準為平均權重幅度，和 B.4 的標準差 S 分開；原 caption 未明寫 layerwise，講義不要新增該條件。

### model-agreement｜p. 31, 35, 38

Fig23/29/36 是 5×5 模型之間的條件正誤機率。1–4 是四次 perturbation 後的模型，5 是 random reference；左 P(column correct | row correct)，右 P(column wrong | row wrong)。

**教材處理：**稱模型正誤一致性表；讀者依 row 條件、column 結果讀。

### interpolation｜p. 25, 27, 35, 39

附近模型逐點插值可取得低錯誤或稍低CE；更早分支或較大擾動的模型可能有 barrier。Fig37 上排 before retraining、下排 after retraining。

**教材處理：**Fig37 caption 的 x=0 model1、x=1 model2 和圖軸文字 Perturb2→Perturb1 相反；只稱兩端模型1與2及中間比例，避免新增左右身份。

### cartoons｜p. 5, 14, 31, 32, 40, 41

Fig1/6/38/39 是作者提出的 basin、hyper-basin、basin-fractal 概念示意。Figure38 以顏色表達 loss，三維塊狀圖為解釋高維幾何的圖像。

**教材處理：**圖說標示概念示意；正文將 basin-fractal 標為假說。

### validation-capacity｜p. 32, 42

Fig40 橫軸 parameter count ×10^6，縱軸 Validation Error on CIFAR10；train counts 500、10000、20000、30000、40000、50000。曲線大致下降後趨平，500樣本曲線末段有小幅上升。

**教材處理：**以實際曲線描述樣本量與容量關係。圖注 never lower the validation error 的 lower 與圖及 section D 相反，記錄為原文筆誤。圖中誤差棒未在本文找到定義。

### theory-scope｜p. 6, 13, 15, 16

多項式/Bézout 論述以 scalar regression、squared loss、K weights>N equations 為背景，ReLU 用 bounded preactivation interval 上的 polynomial 近似。作者自己指出 uniform approximation 未必保留 roots。

**教材處理：**寫明模型與 loss；理論所說的解集跟分類實驗量測分別給條件。

### bezout｜p. 6, 15, 16

標準 Bézout 計數為適當相交下的 complex projective roots，含 multiplicity 及 infinity；實零點需另給可解性條件。p16 Corollary1 把方程數稱作 dimensionality，措辭有誤。

**教材處理：**採 residual Jacobian/Hessian 推導呈現零殘差點的局部退化，並加滿列秩條件後才給局部流形維度。

### polynomial-degree｜p. 6, 13, 15, 16

本次獨立代數檢查：P(z)=z^2，兩層 P(W P(w x))=W^2 w^4 x^4；input degree4、joint weight degree6。原文 l^d 的 input-degree 計數不可直接拿作所有 trainable weights 的總次數。

**教材處理：**若介紹 Bézout，只給條件與定性動機；原 l^(Nd) 權重解數公式另附此反例與正確 degree recurrence。

### caption-errata｜p. 7, 13, 15, 29, 30, 37, 38, 39, 42, 45

p7 polynomial plot Training/Test legend 和曲線/正文存在對調跡象；p13 Eqs2/4 的 h/h-prime、x1..x4 有印刷索引錯；p15 Corollary?? 未替換；B.4 多幅 caption 錯指不同實驗的 Figure41；p45 Figure44 caption layer4、圖標題 layer6；Figure45 caption layer2、三張實際為 layers2/4/6。

**教材處理：**依當頁圖軸、模型與所在段落對照；原文錯誤保存在來源註記。

## 獨立推導

### hessian

`L=1/2||r||^2; g=J^T r; H=J^T J + sum_i r_i Hessian(r_i). At r=0: H=J^T J, rank(H)<=N, so at least K-N zero eigenvalues when K>N.`

r 局部 C2；ReLU 可在固定 activation region 內使用。這是 squared-loss 殘差公式。

### manifold

`If rank(J)=N at r=0, implicit function theorem gives a local (K-N)-dimensional zero-residual manifold.`

需要零殘差解與滿列秩 N。

### real-counterexample

`r(w1,w2)=w1^2+w2^2; K=2>N=1; real r=0 set is {(0,0)} and Hessian[1/2*r^2](0)=0.`

展示 Hessian 零特徵值與實數零殘差流形維度所需的額外條件。r+1 則沒有實數零點。

### degree

`D0=0; Dk=l*(D(k-1)+1) when each polynomial-activation layer adds fresh affine weights. l=2,d=2 gives D2=6.`

末端若另加 linear output layer，其 weights 再增加一次總次數。

### classification-neighborhood

`For a finite training set with all correct-class logit margins strictly positive, continuity preserves zero classification error in a sufficiently small parameter neighborhood.`

Softmax cross-entropy 對有限 logits 仍為正，該鄰域內可以繼續改變。

## 圖說寫法

- 這張圖先把每個訓練時刻的權重壓到二維，再把當時的訓練錯誤率標在路徑上。原論文採用 MDS；兩條軸記錄的是權重的投影位置。
- 把參數推離原本的解，再繼續訓練，四次會走出四條不同的路。小擾動那組的分類錯誤一直是零；交叉熵還在下降，表示模型仍在調整預測信心。
- 平方誤差的零殘差點有 H=J^T J。當參數比殘差多，Hessian 就有零特徵值；若 J 同時滿列秩，附近的零殘差解可以沿 K-N 個局部自由方向移動。

## 閱讀紀錄

全文：p. 1–45。原尺寸：p. 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 18, 20, 23, 28, 29, 30, 31, 32, 37, 38, 39, 40, 41, 42, 43, 44, 45。

原圖存放於 `sources/review/20261114-twentyfirst-loss-surface2018/peer-liao/`。閱讀與圖像紀錄見同 base 的 `-peer-liao-reading.json`。本輪未改 root 正文；交付時 root 草稿尚未落盤。

## Empirical 原片的 Different initialization 圖

原片 frame1060 對應 PDF p.8 Figure3 上排中間、Stage1 Run1–4、layer2 MDS。黃色38.3、綠色38.9、紅色39、藍色38.5及右側66.6/66.5逐一吻合。該原始 panel 是同一 P 的四次 SGD（batch100、lr .01、10epochs）；不同擾動 P 的四次是上排右圖。投影片標題 Different initialization 與選用的 panel 設定有差異，正文應按原論文寫明。
