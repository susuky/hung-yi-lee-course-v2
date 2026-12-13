# HW13 報告跟做稿

這份稿件依官方四題的評分項目排列。下列數值來自本包保存的模型與固定評估；重新訓練或更改設定後，將相對應的表格、曲線與檔案一起更新。

## 共用設定

目前官方 Colab 連結版 Omniglot：3,856 個背景旋轉類別、659 個 evaluation 類別，各 20 張 28×28 灰階圖。背景類別按 seed 202013 切為 3,200 training、656 validation；訓練 seed 202014，固定 validation seed 62013、test seed 72013。每個 task 5-way 1-shot、每類一個 query。

六組比較共用四層 Conv64／BN／ReLU／pool 模型，各 400 outer updates × 8 tasks。固定 validation 80 tasks／400 query；test 120 tasks／600 query，保存逐張答案。每組使用最後一次更新的模型。

## Q1：一階 MAML

### 修改說明

原二階更新以 support loss 求 gradient 時保留 gradient 的計算圖，query loss 會透過內層更新式回傳到最初參數。

一階版本在 `core.adapt` 使用 `create_graph=False` 求 support gradient，接著保留 `fast = weight - lr * gradient` 的參數直通路。fast weights 與原參數相連，query loss 可透過這條路更新共同起點。回歸與分類共用同一個 adapt。

純量例：θ=1、support loss=0.5(θ−3)²、α=0.1，更新後1.2；query loss=0.5(1.2+1)²=2.42。完整 MAML 對原 θ 的梯度為1.98，一階為2.2。兩者 forward 相同，省略的是 support gradient 對 θ 的導數。

### 入口與結果

```bash
python p1_classification.py --data data --updates 400 --meta-batch 8
python p1_regression.py --updates 50000 --meta-batch 10
```

分類一階：345/600=57.5%；同預算二階：527/600=87.8333%。

回歸三組各 50,000×10 tasks，測試100新task、每個十個support、SGD0.01，201個query位置。一步適應後 MAML MSE0.850937、FOMAML0.839938；十步後0.267683、0.267911。回歸完整訓練的一階與二階結果接近，分類短預算的差距較大。

配圖：`figures/regression-adaptation.png`、`figures/regression-first-four-tasks.png`、`figures/classification-test.png`。

## Q2：五步 AdaGrad，保留二階

### 更新流程

1. 每個 task 從共同 θ 複製 fast weights，G=0。
2. 連續五次：計算 support gradient g；更新 G←G+g²；更新 fast←fast−0.1 g/sqrt(G+1e−8)。
3. 每一步 g 的計算圖保留；G 的累加也保留計算圖。
4. 用最後 fast weights 計算 query loss；平均 meta-batch 的 query loss，對 θ 做一次 outer Adam update。

```bash
python p2.py --data data --updates 400 --meta-batch 8
```

結果：347/600=57.8333%。參照的五步 SGD（inner LR0.4）為462/600=77%。兩列同時改變 inner optimizer 與 LR；可進一步在 validation 各自比較不同步長。

原題要求橫軸為 outer updates、縱軸分類準確率。使用 `figures/classification-validation.png`，其中粉紅線是 AdaGrad。每個點都在相同80個validation tasks評估，query分母400。

二維機制例五步外層梯度為 [0.0281311852, −0.0921649146]，與中央差分最大差約2.27e−10；若逐步detach G，得到 [0.0042886664, −0.0044741141]。詳 `results/mechanisms.json`。

## Q3：MAML++ 對照與新增 cosine

原碼把 BN 的 affine weight/bias 放進 fast_weights，所以會隨 support adaptation 改變。Functional BN 每一步使用當批統計；原碼沒有論文完整的每步 running-statistics bank，也沒有每步獨立的 affine parameter bank。講義按六個技巧逐項指出對應程度。

本次新增 outer cosine annealing：400次更新內，Adam learning rate從0.001平滑降到0.00001；其餘模型、task、inner SGD與預算和MAML基準相同。

```bash
python p3.py --data data --updates 400 --meta-batch 8
```

結果：cosine461/600=76.8333%；固定outer LR基準527/600=87.8333%。Validation曲線後段，固定LR持續往上，cosine漸趨平緩。本次400-update預算下固定LR較好；後續可比較延長預算或放慢下降速度。

配圖：`figures/classification-validation.png` 與 `figures/classification-test.png`。

## Q4：Reptile

### 更新流程

每個 task 從共同 θ 起跑，交替使用兩組有標籤圖片做五步SGD0.4，得到φ。Meta-batch內各task位移φ−θ取平均，outer以epsilon乘上平均位移加回θ。Epsilon從0.1依訓練進度線性下降。

測試每類只給一張support，對support做五步SGD0.4，再評query。

短預算結果：400×8 tasks，452/600=75.3333%。

### 原作業入口

```bash
python prepare_data.py "original/Omniglot.tar.gz" "prepared"
bash reptile_train.sh "prepared/Omniglot/images_background" "my model"
bash reptile_test.sh "prepared/Omniglot/images_evaluation" "my model"
```

Shell預設800×32 training tasks，輸出第二個參數目錄下的model.bin。這份包另存的短預算Reptile結果在results/classification/reptile。兩個shell接收路徑，測試讀回實際訓練的model.bin；含空白路徑已實際執行。

## 原預算 MAML 與來源成績

同原碼訓練task預算800×32，MAML最終模型568/600=94.6667%。Validation固定120tasks，700次更新590/600、800次586/600；最後test使用800次模型。

來源的另外兩筆：影片26批的2453/2600=94.34615384615385%；目前Colab保存輸出6批0.92=552/600。資料版本、seed與抽題條件各自記錄，本次CSV可逐張對答案。

## 重現時一併列出的欄位

資料下載版本；train/validation切法；隨機seed；模型寬度；inner optimizer、步數、LR；outer optimizer、LR、更新次數、meta-batch；validation抽樣方式；選用checkpoint；test task數、query總數、正確數。

原作業最後提交：p1_classification.py、p1_regression.py、p2.py、p3.py、reptile_train.sh、reptile_test.sh、report.pdf。依原投影片的執行規格，模型名稱使用model.bin。
