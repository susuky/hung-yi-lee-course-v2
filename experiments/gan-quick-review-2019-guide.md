# GAN 複習跟做包

這份實驗對應李宏毅 2019 年 5 月 30 日 GAN Quick Review。先從很小的模型觀察訓練訊號，再回到講義的原片圖與研究結果。

## 開始執行

保留解壓後的資料夾結構，在最外層開啟終端機：

```text
python -m pip install numpy matplotlib torch nbformat nbclient ipykernel
python experiments/gan_quick_review_2019.py
```

程式使用 CPU，資料都由程式建立。逐格跟做請開啟 `experiments/gan-quick-review-2019-follow-along.ipynb`；檔內已保存一次完整執行結果。重新執行會更新解壓目錄下的結果 JSON 與六張圖。

本次環境：Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu。固定輸入、參數初始化與亂數種子都在 Python 內可直接修改。

## 1. MSE 為什麼選平均圖

兩個 8×8 答案各出現一半：一張直向白長方形、一張橫向白長方形。兩圖共有 16 個像素不同。

固定輸出其中一張，期望平均像素 MSE＝0.125。輸出平均圖，MSE＝0.0625；不同的像素都變成 0.5。每次獨立隨機選一張，MSE 仍為 0.125。

讀 `mean_image()`，再改長方形位置。重點是追蹤像素差異怎麼變成平方誤差，以及同一條件多答案時平均圖的來源。

## 2. 固定 D，仍讓 G 收到梯度

`freeze_demo()` 設 G 的輸出為 θ＝0.2，D＝sigmoid(1.5θ−0.3)，G loss＝−log D。

D 的權重與偏差都固定，θ 的梯度仍為 −0.75。學習率 0.1 時，θ 變成 0.275。對照 `detach()` 後的輸出，就能看見固定權重與截斷計算路徑的差別。

## 3. 條件配對

`fit_joint()` 用 2×2 的 softmax 表表示 G。真實配對只有 (A,A)、(B,B)，兩種條件各半；G 起初約有 90% 機率配反。

D 使用 BCE，真配對權重 1，生成與錯配負例各 0.5；G 使用完整列舉的期望 −log D。這裡只有四種事件，所以直接把期望相加。

800 輪交替更新之後：

| D 的輸入 | 正確配對機率 | 輸出 A/B 邊際 |
|---|---:|---|
| 只看輸出 | 0.0997504891 | 各 0.5 |
| 同時看條件與輸出 | 0.9995977103 | 各 0.5 |

在函式裡找 `q.detach()` 與 `dlogits.requires_grad_(False)`，它們分別服務 D 與 G 的更新。

## 4. 標籤共現

依序看 00、01、10、11 四種集合。

- 真實：[0,0.5,0.5,0]。
- 獨立抽樣：[0.25,0.25,0.25,0.25]。
- 錯誤共現：[0.5,0,0,0.5]。

每一種的兩個標籤邊際都是 0.5；資料中不存在的組合卻分別佔 0%、50%、100%。讓判別器讀整組標籤，正是要把共現結構也納入評分。

JSON 的 `optimal_D` 是 p/(p+q)；p=q=0 的空格以 0.5 表示任意可選值，該格不參與期望。

## 5. 三種離散梯度路線

機率 p＝[0.2,0.5,0.3]，數值 a＝[0,1,0.3]，獎勵 R(y)＝(a·y)²。

對 one-hot y，精確期望為 0.527，logits 梯度為 [−0.1054,0.2365,−0.1311]。若把 p 直接送給 D，得到 0.3481；這是非線性函數與期望順序改變的結果。

`discrete_gradients()` 使用 120,000 次抽樣，同時保留：

- REINFORCE 的樣本平均與標準誤。
- Gumbel 溫度 1、0.3、0.1、0.03 的梯度平均。
- 相對精確梯度的觀測距離、單次抽樣變異數、平均值標準誤。
- 硬 argmax 獎勵的 `requires_grad`。

本次低溫較接近精確平均，但單次梯度波動更高。改抽樣數可觀察估計晃動；改獎勵函數則能比較不同訓練目標。

## 6. 無配對匿名音素映射

資料有四種音素，母體各佔四分之一，但接續機率不同。文字、聲學、測試序列各自獨立抽樣：

- 文字：5,000×24，種子 11。
- 聲學：6,000×20，種子 29。
- 測試：1,000×30，種子 71。

聲學端把原音素名稱改成匿名 token。訓練只用兩包序列的分布，真實名稱只用於最後評估。程式列舉 24 種一對一映射，計算 unigram 與 bigram 的 JS divergence。JS 使用自然對數，整個 bigram 表加總為 1。

所有映射都有反函數，因此 cycle error 全為 0。最低 bigram JS 找回 [1,3,0,2]，測試錯誤率 0%；最低 unigram JS 選到 [3,0,1,2]，錯誤率約 74.97%。

改成每一列都均勻的轉移矩陣，再看哪些映射仍能被區別。這個操作會讓你看清楚可識別性依賴什麼資訊。

## 產生的檔案

- `experiments/results/gan-quick-review-2019/results.json`：完整精度與所有 24 種映射。
- `assets/experiments/gan-quick-review-2019/`：六張圖。
- Notebook：30 個儲存格，13 個程式格，逐步顯示函式、結果與圖。

原課的 TIMIT、聲音生圖、多標籤與文字改寫結果，連同實驗設定，保留在完整學習講義。這裡的六組計算用合成資料與可列舉模型，讓每個訓練訊號都能親手重算。

## 原始來源

- [原影片](https://www.youtube.com/watch?v=ufcKFjdpT98)
- [官方 39 頁 PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/GAN.pdf)
- [Reed et al.](https://proceedings.mlr.press/v48/reed16.pdf)
- [Tsai & Lee](https://arxiv.org/abs/1811.04689)
- [CycleGAN](https://arxiv.org/abs/1703.10593)
- [Gumbel-softmax GAN](https://arxiv.org/abs/1611.04051)
- [Continuous inputs for D](https://arxiv.org/abs/1705.10929)
- [SeqGAN](https://arxiv.org/abs/1609.05473)
- [GAN/HMM phoneme recognition](https://arxiv.org/abs/1904.04100v1)
