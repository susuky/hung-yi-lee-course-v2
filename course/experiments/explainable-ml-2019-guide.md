# Explainable ML 2019 跟做指南

這份跟做包把李宏毅 Explainable ML 八段中的主要操作跑成五組小實驗：背景線索、梯度與 Integrated Gradients、LIME、Activation Maximization，以及決策樹代理和可微分複雜度。資料由程式產生，或使用 scikit-learn 內建手寫數字，適合在 CPU 上逐段重跑。

## 開始執行

保留解壓後的目錄結構，在包含 experiments 和 assets 的根目錄執行：

```text
python -m pip install numpy matplotlib scikit-learn torch notebook ipykernel
python experiments/explainable_ml_2019.py
```

程式會輸出結果 JSON，並更新五張實驗圖和三份權重。要邊看說明邊操作：

```text
python -m notebook experiments/explainable-ml-2019-follow-along.ipynb
```

Notebook 已保存這次完整執行結果。從第一格依序執行，可重新訓練並產生整套結果。

| 檔案 | 用途 |
|---|---|
| experiments/explainable_ml_2019.py | 全部資料、模型、解釋與繪圖程式 |
| experiments/explainable-ml-2019-follow-along.ipynb | 33 個儲存格，包含 16 個已執行程式格 |
| experiments/results/explainable-ml-2019/results.json | 各實驗的設定與實際數值 |
| experiments/results/explainable-ml-2019/shape-same.pt | 使用偏置背景訓練的分類器 |
| experiments/results/explainable-ml-2019/shape-balanced.pt | 使用背景平衡資料訓練的分類器 |
| experiments/results/explainable-ml-2019/digits.pt | 數字分類器、autoencoder、latent 平均與尺度 |
| assets/experiments/explainable-ml-2019/ | 五張實驗圖 |

本次環境為 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4、scikit-learn 1.9.1。種子為 2026，PyTorch 使用 2 個 CPU 執行緒。

## 1. 背景線索：兩個 100% 背後的差異

每張 16×16 圖中有一個直條或橫條。前景亮度 1，位置在中央小幅移動，加入標準差 0.015 的雜訊。

偏置資料把直條配背景 0.15、橫條配背景 0.75。平衡資料則讓兩類都獨立隨機配 0.15 或 0.75。兩個模型都是 256→32→2 的 MLP，隱藏層使用 ReLU；各用 1,024 張圖，Adam 學習率 0.003，每批 128 張，訓練 180 次更新。

測試用 512 張新圖，保留相同的形狀位置與雜訊，分別改成三種背景條件：

| 訓練資料 | 原背景規則 | 全部背景 0.45 | 對調 0.15／0.75 |
|---|---:|---:|---:|
| 偏置背景 | 100% | 81.25% | 0% |
| 平衡背景 | 100% | 100% | 100% |

圖檔是 background-and-attributions.png。右欄直接比較三種測試條件；左邊兩排都使用同一張直條圖，目標類別也固定為直條。

中間三欄分別顯示：

- **logit 梯度絕對值**：原圖附近，哪個像素的小變動對目標 logit 較敏感。
- **帶號 IG**：從整張 0.5 灰圖走到原圖，各像素分到的 logit 差。紅色正、藍色負。
- **遮擋後機率下降量**：4×4 灰塊以步長 2 移動；正值表示遮住後目標機率下降。色條的單位為機率差。

偏置模型原圖機率約 0.999614，小遮擋的最大下降約 0.005902；平衡模型約 0.999462，最大下降約 0.040205。小視窗只改掉部分訊息，完整背景交換則改動整體背景規則，兩種介入各自回答對應尺度的問題。

## 2. 梯度與 IG：把「敏感」和「從基準累積」算開

Notebook 選出目標 logit 梯度絕對值最大的像素，實際做 ±0.001 的有限差分。本次像素為第 10 列、第 9 欄，autograd 約 0.210040，有限差分約 0.210285。

IG 使用 1,024 個直線路徑中點。將帶號貢獻相加，對照原圖與 baseline 的 logit 差：

| baseline | IG 總和 | logit 差 | 數值殘差 |
|---|---:|---:|---:|
| 0.5 灰圖 | 6.305896 | 6.305207 | 0.000690 |
| 0 黑圖 | 3.317167 | 3.317060 | 0.000107 |

基準一改，問題就跟著改：相對灰圖增加多少分，與相對黑圖增加多少分，起點不同。觀察帶號貢獻時，要保留起點的圖與分數。

一維例子使用 f(x)=sigmoid(12x−6)，從 x=0 走到 x=1：

| 量 | 數值 |
|---|---:|
| f(0) | 0.002472623 |
| f(1) | 0.997527377 |
| 終點導數 f′(1) | 0.029598111 |
| IG，2,001 點梯形積分 | 0.995054739 |
| f(1)−f(0) | 0.995054754 |

終點已接近飽和，局部斜率小；積分沿途會經過中間變化較快的位置，因此能累積到完整分數差。

## 3. LIME：先定義附近，再讀係數

影像分成 16 個固定區塊，每塊 4×4 像素。區塊保留為 1、遮蔽為 0，遮蔽值填 0.5。程式查詢偏置背景模型的直條機率，用 2,048 個遮罩擬合、512 個保留遮罩評估。

距離為遮蔽比例的平方根；權重為 exp(−D²/0.75²)。線性模型帶截距，使用 ridge=0.01，截距不受懲罰。

lime-image.png 顯示區塊編號、係數與兩張實際擾動圖。第 6、10 格係數約 +0.331、+0.348，第 5、9 格約 −0.173、−0.143。符號表示在這次局部擬合裡，保留該格如何改變代理的直條分數。

### 原圖也要直接檢查

| 每格保留機率 | 原模型 f(x) | 代理 g(全1) | 原圖絕對誤差 | 保留遮罩加權 RMSE | 加權 R² |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.999614 | 1.391682 | 0.392068 | 0.125886 | 0.870376 |
| 0.9 | 0.999614 | 1.009921 | 0.010307 | 0.040269 | 0.294384 |

保留機率 0.9 產生更多接近原圖的樣本，原圖擬合明顯改善。線性代理的輸出沒有機率範圍約束，因此可能超過 1；直接列出原圖誤差，能看見解釋位置的擬合程度。

R² 的分母取決於該批樣本的輸出變異。較近的樣本大多處於高信心區域，變異較小，所以讀數時要連同 RMSE 與原圖誤差一起看。要比較兩個代理在相同範圍上的表現，可固定一批遮罩，交給兩個代理共同評估。

### 用一條曲線看鄰域寬度

lime-neighborhood.png 使用 f(x)=sin(2x)+0.2x，在 x=1.3 擬合局部直線。真實導數約 −1.513778。

| 高斯權重寬度 | 局部斜率 |
|---|---:|
| 0.15 | −1.438367 |
| 0.65 | −0.536166 |
| 1.8 | +0.194319 |

附近擴大後，其他彎曲段落也進入擬合，斜率甚至改變正負號。

Notebook 還列出三個二元區塊的全部八種組合，找回 [截距, w1, w2, w3]=[0.1,0.5,0.2,−0.1]。再加入 0.4z1z2 的交互作用後，加法代理得到約 [0,0.7,0.4,−0.1]。在 [1,1,0]，代理預測 1.1，實際分數 1.2，能直接看見線性近似如何折衷。

## 4. Activation Maximization：更新像素，或更新 latent code

資料使用 scikit-learn 的 load_digits，共 1,797 張 8×8 圖，像素除以 16。固定分成訓練 1,347 張、測試 450 張。

分類器為 64→64→32→10，隱藏層 ReLU，以 Adam 0.003 訓練 500 次更新。Autoencoder 的 encoder 為 64→32→12，decoder 為 12→32→64，最後 sigmoid；用 MSE 和 Adam 0.003 訓練 700 次。

本次分類器測試準確率為 96.22%，autoencoder 測試 MSE 約 0.015217。之後兩者參數固定，對目標 0 到 9 各搜尋 300 步，Adam 學習率 0.05。

| 搜尋方式 | 可更新變數 | 目標 |
|---|---|---|
| 像素 | 64 個像素，每步限制在 [0,1] | 平均目標 log probability |
| 像素加正則化 | 同樣 64 個像素 | log probability − 0.12×平均 L1 − 0.08×TV |
| 固定 decoder | 12 維標準化 latent u | log probability − 0.01×平均 u² |

TV 是水平方向與垂直方向相鄰像素差的絕對值平均之和。Latent 輸入為 z=μ+σu，μ、σ 由訓練圖的編碼計算，σ 每維至少 0.1。十個目標的 u 都從 0 開始。

activation-maximization.png 有三排，依序是像素、加入 L1 與平滑、固定 decoder。三種方式的十張圖都將最大分數推到指定類別；各排最低目標機率約 99.991%、99.732%、99.875%。比較每排筆畫結構，就能看見搜尋偏好如何影響高分圖。

Notebook 先用 G(z)=(z,z²)、s(x)=2x1+x2 算一次鏈式法則。z=0.5 時導數為 3，以 0.1 梯度上升後 z=0.8，分數由 1.25 升至 2.24。這對應真正的搜尋：梯度穿過兩個固定網路，最後更新輸入 code。

## 5. 決策樹：模仿率與平均判斷數

先在 [0,1]² 均勻產生 1,400 點，以 x2>5(x1−0.5)²+0.4 標記正類。前 1,000 點訓練、後 400 點測試。2→12→1 的 tanh 網路使用 Adam 0.02、700 次更新，本次測試準確率 99.75%。

接著用原網路在訓練資料上的二元輸出當標籤，擬合不同深度的 CART。模仿率以原網路為答案；任務準確率以資料生成規則為答案。APL 對 1,000 個訓練參考點平均。

| 深度設定 | 實際深度 | 葉數 | 訓練 APL | 測試模仿率 | 測試任務準確率 |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 1.000 | 74.50% | 74.75% |
| 2 | 2 | 4 | 2.000 | 85.50% | 85.75% |
| 3 | 3 | 7 | 2.612 | 91.50% | 91.75% |
| 4 | 4 | 12 | 3.190 | 95.50% | 95.75% |
| 6 | 6 | 24 | 4.008 | 97.25% | 97.50% |
| 不限 | 8 | 29 | 4.128 | 97.50% | 97.75% |

tree-boundaries.png 顯示原網路、深度 2 與深度 4 的樹。樹用水平和垂直門檻拼出邊界，增加深度後更貼近彎曲形狀。

sklearn 的 decision_path 包含葉節點。每筆資料的判斷次數等於路徑節點數減 1。Notebook 另外建四筆資料的小樹，印出節點數 [2,2,3,3]、判斷數 [1,1,2,2]，APL=1.5、最大深度=2。

### 讓參數向量成為另一個網路的輸入

2→12→1 網路共有 49 個權重與偏置。程式收集：

- 60 組訓練軌跡參數，步數 100、110、…、690。
- 最後參數附近四種高斯擾動尺度 0.01、0.05、0.15、0.4，各 30 組。

每組 θ 都在相同 1,000 個參考點產生標籤，擬合 min_samples_leaf=5、ccp_alpha=0.001 的樹，再量 APL。共 180 組 (θ, APL)，其中 135 組訓練、45 組保留。

複雜度預測器 φ 為 49→32→1，隱藏層 tanh、輸出 Softplus；輸入 θ 按訓練組逐維標準化，尺度最低 0.01。以 Adam 0.01、MSE 訓練 500 次。

| 量 | 本次結果 |
|---|---:|
| 真實 APL 範圍 | 2.631–4.305 |
| 保留 θ 的 APL 平均絕對誤差 | 0.346702 |
| 當前 θ 的預測 APL | 3.571728 |
| 正則化係數 | 0.01 |
| 分類 BCE＋0.01φ(θ) 對 θ 的梯度範數 | 0.035275 |

最後一步固定 φ 的權重，保留 θ 的計算圖，實際計算合成損失對原分類器參數的梯度。要接成持續的 tree regularization 訓練，可以循環執行「更新 θ、對新 θ 量樹複雜度、補充資料並更新 φ」，再用保留資料的任務表現和 APL 追蹤結果。

## 下一輪可以怎麼改

| 改一個設定 | 先預測 | 重跑後查看 |
|---|---|---|
| 訓練背景由固定改成兩類共用 | 交換背景後的準確率如何變 | 三種背景測試表 |
| IG baseline 由 0.5 改成 0 | 分數差與貢獻分布如何變 | baseline 分數、IG 總和、殘差 |
| LIME 保留機率由 0.5 改成 0.9 | 取樣圖離原圖多近 | 原圖誤差、固定評估組的誤差 |
| latent 懲罰由 0.01 改成 0.1 | code 幅度與筆畫如何變 | 目標分數、code 範數、生成圖 |
| 樹限制更淺或提高剪枝 | 閱讀成本和模仿率如何變 | APL、保留資料模仿率 |

## 原課與方法來源

八段影片：

1. [為什麼需要解釋](https://www.youtube.com/watch?v=lnjrn3bF9lA)
2. [遮擋、梯度與穩定性](https://www.youtube.com/watch?v=pNpk6DPYUh8)
3. [寶可夢與數碼寶貝](https://www.youtube.com/watch?v=K6TpPWLc52c)
4. [Activation Maximization](https://www.youtube.com/watch?v=yORbWn7UsBs)
5. [生成器與 latent 搜尋](https://www.youtube.com/watch?v=1xnhQbAV1m0)
6. [局部代理](https://www.youtube.com/watch?v=K1mWgthGS-A)
7. [影像 LIME](https://www.youtube.com/watch?v=OjqIVSwly4k)
8. [決策樹與 Tree Regularization](https://www.youtube.com/watch?v=gotiBlOu18I)

[官方課程頁](https://speech.ee.ntu.edu.tw/~hylee/ml/2019-spring.php)、
[XAI v7 PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/XAI%20(v7).pdf)、
[Integrated Gradients](https://arxiv.org/abs/1703.01365)、
[LIME](https://arxiv.org/abs/1602.04938)、
[Deep Visualization](https://arxiv.org/abs/1506.06579)、
[PPGN](https://arxiv.org/abs/1612.00005)、
[Tree Regularization](https://arxiv.org/abs/1711.06178)、
[load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)、
[DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)。

所有跟做數值都對應同包 results.json；原課的寶可夢 98.9%／98.4% 與圖像例子，完整放在學習講義及其原片時間連結。
