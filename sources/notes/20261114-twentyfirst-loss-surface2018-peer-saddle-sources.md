# Pascanu／Dauphin 鞍點來源互審

狀態：26 頁全文與 15 張原尺寸頁面已讀完。來源中的誤植與使用條件已列入 JSON；根代理負責講義整合，本次未改正文或實驗。

## 課堂圖的原始位置

| 課堂 Optimization v6 | 原論文 | 讀圖重點 |
| --- | --- | --- |
| 第 50 頁 Training Error v.s. Eigenvalues | Pascanu 2014 第 10 頁 Figure 3 右；Dauphin 2014 第 3 頁 Figure 1b 亦收錄 | 三個近駐點的 error 為 0.32%、23.49%、28.23%；橫軸特徵值，縱軸是對數尺度的密度。 |
| 第 51 頁 index／error 散點 | Pascanu 2014 第 10 頁 Figure 3 左；Dauphin 2014 Figure 1a 亦收錄 | 負特徵值比例愈高，這批 MNIST 搜尋點的訓練錯誤愈高。課堂移除了原圖表示梯度範數的灰條。 |

原圖灰條約為 0.0025–0.02，標的是量 Hessian 時的梯度範數。這批點由 Newton 搜尋取得，數值上仍有駐點殘差。

若實驗把特徵值分為正、負、近零三組，公式是 r− = 1 − r+ − r0。近零比例等於零時，才可以把課堂的 1 − degree 直接當作負比例。

## 公式採用版本

用 z = Qᵀ(θ − θ*)，局部二次式為 f* + ½ Σ λᵢ zᵢ²，另保留高階餘項。

| 方法 | 更新方向 | 二次式中每個方向的行為 |
| --- | --- | --- |
| GD | −ηg | zᵢ 乘上 1 − ηλᵢ；負曲率的非零分量被放大。 |
| Newton | −H⁻¹g | unit step 把每個分量帶到 0，極小與鞍點都會吸引附近軌跡。 |
| Damped Newton | −(H + αI)⁻¹g | Δzᵢ = −λᵢzᵢ/(λᵢ + α)，α > −λmin 時修改矩陣正定。 |
| SFN | −ηQ diag(1/(abs(λᵢ) + α)) Qᵀg | 無 damping 時，負曲率分量的方向保持離開駐點；正曲率時與 Newton 一致。 |

SFN 的矩陣絕對值取在特徵值上。精確 g = 0 時，上表更新全部為零；逃離是附近非零分量或擾動後的動態。極小的負特徵值會讓 GD 離開得很慢。

對稱 H 滿足 abs(sᵀHs) ≤ sᵀabs(H)s。以 gᵀs 為目標、sᵀabs(H)s ≤ Δ 為限制，g ≠ 0 且 abs(H) 正定時，解為 −sqrt(Δ/(gᵀabs(H)⁻¹g)) abs(H)⁻¹g。比例常數可併入學習率。

## 原文需要修正之處

1. Pascanu 第 1、2 頁及正式 supplement 第 1 頁，有 minimum／maximum 或曲率正負顛倒。正特徵子空間向上彎，負特徵子空間向下彎。
2. Pascanu 第 5 頁、supplement 第 3 頁的座標轉換係數 1/2 與後式不合。採上面的正交座標並保留二次項 1/2 即可。
3. Pascanu 第 10 頁把 index／error 曲線寫成 decreasing，原圖與正式 Dauphin 文字都是 increasing。
4. Lemma 1 的證明需要實對稱矩陣，原敘述只寫 nonsingular square。Hessian 情境符合對稱條件；JSON 附非對稱反例。
5. x³ − 3xy² 的 monkey saddle 原點 Hessian 全零，須看三次項；原圖說的 min-max 加一個零特徵值不精確。

## 實驗與理論條件

Gaussian ensemble 的高維結果描述隨機函數族；兩篇再用神經網路實測對照。Hessian 特徵值的正負號具有相依性；若用獨立公平擲幣作算例，需另列獨立假設。

MNIST 駐點圖採 20 次 SFN 訓練，再跑 200 次 Newton：100 次從訓練路徑附近加擾動，100 次從 unit cube 隨機權重開始。CIFAR 圖的 supplement 指定 100 個不同初始化的 3-layer tanh networks，SGD 隨機訓練 10–300 epochs，再找附近駐點。正式主文泛稱 single-layer MLP，這裡以補充資料的詳細採樣設定解釋 CIFAR。

小網路比較使用 10×10 MNIST／CIFAR-10。SGD 搜尋 80 組超參數；Newton／SFN 每步從 1 到 10⁻⁵ 的六個 damping 選改善最大者。橫軸是 epochs。較大的 autoencoder 有 7 個 hidden layers，用 500 個 Krylov vectors；RNN 是 PTB 字元模型、120 hidden units，64 組 SGD 超參數搜尋。Dauphin Figure 4d 的 RNN 特徵值來自 Krylov 子空間 Hessian，見 supplement 第 5 頁。

## 閱讀證據

逐頁紀錄、15 次 native view 的 job id、圖來源對照、完整算法條件與來源 URL 均在同名 JSON。原尺寸頁面存於 .qa/20261114-twentyfirst-loss-surface2018-peer-saddle-native/。
