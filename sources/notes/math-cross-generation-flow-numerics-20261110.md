# Generation Strategy／Flow Matching 數值交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
結論：本輪指定數學與數值程式通過。範圍為下列完整程式、完整結果及 Flow 官方定義；圖文講義全文由 root 另行覆核。

## 實際閱讀範圍

| 檔案 | 完整範圍 | SHA-256 |
|---|---:|---|
| experiments/generation_strategy_examples.py | 1–311 行 | 99d33940ece55f7f787c0785bef468cc6c0611d4ebf4636525a6c11ecd1a35f2 |
| experiments/output/generation-strategy/results.json | 1–721 行 | 724769fd6e757afb90acc84a5bcc9bfe5ba40c923a3832047d26a530284686c3 |
| experiments/flow_matching_workshop.py | 1–283 行 | b315735583788e69bd2eaa36a336b5ecc07eca13c4a191c7be862b4d69ec7b35 |
| experiments/output/flow-matching/results.json | 1–512 行 | 18204a35fda2b25b84a091a910d34f65a9ca28858908b9792a9d08e27b16780c |

另完整讀 sources/code/ml2025-flow-matching.ipynb 的 cells 2、4、10、13：來源與目標採樣、3→64→64→2 網路、線性插值與速度標記。已讀 assets/ui/generative-labs.js 第 22–39 行完整 flow 元件，確認 Euler 的兩個新座標皆取同一步舊座標。

## Generation Strategy

32 項作者實跑核對全部通過，結果與程式一致。獨立重推重點：

- 8192 個碼本索引需 13 bits。256×256 RGB uint8 為 196608 bytes；stride 8 對應 1024 個索引、1664 bytes；stride 16 對應 256 個索引、416 bytes。連續 256×16 fp16 為 8192 bytes。
- VQ straight-through 的前向值為 e=(1,1)，重建平方和 .5，字典損失 .13，commitment .0325。encoder 的估計梯度為重建的 (-1,1) 加 commitment 的 (.1,-.15)，得到 (-.9,.85)；字典梯度為 (-.4,.6)。程式有明定 straight-through estimator。
- RVQ 第一層殘差 (.2,-.3)，第二層選 (.25,-.25)，剩餘 (-.05,-.05)，平方誤差 .005。
- 一個 sample 的循環位移保留 DFT 幅度；選定週期訊號的樣本 MSE=.1748911183，幅度最大差約 3.67e-15。條件為 circular／periodic，和程式一致。
- 8 個三位元狀態的 joint 全正且總和 1。六種變數排序每一步都以當前 evidence 的質量比形成條件機率。對狀態 001，012 順序為 .5×.8×.25=.1，210 順序為 .5×.3×(2/3)=.1；其他順序也重建相同 joint。
- 遮罩位置損失平均為 (-log .5-log .7)/2=.5249110622。confidence 最大三格依序為 1、5、7。
- 目標 joint 僅 00／11 各 .5，獨立 marginals 相乘後有效質量 .5；先固定第一格再用真實條件分布補第二格，有效質量 1。
- VAR 尺度清單共 680 個索引／10 個順序尺度；FlowAR 清單共 341 個位置。attention score 配對數比較為 524288/32896≈15.9377，單位是配對次數。
- 兩尺度 residual 範例明列 mean downsampling、nearest-neighbor upsampling、identity scale convolutions。先以 coarse=2 填滿，再補 [-2,0;0,2]，精確重建原矩陣；共 5 個索引、兩個尺度呼叫。
- 條件目標 ±2 等機率時，單一數值預測的期望 MSE=a²+4，最小值在 a=0、殘差 4。
- Cholesky L=[[2,0],[.5,.75]] 產生 covariance [[4,1],[1,.8125]]；對角正值且 determinant=2.25，特徵值 .524750847／4.287749153。
- 小型生成頭的 context=1.4、prediction=1.75、half squared loss=.03125。對 context 模型 φ 的梯度 .6，對 head a 的梯度 .35，與中央差分相符。

## Flow Matching：高斯條件平均速度

令 X0~N(0,1)、X1~N(μ,σ²)，兩端獨立，Xt=(1-t)X0+tX1，U=X1-X0。則

- E[Xt]=tμ。
- A(t)=Var(Xt)=(1-t)²+t²σ²。
- c(t)=Cov(U,Xt)=tσ²-(1-t)。
- v*(x,t)=E[U|Xt=x]=μ+c(t)(x-tμ)/A(t)。
- Var(U|Xt)=1+σ²-c(t)²/A(t)=σ²/A(t)。

因此 CFM 的 population MSE 等於 field MSE 加 σ²/A，交叉項為零。固定 μ=2、σ=.5、t=.35，得到 A=.453125=29/64、c=-.5625、v*=2-(36/29)(x-.7)，不可消去項 16/29=.5517241379。對 v=.4x-.3：

- E[v-U]=-.02-2=-2.02。
- Var(v-U)=.16A+(1+σ²)-.8c=1.7725。
- CFM=1.7725+(-2.02)²=5.8529。
- FM=5.8529-16/29=5.3011758621。
- 對 b 的梯度 2E[v-U]=-4.04。
- 對 a 的梯度 2(.4E[Xt²]-.3E[Xt]-E[UXt])=-1.3405。

Gauss-Hermite 求積與結果中的上述數字全部一致。精確 ODE 路徑 x(t)=tμ+sqrt(A(t))x0，其時間導數代回條件平均速度正確。當 μ=0、σ=1，路徑先收縮再展開，t=.5 的速度瞬間為零，midpoint variance=.5。

## Flow Matching：混合場、訓練與求解器

官方定義使用 .3 N((5,5),4I)+.7 N((5,-5),.16I)。目標 population mean=(5,-2)，covariance=diag(1.312,22.312)，P(y>0)=.2981371004，均已重推。

給定 component k，Xt 的分布為 N(tμk,Ak I)。二維 posterior logits 為 log πk-log Ak-||x-tμk||²/(2Ak)，所以程式中的 -log variance 正確。每個 component 的條件速度再依 posterior 加權，固定 t 與 batched t 兩個實作的 broadcasting 與維度一致。

官方 network 參數：(3+1)64+(64+1)64+(64+1)2=4546。訓練配對 (n=(0,0), x=(2,4), t=.25) 的輸入 (.5,1,.25)、標記 (2,4) 與官方函式一致。固定 heldout set 與訓練採樣分開，3000 步後 field MSE=.07101716846。

有限 heldout set 的交叉項依實際資料保留。結果為：
3.70201206207 - .07101716846 - 3.61766004562 = .01333484799，
對應交叉項的一半 .006667424。講義應將 population 等式和這組有限樣本估計各自標示。

Euler 實作以舊 x、y 同時計算新座標，與既有四分之一圓互動一致。N 步的複數終點是 (1+iπ/(2N))^N，半徑 (1+(π/(2N))²)^(N/2)>1，六個 UI 可選步數皆符合封閉式。Heun 每步用兩次場評估，NFE 計數正確；同一 learned field 的 512-NFE 參考解與獨立 target sample 的 sliced W2 是分別計算的兩個指標。

## 覆核結果

數學公式、單位、形狀、模型參數、梯度與結果檔相符。沒有新增阻斷項。Flow 正文請沿既定計畫明列有限樣本 cross term 與 per-coordinate MSE；作者已回覆採用此設定。
