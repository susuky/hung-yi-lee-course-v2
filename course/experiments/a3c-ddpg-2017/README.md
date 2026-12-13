# 2017 A3C／DDPG 跟做實驗

這份實驗把原片中的 MC／TD、advantage、非同步更新、Double／Dueling、連續動作梯度與 DDPG 串成可重跑的數值和控制任務。原片為 [MLDS 2017 A3C and DDPG](https://www.youtube.com/watch?v=O79Ic8XBzvw)，官方課程日期 2017 年 6 月 2 日。

## 開始

使用 Python 3.12，先安裝 requirements.txt。可在專案自己的虛擬環境安裝，再讓 Jupyter 或 VS Code 選用這個 Python。

~~~bash
python -m pip install -r requirements.txt
python mechanisms.py
python reproduce.py
python figures.py
~~~

開啟 companion.ipynb 後，從這個資料夾執行全部 cells。Notebook 會重新計算十組數值機制、重畫八張圖，並實際載入十組 checkpoint 評估。沒有額外資料集需要下載，環境由 Gymnasium 產生。

本次完整執行環境：Python 3.12.14、torch 2.15.0+cpu、NumPy 2.5.4、Gymnasium 1.4.0、Matplotlib 3.11.2。完整相依版本在 requirements.txt。

## 先抓住四個檔案

| 檔案 | 可以追到的操作 |
|---|---|
| control.py | A3C worker、共享 RMSProp、n-step 回報；DDPG replay、兩個 optimizer、兩組 target 與環境評估 |
| mechanisms.py | 八集 MC／TD、baseline、rollout、detach、舊梯度、policy improvement、Double、Dueling、DPG、soft update |
| reproduce.py | 使用保存模型重跑所有固定 seed 評估，逐項比對狀態、動作、reward 與模型輸出 |
| figures.py | 從保存的數值和訓練紀錄重畫八張圖 |

## 數值算例

| 算例 | 核心結果 |
|---|---|
| 八集 MC／batch TD | MC(A)=0、MC(B)=0.75；batch TD 反覆掃描後 A=B=0.75 |
| 機率與 baseline | π=[0.7,0.2,0.1]、Q=[3,1,−2]，V=2.1；有無 baseline 的期望梯度一致 |
| 三步 rollout | rewards=[1,2,−1]、γ=0.9、末端 V=4 → [4.906,4.34,2.6]；terminal → [1.99,1.1,−1] |
| advantage 停止梯度 | θ=0.2 的 actor 梯度 −0.432159；忘記 detach 變成 −0.671415 |
| 舊梯度與 RMSProp | global 從 0 變 1 後，套舊梯度得到 2；重算梯度得到 1.75 |
| policy improvement | state A 的舊 V=2.550336、先改一步=2.932886、全部用新策略=5.263158 |
| Double Q | 四動作真值 2，max 平均 2.875；獨立估價器 2；完全相同誤差仍 2.875 |
| Dueling | V=5、raw u=[1,2,3]，mean-centering 得 Q=[4,5,6]；指定策略加權值為 4.4 |
| DPG | autograd、鏈式法則、中央差分皆約 2.45；θ 從 0.2 上升到 0.445 |
| soft target | online=10、target=0、τ=0.1，依序 1、1.9、2.71；十次後 6.513216 |

## 完整 A3C 訓練

四個 worker 各 50,000 步，共 200,000 步；每段 rollout 最多五步。模型是 4→64→64 Tanh 共用特徵，接兩個 action logits 與一個 V。共享參數與 RMSProp 平方平均不設更新屏障，worker 完成局部梯度後直接更新。

| 項目 | 本次設定或結果 |
|---|---|
| seed | 20170602 |
| γ／entropy coefficient | 0.99／0.01 |
| learning rate | 0.0007，隨總步數線性降到 0 |
| RMSProp decay／epsilon | 0.99／0.00001，epsilon 在平方根外 |
| gradient clipping | norm 40 |
| 更新數 | 40,734 |
| 完成的 training episodes | 1,982 |
| 各 worker 尚未完成的尾段總步數 | 965 |
| 訓練時間 | 57.96 秒，包含 worker 啟動與結束，評估另計 |
| 初始 argmax 二十局平均 | 61.75 |
| 最終 argmax 二十局平均 | 500；二十局全到時限 |
| 最終抽樣二十局平均 | 477.25；十九局 500，seed 201717 為 45 |

CartPole 的評估分數是不折扣的 reward 總和。value 使用 γ=0.99，持續每步 +1 的折扣和尺度接近 100。

新訓練命令：

~~~bash
python control.py a3c --steps 200000 --seed 20170602 --output output/my-a3c
~~~

Windows 的 spawn 入口已在 control.py。用獨立 Python 行程啟動此命令。非同步 worker 的交錯順序依當次排程產生；每份保存模型都可重跑它對應的固定 seed 評估。

## 完整 DDPG 訓練

Pendulum-v1 觀測為 [cos角度, sin角度, 角速度]，actor 輸出 [-2,2] 的扭力。單步 reward 使用更新物理狀態前的角度與角速度：

r = −(角度² + 0.1×角速度² + 0.001×扭力²)。

| 項目 | 本次設定或結果 |
|---|---|
| seed | 20170602 |
| training environment steps | 30,000 |
| 起始均勻隨機動作 | 2,000 步 |
| critic／actor 更新組數 | 28,000 |
| 網路 | actor、critic 各 128／128 ReLU；critic action 進第二層 |
| actor 輸出 | tanh×2 |
| actor／critic Adam LR | 0.001／0.001 |
| γ／soft target τ | 0.99／0.005 |
| replay 容量／batch | 100,000／64，有放回均勻抽樣 |
| OU noise | θ=0.15、σ=0.2、Δt=1，每局重設 |
| BN／critic L2 | 未使用 |
| 完成局數 | 150，每局 200 步 |
| 訓練時間 | 135.10 秒，包含中途固定 seed 評估；起始評估另計 |

這份 companion 採上表設定；原論文的 400／300 隱藏層、actor LR=0.0001、τ=0.001、BN、critic L2 等設定在圖文講義逐項比較。

所有評估固定 seed 201700–201719，關閉 OU noise，每局走 200 步：

| checkpoint 訓練步數 | 二十局平均 |
|---|---:|
| 0 | −1302.696149 |
| 5,000 | −307.647109 |
| 10,000 | −184.635605 |
| 15,000 | −181.478296 |
| 20,000 | −176.967150 |
| 25,000 | −178.036296 |
| 30,000 | −177.958960 |

最終二十局母體標準差 79.454636。後段角度與扭力圖使用 30,000 步模型：seed 201700 把擺拉起來後，停在稍微傾斜、持續施力的平衡點，所以仍有角度與扭力成本。

新訓練命令：

~~~bash
python control.py ddpg --steps 30000 --seed 20170602 --output output/my-ddpg
~~~

## 讀取與重畫自己的結果

參考圖與 Notebook 預設讀取 output/a3c、output/ddpg。新訓練存入 my-a3c／my-ddpg 後，把 figures.py 的兩個讀取位置改成新路徑即可；同時保留 seed、預算與超參數，方便比較。

A3C 與 DDPG 都在真正 terminated 時清除 bootstrap，外加時間限制 truncated 時保留最後有效觀測的估值，再重設環境。Pendulum 本體沒有擺歪即結束的 terminal，200 步來自外層時限。

先固定訓練預算和測試起點，再一次只改一項：OU 噪音、soft-update τ 或 actor learning rate。除了回報，也讀同一局最後 50 步的角度、速度、扭力平方平均，觀察改善發生在哪個階段。

## 隨包結果

- output/mechanisms.json：十組數值與必要中間步驟。
- output/a3c：初始／最終模型、共享 RMSProp 狀態、四份 worker 記錄、完整訓練與評估。
- output/ddpg：初始 actor、六個 actor checkpoint、最終四網路與 optimizer 狀態、完整訓練／評估、起始 transition 範例。
- output/figures：八張原尺寸圖。
- output/checkpoint-reproduction.json：十組模型評估逐值比較結果。

完整參考環境重跑十組、每組二十局，共 48,780 transitions、327,670 個數值，最大差 0。比較包含 state、action、reward、A3C probability／V 與統計。

## 原始資料

- [官方課表](https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php)
- [官方投影片 RL v5](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/RL%20(v5).pdf)
- [A3C 主文](https://proceedings.mlr.press/v48/mniha16.html)、[Algorithm S2 補充資料](https://proceedings.mlr.press/v48/mniha16-supp.pdf)
- [Deterministic Policy Gradient](https://proceedings.mlr.press/v32/silver14.html)
- [DDPG](https://arxiv.org/abs/1509.02971)
- [Double DQN](https://arxiv.org/abs/1509.06461)、[Dueling](https://proceedings.mlr.press/v48/wangf16.html)
- [Connecting GANs and Actor-Critic](https://arxiv.org/abs/1610.01945)
- [Gymnasium time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
