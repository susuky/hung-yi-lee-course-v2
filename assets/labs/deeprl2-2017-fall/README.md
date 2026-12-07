# Deep RL (2)：可重算講義實驗

2017 Fall ADL × MLDS，2017/12/04、12/07，陳縕儂老師。

開啟 **deeprl2_2017_fall.ipynb**，就能從三筆獎勵開始，逐步算到 DDPG 的四個網路。Notebook 已保存文字輸出和十張圖；前十組固定算例由 NumPy 計算，最後一節讀取三個實際 DDPG 訓練的結果。

## 先看哪些檔案

| 檔案 | 內容 |
|---|---|
| deeprl2_2017_fall.ipynb | 完整執行的講解、公式、算例、圖與訓練資料 |
| deeprl2_lab.py | 十組固定例子的完整程式 |
| results.json | 固定例子的輸入、中間量、梯度、更新結果 |
| ddpg_train.py | 真正收集互動、抽 replay、更新四網路的 DDPG 程式 |
| training-results.json | 三個 seed 的每次評估、最終策略與基準結果 |
| make_figures.py | 從數值檔畫出十張 PNG |
| figure-manifest.json | 十張圖的標題、圖說、替代文字和對應資料 |
| first-update-seed-*.json | 第一次更新的 batch、四網路、梯度和 Adam 狀態 |
| checkpoint-seed-*-step-*.json | 第 0、3000、6000 步的四個網路與 optimizer 狀態 |
| training-trace-seed-*.npz | 全部互動、OU 輸入、minibatch 索引與每次 loss |
| training-seed-*.json | 各 seed 的評估記錄 |
| make_notebook.py | 產生與執行 Notebook |

### 重算固定例子

在這個資料夾執行：

~~~text
python deeprl2_lab.py
~~~

### 重新訓練三個 DDPG

~~~text
python ddpg_train.py --steps 6000 --seeds 17 29 41
~~~

### 用最新數值重畫

~~~text
python make_figures.py
~~~

Notebook 中的 **RUN_TRAINING** 預設為 False，會讀取已完成的訓練。改為 True，就會重新訓練並更新圖。

固定例子需要 NumPy；訓練需要 PyTorch；繪圖需要 Matplotlib；重新產生與執行 Notebook 需要 nbformat、nbclient、ipykernel。這次執行使用 Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu，數值採 float64。

## 十組固定例子

| 主題 | 主要輸入 | 看得到的結果 |
|---|---|---|
| MC / TD | r=(1,2,3), V=(2,3,4), γ=.9 | MC=(5.23,4.7,3)；TD=(3.7,5.6,3) |
| DQN target | Q=2, r=1, next target=(3,1) | y=3.7；half loss=1.445；Q 更新到 2.17 |
| Double | online=(2,5), target=(4,3) | Double y=3.7；DQN y=4.6；另列舉 16 個獨立誤差組合 |
| PER | δ=(−.5,1.5,−3.5,.5), ε=.5 | P=(.125,.25,.5,.125)；正規化 IS=(1,.5,.25,1) |
| Dueling | V=3, raw A=(1,2,6) | action 2 target=4 時，Q 更新成約 (1.1333,2.3333,6.1333) |
| PG / entropy | π=(.25,.75), R=(1,3) | 同一平均梯度的不同變異數，以及 shared-trunk detach 的差別 |
| A3C | r=(1,−.5,2), 尾端 V=4 | n-step target=(5.086,4.54,5.6)；另算兩個 worker 的梯度抵達順序 |
| DPG | μ=.2s+.1，固定三個 s | mean actor gradient=(.95,.1)，更新後 mean Q=.03690625 |
| DDPG / OU | 兩筆 replay、四組線性參數 | targets=(.8078,−.2)，critic→actor→兩個 target 的完整更新 |
| 模型誤差 | 真實係數 .9，模型係數 .95 | 10 步後狀態誤差 .2500585，並算折扣回報差 |

### 這幾個設定會直接影響你算出的數字

- MC / TD 使用更新前的 value 產生全部 target，再對每個不同狀態更新一次。
- 固定算例的平方 loss 明列 1/2，真訓練的 critic 也用 half mean-squared error。
- DQN target 固定；actor 的 advantage 固定。各自的 finite difference 使用相同計算圖。
- PER 例子用整個四樣本 buffer 的最大 IS 權重做共同正規化。
- Dueling 使用 mean-centering；V 等於平均 Q，raw advantage 可以整組加同一個常數。
- A3C 例子依原論文 rollout 慣例使用局部折扣 n-step 回報。
- DPG 固定例子對三個指定狀態取 mean Q，critic 的參數固定、action 導數保留。
- DDPG 固定例子先更新 critic，actor 接著使用更新後的 critic，最後更新兩個 target。

## 真正的 DDPG 訓練

這是一個明確指定的一維連續控制教學環境：

~~~text
x_next = 0.85*x + 0.35*a
reward = -x*x - 0.05*a*a
a in [-1,1]
initial x ~ Uniform[-1.5,1.5]
~~~

actor 與 critic 各有兩層 32 單元 ReLU 隱藏層。actor 的最後一層是 tanh；critic 在第二個隱藏層前接入 action。agent 透過 replay 裡的 (x,a,r,x_next) 學習，更新 actor 時沿 critic 的 action 導數走。

| 設定 | 值 |
|---|---:|
| seeds | 17、29、41 |
| 每 seed 互動步數 | 6000 |
| 每 seed 更新次數 | 5489 |
| warmup | 前 512 步均勻隨機動作 |
| replay 容量 / batch | 20000 / 64 |
| 抽樣 | 均勻、有放回 |
| γ / τ | .95 / .01 |
| Adam actor / critic 學習率 | .001 / .002 |
| Adam β / ε | (.9,.999) / 1e−8 |
| weight decay | 0 |
| OU θ / σ / dt | .15 / .2 / 1 |
| 每次收集窗口 | 40 步 |

**40 步是截斷。** 這個環境持續運作，沒有真正終點。第 40 步先存下動作造成的下一狀態，保留 bootstrap，再 reset 開始下一段收集。trace 把 true_terminal 和 truncated 分成兩欄。

每 500 步關閉探索噪聲，從同一組九個初始狀態評估。評分是前 40 步折扣獎勵的加總：

~~~text
initial states = [-1.5, -1.125, -.75, -.375, 0, .375, .75, 1.125, 1.5]
eval return = sum(gamma**t * reward[t] for t in range(40))
~~~

### 保存的實際結果

| 策略 | 九個初態的平均 40 步折扣回報 |
|---|---:|
| seed 17，第 6000 步 | −1.4636338507 |
| seed 29，第 6000 步 | −1.4322303359 |
| seed 41，第 6000 步 | −1.4021018837 |
| 三個 seed 的平均 | −1.4326553568 |
| 固定 a=0 | −2.9892378735 |
| 手寫 a=clip(−2x,−1,1) | −1.3321572858 |

這裡回報是負的成本，越接近零越好。學到的策略降低了前期離零太遠的成本；最後策略仍有小偏移，學習曲線也有後段回落。圖 10 把完整曲線、末次 actor、實際狀態軌跡和前後回報一起畫出來。

NPZ 中的 transitions 有 6000 列；sampled_replay_indices 有 5489×64 個索引。這次資料量低於 20000 的 replay 容量，索引直接對應保存的原互動列。JSON checkpoint 保存四個網路和 Adam 狀態；first-update 保存首次完整反傳與更新。

## 十張圖

1. 01-mc-td.png：兩種 target 與一步 value 更新
2. 02-dqn-double.png：動作選擇／評分，以及最大值偏差
3. 03-per.png：priority 抽樣與 IS 權重
4. 04-dueling.png：中心化與跨 action 梯度
5. 05-policy-gradient.png：baseline 變異數與 entropy 梯度
6. 06-a3c.png：n-step bootstrap 與舊梯度抵達順序
7. 07-dpg.png：action 斜率如何改 actor
8. 08-ddpg.png：四網路更新、soft update 與 OU
9. 09-model-error.png：十步 imagined rollout 的誤差
10. 10-ddpg-training.png：三個 seed 的真訓練、末次策略與實際軌跡

## 原始來源

- [課程官稿，2017/12/04、12/07，59 頁](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171204+171207_DeepRL2.pdf)
- [12/04 錄影](https://www.youtube.com/watch?v=Pu4PF9BhiRI)、[12/07 錄影](https://www.youtube.com/watch?v=ftkOaymWxDs)
- [DQN 2013](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf)、[DQN 2015](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf)
- [Double DQN](https://arxiv.org/abs/1509.06461)
- [Prioritized Experience Replay](https://arxiv.org/pdf/1511.05952)
- [Dueling](https://arxiv.org/abs/1511.06581)
- [A3C](https://arxiv.org/pdf/1602.01783)
- [DPG，ICML 2014](https://proceedings.mlr.press/v32/silver14.pdf)、[六頁補充證明](https://proceedings.mlr.press/v32/silver14-supp.pdf)
- [DDPG，arXiv:1509.02971v5](https://arxiv.org/abs/1509.02971)

DPG 的 on-policy theorem 在主文 p4；off-policy Eq.15 在 p5，使用近似梯度。DDPG 的更新順序在 p5 Algorithm 1，實驗參數在 p11。原論文參數與這裡的小型教學環境各自列出，方便追到每個設定的來源。
