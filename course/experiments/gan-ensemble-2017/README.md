# Ensemble GAN：抽選生成器、交換對手，再看見對手的反應

從 GAM/GAP 的評量與換對手，走到 MIX 的混合權重、AdaGAN 的重新加權，以及 Unrolled GAN 的可微分虛擬更新。這個資料夾包含可修改的數值例子、三組真實二維訓練、17 張重畫圖與完整執行 Notebook。

## 開始跟做

使用 Python 3.12，進入解壓後的 gan-ensemble-2017 資料夾：

~~~bash
python -m pip install -r requirements.txt
python run_notebook.py
~~~

互動修改時可用：

~~~bash
jupyter lab Ensemble_GAN.ipynb
~~~

本次執行環境是 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4、Matplotlib 3.11.2。requirements.txt 列出實際採用的主要版本。

Run All 共 20 個程式格，會重算例子、從權重重新生成 18 個 snapshot、重畫 17 張圖，並執行有限差分與三組第一步檢查。完整訓練已有保存結果；從頭訓練的指令在下方。

## 修改參數

Notebook 的 PARAMS 格集中放以下項目：

| 參數 | 原設定 | 可以觀察什麼 |
|---|---:|---|
| mix_weights | [0.25, 0.75] | 生成器混合權重與 logit gradients |
| discriminator_weights | [0.6, 0.4] | 判別器混合收益 |
| payoff | [[-1, 2], [3, 0]] | 同一張遊戲表如何讓兩方更新 |
| adagan_beta | 0.4 | 新成員權重、active regions、λ 與最後 mixture |
| data / old_model | [0.25]*4 / [0.7,0.2,0.1,0] | 不足與過度生成的區域 |
| scalar_g / scalar_d | 1 / -1 | Unrolled 起點 |
| virtual_learning_rate | 0.5 | 虛擬對手的反應速度 |
| message_scores | [0.7,0.4] | competing/conceding 的 hinge |
| gogan_margin | 1 | GoGAN 兩個 margin 的數值 |

建議先做三個改動：β=0.7；g=0.5、d=-0.5、η=0.25；a=[0.5,0.5]、b=[0.25,0.75]。預期 mixture 四區各 0.25、K=1 scalar 總梯度 -0.0625、MIX payoff=1。表格與數值圖都讀同一組 PARAMS。

## 三組真實訓練

| 項目 | 設定 |
|---|---|
| 唯一 seed | 2017 |
| 三組條件 | Unrolling K=0、1、2 |
| 每組更新 | 25,000 次 paired update |
| 每次真正保存的更新 | 一次 G、一次 D |
| G | 256→128 tanh→128 tanh→2 linear |
| D | 2→128 tanh→128 tanh→1 logit |
| 資料 | 半徑 1 的八個等角度中心，各團 isotropic σ=0.01 |
| Batch / latent | 512 / 256 |
| G / D learning rate | 0.001 / 0.0001 |
| Adam | β1=0.5、β2=0.999、ε=1e-8 |
| 初始化 | Orthogonal gain=1.4；bias=0 |
| CPU threads | 2 |
| 評量 latent | 固定 4,096 個 |
| 保存時間 | 0、5,000、10,000、15,000、20,000、25,000 |
| 本次三組總耗時 | 1,279.916 秒 |

三組的初始權重、real stream 與 latent stream 相同。原始結果全數保留。

G 最小化完整 minimax f，即最終虛擬 D 上的負 BCE；D 最小化正 BCE。真正的 D 梯度把 fake detach。虛擬 D 梯度保留與 G 的連線，使用 create_graph=True，並從當前 Adam moments 與 step 出發。虛擬 K 步使用同一批 real/latent，完成 G 梯度後丟棄。真實 G、D 梯度都從更新前參數計算，再各套用一次 Adam。

Adam 沿用原 TF/Keras 形式：

~~~text
rate = lr * sqrt(1-beta2**t) / (1-beta1**t)
parameter -= rate * m_t / (sqrt(v_t) + epsilon)
~~~

ε 位於未 bias-correct 的 sqrt(v_t) 之外。這個細節在虛擬更新裡也保持一致。

## 原程式與本次資料幾何

原始程式保存在 original/Unrolled_GAN_demo_2017.ipynb，對應課程當時可取得的 2017 年 4 月版本。原 np.linspace(0,2π,8) 含兩端，因此八個 components 落在七個不同位置，頂端占 1/4 質量。本次設定 endpoint=False，使八個中心各占 1/8。圖中的索引 0 在正上方，沿順時針依序到 7。

本次將 TF1 的 graph_replace 寫法改為明確的 PyTorch 函式，保存更新順序、虛擬 Adam 狀態、評量 latent 與每個 snapshot。公開 demo 與論文附錄的網路、學習率、step 單位有差異；對照表在完整講義中。

## 讀取最後結果

| 條件 | 距離 ≤0.03 的樣本 | 比例 | 平均最近中心距離 |
|---|---:|---:|---:|
| K=0 | 253 / 4,096 | 6.1768% | 0.1674846293 |
| K=1 | 25 / 4,096 | 0.6104% | 0.2359329714 |
| K=2 | 70 / 4,096 | 1.7090% | 0.1644487222 |
| 真實參考樣本 | 4,045 / 4,096 | 98.7549% | 0.0124989165 |

生成點主要落在圓周附近，許多位於真實小團之間。最近中心標籤把所有點分成八類；near counts 再要求半徑 ≤0.03。兩種數字都保存，並搭配距離 CDF 讀取。

真實參考樣本各中心固定 512 點。二維 Gaussian 在半徑 3σ 內的理論機率為 1-exp(-4.5)≈98.8891%。

K=0 的 15k/20k/25k checkpoints 各取 1,366/1,365/1,365 點，self-ensemble 的近中心計數是 187；對同一 latent 的三個輸出平均座標，計數是 123。這次最後單一 K=0 checkpoint 的計數為 253。

## 由權重推論

~~~python
import train_unrolled as train
model = train.load_checkpoint(unrolling_steps=2, step=25000)
samples = train.generate_samples(unrolling_steps=2, step=25000)
~~~

model 的鍵為 generator、discriminator、metadata、g_state、d_state、real_rng_state、latent_rng_state。generate_samples 預設使用保存的 4,096 個 eval_z，也能傳入自訂 z。

## 從頭訓練

~~~bash
python train_unrolled.py --train
~~~

這會在 outputs 更新訓練輸出。三組每組 25,000 次 paired update；若要保留原附帶結果，可以在另一份解壓目錄執行。較短步數可以使用 --steps，例如 --steps 1000。

~~~bash
python train_unrolled.py --validate
python plots.py --examples --training
~~~

第一個指令執行 float64 有限差分與幾何、Adam 小檢查；第二個重畫數值與完整保存訓練圖。少量步數的試跑可直接看自己的 snapshot；完整十張訓練圖使用附帶的六個固定時間點。

## 檔案

- Ensemble_GAN.ipynb：教學流程、表格、17 張嵌圖與執行輸出。
- numerics.py：GAM、GAM-II、MIX、AdaGAN、MADGAN、Message Passing、GoGAN、scalar Unrolled。
- train_unrolled.py：三組真實訓練、可微分 Adam、模型載入與推論。
- plots.py：由數值及原始樣本重畫圖。
- outputs/training-checkpoints.pt：18 個時間點的 G、D、optimizer 與 RNG 狀態。
- outputs/training-streams.pt：共同初始化與評量 noise。
- outputs/training-first-batch.pt：第一批訓練資料，供重算第一步。
- outputs/training-snapshots.npz：所有保存樣本與真實評量資料。
- outputs/training-k0/k1/k2-history.csv：各 25,000 列 loss 與梯度 norm。
- outputs/training-summary.json：各 snapshot 的團計數、距離與條件。
- outputs/notebook-run.json：當次 PARAMS、重載與短計算結果。
- SOURCES.md：原課、演講、九篇原論文與歷史程式連結。
