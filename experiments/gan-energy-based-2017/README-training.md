# 八團資料上的 EBGAN、MAGAN、BEGAN

三個 generator 從同一份權重出發，拿到相同的真實批次與 latent 序列。這樣可以直接追蹤：固定 margin、逐步降低 margin，以及更新 k，分別怎麼改變 autoencoder 的能量地形與生成點。

## 這次先固定的設定

| 項目 | 設定 |
|---|---|
| Seed | 2017，整組實驗使用一次 |
| 真實資料 | 8 個等量二維高斯團，每團 256 點，共 2,048 點 |
| 團中心 | 半徑 2 的圓，角度依序為 0、45、90、…、315 度 |
| 團內擾動 | 每個座標獨立取標準差 0.08 的高斯分布 |
| Latent | 2 維，每個座標均勻取自 [-1,1] |
| Generator | 2 → 64 → 64 → 2；兩個隱藏層用 ELU，輸出線性 |
| Autoencoder | 2 → 64 → 32 → 1 → 32 → 64 → 2；瓶頸及輸出線性，其餘隱藏層 ELU |
| 能量 | 每個樣本的 Euclidean residual norm：‖AE(x)−x‖₂，再取批次平均 |
| Optimizer | Adamax，learning rate 0.0005，betas=(0.5,0.999)，epsilon=1e−8，weight decay=0 |
| 批次 | 128；每 epoch 16 批 |
| 更新次數 | 各 4,096 次 D 更新及 4,096 次 G 更新，共 256 epochs |
| 預訓練 | EBGAN、MAGAN 各做 2 epochs、32 次真實資料重建更新；BEGAN 從共同初始權重直接開始 |
| 評估 latent | 固定 4,096 組，四個階段及三種方法都用同一份 |
| 保存階段 | 對抗更新第 0、256、1,024、4,096 步 |
| BEGAN 控制 | γ=0.5、λk=0.001、k₀=0，k 每步裁切到 [0,1] |
| CPU | 2 個運算執行緒、1 個 interop 執行緒 |

這裡的共同網路、二維資料與 Adamax 設定是為講義安排的比較條件。原 EBGAN、MAGAN、BEGAN 論文中的影像網路、optimizer 與訓練長度另見原文。這組結果要讀的是同一組條件下各控制方式的實際軌跡。

```powershell
.qa\torch-env\Scripts\python.exe -u -X utf8 experiments/gan-energy-based-2017/train.py
```

`train.py` 把所有隨機抽樣先寫入 `outputs/training-streams.pt`，接著依 EBGAN、MAGAN、BEGAN 順序各跑一次。三組重用：

- 相同的 G 與 AE 初始 state dict。
- 相同的兩個預訓練排列；BEGAN 沒有預訓練。
- 相同的 256 個真實資料排列。每個 epoch 恰好用完 2,048 點。
- 相同的 D latent 與 G latent 序列。D、G 在同一步使用不同批 latent；跨方法的同一角色則讀取相同批次。
- 相同的固定評估 latent。

EBGAN 與 MAGAN 預訓練的 Adamax 狀態會接著用於對抗訓練。第 0 步保存的是各方法開始對抗訓練時的狀態：兩者的 AE 已預訓練，BEGAN 的 AE 則保持共同初始權重；三者的 G 都還沒有更新。

## 每一步實際做什麼

### EBGAN：固定住初始 margin

預訓練結束後，先把全部 2,048 個真實點送進 AE，以平均能量設定 margin。之後 4,096 步沿用這個值。

1. 以當前 G 生成 D 的假樣本，將假樣本 detach。
2. 計算 `mean(E(real)) + mean(relu(m−E(fake_D)))`，更新 D。
3. 取另一批 latent，經過 G 與剛更新的 D，最小化 `mean(E(fake_G))`，更新 G。

hinge 逐樣本計算，再取平均。某個假點的能量高於 margin 時，該點的 hinge 梯度為零；仍在 margin 下的假點繼續影響 D。

### MAGAN：每個 epoch 檢查三個條件

預訓練與初始 margin 設定跟 EBGAN 相同。批次中的 D、G 順序也相同。每個 epoch 的 16 批結束後，依 MAGAN v3 Algorithm 1 檢查：

1. 這個 epoch 的 meanReal < 目前 margin。
2. meanReal < 這個 epoch 的 meanFake。
3. 前一個 epoch 的 meanFake ≤ 這個 epoch 的 meanFake。

三個條件同時成立，才把 margin 改成這個 epoch 的 meanReal。前一個 meanFake 初值為正無窮，因此第一個 epoch 的第三個條件為 false；之後每個 epoch 都更新前一個 meanFake。

meanReal 累積的是各批 **D 更新前**的真實能量。meanFake 累積的是各批 **D 已更新、G 尚未更新**時的 G loss。兩者各包含 2,048 個樣本，使用平均值與原 Algorithm 1 的總和比較有相同結果。

版本請一起看：講義引用的 margin 70／30 圖出現在 [MAGAN v1](https://arxiv.org/pdf/1704.03817v1) p.4；v1 的第三條件是嚴格小於。這次訓練跟隨 [MAGAN v3](https://arxiv.org/pdf/1704.03817v3) p.3 Algorithm 1，使用小於或等於。兩個連續 epoch 的 meanFake 剛好相等時，兩版會做出不同判斷。

`training-magan-epochs.csv` 保存全部 256 次檢查的三個布林值、舊 margin、新 margin，以及每個平均能量。第一列的 previous_fake 留空，另外以 previous_fake_initially_infinite=true 記錄正無窮初值。

### BEGAN：先用同一狀態算兩個梯度，再更新 k

BEGAN 使用當前 k 計算：

- D loss = meanReal − k × meanFakeD。
- G loss = meanFakeG。
- balance = γ × meanReal − meanFakeG。
- Mglobal = meanReal + |balance|。

實際順序如下：

1. 用更新前的 G、AE、k 計算 D loss，回傳 D 的梯度。
2. 保持權重不動，以 G 的另一批 latent 計算 G loss，回傳 G 的梯度。
3. 執行一次 D optimizer step，再執行一次 G optimizer step。
4. 使用步驟 1、2 已保存的更新前能量，令 k ← clip(k + λk × balance, 0, 1)。

因此這裡的 Mglobal 與 k 更新使用同一輪更新前的 real 與 fakeG 能量，沒有把更新後的 AE 或 G 混進這一輪統計。兩個 latent 批次都已保存。

三種方法的 G 更新都會穿過 AE 的輸入端求梯度。程式暫停累積 AE 參數的梯度，但保留 G → AE(G(z))−G(z) → 能量這條路徑；residual 中直接減去 G(z) 的那條路徑也會參與。

## 從權重重現圖上的點

在實驗目錄啟動 Python 或 Notebook：

```python
from train import load_checkpoint, load_training_streams, generate_samples, energy

models = load_checkpoint("MAGAN", step=4096)
G = models["generator"]
AE = models["autoencoder"]
print(models["metadata"])

# 使用原來保存的 4,096 組 latent；只做前向推論。
points = generate_samples("MAGAN", step=4096)

# 也可指定自己的 latent，形狀為 (N, 2)。
points_custom = generate_samples("MAGAN", z=[[0.0, 0.0], [0.5, -0.5]])
```

`load_checkpoint` 的回傳 dict 固定有三個鍵：

| 鍵 | 內容 |
|---|---|
| generator | 已載入權重且切到 eval 的 Generator |
| autoencoder | 已載入權重且切到 eval 的 Autoencoder |
| metadata | algorithm、step、config、margin、k、pretrain_updates |

`generate_samples` 回傳 float32 NumPy 陣列。兩個函式都接受 `output_dir=...`，可從另一個解壓目錄讀取權重。`load_training_streams()` 會讀回真實資料、團標籤、共同初始權重、所有批次排列、兩組訓練 latent 與固定評估 latent。

## 圖上的計數怎麼讀

每個生成點都先指派給距離最近的團中心。`nearest_center_counts` 的八格一定加總成 4,096；距離中心很遠的點也會有一個最近中心。

再把距離 ≤ 3×0.08=0.24 的點留下，得到 `within_3sigma_counts`。這八格的總和是確實落入八個小圓的點數。中心彼此的距離大於 0.48，小圓不會重疊。二維各向同性高斯落入半徑 3σ 圓內的理論機率是 1−exp(−9/2)，約 98.89%。

`modes_with_at_least_one_near_sample` 計算至少有一點進入小圓的團數；點數柱狀圖則可繼續看出各團有多少樣本。最近中心距離另保存全部 4,096 個值，以及平均數、中位數、90/95 百分位數與最大值。

全範圍散點圖涵蓋真實資料與三種方法全部四個保存階段的生成點；正文能量圖使用 ±2.6 的局部網格，完整範圍能量網格另存於 NPZ。CDF 圖的全範圍面板包含所有距離；放大面板用來觀察 0.24 附近。

## 產物

| 檔案 | 內容 |
|---|---|
| training-config.json | 執行前固定的設定 |
| training-streams.pt | 資料、初始權重與所有共用抽樣 |
| training-checkpoints.pt | 12 個階段的 G／AE／optimizer state dict、margin、k |
| training-snapshots.npz | 12 組生成點、各點距離／指派、real/fake 能量、共同網格與能量地形 |
| training-metrics.json | 四階段指標、執行環境、更新語意、權重重載結果 |
| training-history.csv | 全部 12,288 次對抗更新的能量、loss、控制量 |
| training-ebgan-history.csv | EBGAN 的 4,096 步 |
| training-magan-history.csv | MAGAN 的 4,096 步 |
| training-began-history.csv | BEGAN 的 4,096 步 |
| training-ebgan-pretrain.csv | EBGAN 的 32 次真實資料預訓練 |
| training-magan-pretrain.csv | MAGAN 的 32 次真實資料預訓練 |
| training-magan-epochs.csv | MAGAN 的 256 次 margin 條件檢查 |

## 原文

- [Energy-based Generative Adversarial Network](https://arxiv.org/pdf/1609.03126v4)，方法 p.2–5、AE／實驗細節 p.14。L2 residual norm 與固定 margin 的 hinge 依此實作，未加入 pull-away term。
- [MAGAN v3](https://arxiv.org/pdf/1704.03817v3)，p.2–4，Algorithm 1。預訓練、初始 margin 與三條件更新依此實作。
- [MAGAN v1](https://arxiv.org/pdf/1704.03817v1)，p.4 的 margin 70／30 圖與嚴格小於版本。
- [BEGAN: Boundary Equilibrium Generative Adversarial Networks](https://arxiv.org/pdf/1703.10717v3)，p.2–5。k 更新、γ、Mglobal 與更新前統計依此實作。

本機原文：`sources/papers/gan2018-ebgan-v4.pdf`、`sources/papers/20261121-magan-v1.pdf`、`sources/papers/20261121-magan-v3.pdf`、`sources/papers/20261121-began-v3.pdf`。逐頁文字為 `sources/text/20261121-ebgan-primary-*.json`。

## 這次 seed 2017 的結果

原始執行完成於 60.595 秒，共 12,288 次對抗更新。G 有 4,482 個參數，AE 有 4,611 個參數。12 個保存階段全部重新載入權重，4,096 個固定 latent 的輸出與原先保存陣列逐值差為 0。

| 方法 | 最終 real energy | 最終 fake energy | 距離 ≤0.24 的點 | 至少有一個近點的團 | 最近中心平均距離 |
|---|---:|---:|---:|---:|---:|
| EBGAN | 0.781615 | 1.088731 | 497/4096（12.1338%） | 4 | 0.522233 |
| MAGAN | 0.250010 | 0.322136 | 0/4096（0.0000%） | 0 | 3.445753 |
| BEGAN | 0.130525 | 0.079993 | 0/4096（0.0000%） | 0 | 0.291829 |

EBGAN 的 margin 固定為 1.4936542511。MAGAN 共降低 margin 64 次，最後是 0.2635889063。BEGAN 最終 k=0.1135104082。

BEGAN 第 1,024 步，4,096 點全在 mode 3 的半徑 0.24 圓內；mode 編號從 0 開始，mode 3 是第 4 個中心，角度 135°。到第 4,096 步，最近中心仍全是 mode 3，但點群移到圓外，平均距離為 0.291829。

| BEGAN 保存階段 | 全資料／固定 latent 評估的 M_global | 圓內點數 | 最近中心指派 |
|---|---:|---:|---|
| 1,024 | 1.098115921 | 4,096/4096 | 全部 mode 3 |
| 4,096 | 0.145255879 | 0/4096 | 全部 mode 3 |

上表用各保存階段的 AE／G，重新計算全部 2,048 個 real 與固定 4,096 個 fake 的平均能量；JSON 欄位是 `M_global_eval` 與 `balance_eval`。逐批曲線的 `M_global` 則使用該批更新前的 128 個 real 與 128 個 fakeG。讀 BEGAN 的變化時，可以把 M、圓內比例及八格點數一起看：這次 M 下降，同時點群集中在一團，且後來移出小圓。

MAGAN 最後的生成點全被指派給 mode 5，平均距離 3.445753；全範圍圖能看到點群實際在八團之外。EBGAN 最後有 497 點落入四個小圓，八格近點數依序為 `[147,0,18,159,0,0,173,0]`。四個指定階段和所有更新都保存在下載包。

### 重新畫圖

```powershell
.qa\torch-env\Scripts\python.exe -u -X utf8 experiments/gan-energy-based-2017/train.py --plot-only --figure-dir assets/figures/gan-energy-based-2017
```

這個命令只載入保存的權重／陣列，輸出同名 PNG 與 lossless WebP。全範圍 x/y 為 ±18.686481；放大版 x/y 為 ±2.6，每格標出窗外點數。能量圖另用 161×161 的 ±2.6 網格，12 格共用同一個線性色階；原全範圍能量網格也保留在 NPZ。

| 圖名（training- 前綴） | 內容 |
|---|---|
| data | 原始八團、mode 0..7、半徑 0.24 圓與每團256點 |
| samples-full | 三種方法×四個階段，包含所有生成點 |
| samples-zoom | ±2.6 放大與窗外點數 |
| energy-surfaces | 12 個保存階段在真實團附近的 AE 能量 |
| histories | 每步原始能量／loss與16步平均 |
| controls | EBGAN／MAGAN margin、BEGAN k與逐批M |
| mode-counts | 最終最近中心指派與圓內點數分開列示 |
| distances | 最終距離CDF與BEGAN1024／4096的mode 3局部 |
