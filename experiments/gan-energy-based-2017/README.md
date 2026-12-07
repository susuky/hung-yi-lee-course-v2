# 把 Energy-based GAN 的每一步算出來

先打開 `Energy_Based_GAN.ipynb`。前半用很小的數字拆解能量、margin、pulling-away、Loss-sensitive GAN 與 BEGAN；後半載入已完成的三種 GAN，讓你直接比較樣本、能量地形和模式比例。Notebook 已附執行結果，重新執行時會產生 23 張圖。

## 開始跟做

在解壓後的 `gan-energy-based-2017` 資料夾開啟終端機：

```bash
python -m pip install -r requirements.txt
jupyter lab Energy_Based_GAN.ipynb
```

選 Python kernel，執行 Run All。也可以直接執行：

```bash
python run_notebook.py
```

本次執行環境為 Python 3.12、PyTorch CPU。原版 Notebook 共 43 格，其中 22 格為程式；實際執行 22 格、23 張內嵌圖、零錯誤。完整輸出保存在 `outputs/notebook-results.json`，執行紀錄在 `outputs/notebook-execution.json`。

## 建議的閱讀順序

1. 先算 structured perceptron 的三個候選，看共享權重如何改變所有分數。
2. 把同一個殘差 [3,4] 分別算成 L2、L1、平方和、MSE、MAE，接著追一輪 D/G 更新。
3. 把 margin 從 2 改成 1，觀察 hinge 啟動條件、D 梯度和後續 G 梯度。
4. 算四個位置的最佳能量，再算平行、反向、垂直表示的 pulling-away。
5. 逐輪讀 MAGAN 的三個條件，對照 v1 與 v3 在相等時的處理。
6. 算框的 IoU、距離 margin、BEGAN 的六步回饋，以及兩個能量統計反例。
7. 載入 12 組模型快照，重算每一個生成點的位置與模式計數。
8. 從三個第 0 步權重及已存 optimizer state，實際重做各自第一步更新。

## 改參數後要看哪裡

Notebook 前面的 `PARAMS` 集中放手算參數。更改後從這一格往下執行，數字、表格與對應圖都會重算。

| 參數 | 可以試的值 | 接著看 |
|---|---|---|
| `residual` | `[1.0,2.0]` | 五種能量、複製座標後的尺度 |
| `margin` | `1.0` | hinge、D/G 第一輪、最佳能量 |
| `scalar_a`, `scalar_real`, `scalar_fake` | `0.4`, `1.2`, `2.5` | 初始重建器、真實值、生成值與完整一輪更新 |
| `pt_embeddings` | 三個不同的非零二維向量 | PT、解析梯度、中央差分與 autograd |
| `magan_initial_margin` | `4.0` | 哪幾輪滿足三個條件 |
| `magan_real`, `magan_fake` | 修改某一輪的能量 | 該輪與後續的三條件、margin 軌跡 |
| `gamma` | `0.8` | BEGAN 目標能量比例、k 的方向 |
| `control_gain` | `0.05` | 同一誤差下 k 的更新幅度 |
| `za`, `zb`, `interpolation_steps` | `-2.0`, `0.5`, `7` | latent 插值與輸出端直接插值 |

後半的神經網路使用保存的 seed 2017 訓練結果；其設定完整列在 `outputs/training-config.json`。前面的 `PARAMS` 控制手算例子，後半的網路設定由儲存的訓練紀錄載入。

## 三種 GAN 真的做了哪些訓練

每個方法各訓練 4,096 次對抗更新，共 12,288 次。真實資料為八個等量高斯群，每群 256 點；群中心位於半徑 2 的圓上，每個座標的標準差為 0.08。G 與 AE 的初始權重、資料順序、兩條 latent 抽樣序列都保存在包內。

- G：2→64→64→2，共 4,482 個參數。
- AE：2→64→32→1→32→64→2，共 4,611 個參數。
- 能量：每個樣本的 Euclidean L2 重建範數，再取 batch 平均。
- EBGAN、MAGAN：先用真實資料預訓練 AE 32 步，延續其 optimizer state；初始 margin 約 1.493654251。
- MAGAN：採 v3 Algorithm 1 的三個條件；逐 epoch 計算，256 輪內共改變 margin 64 次。
- BEGAN：γ=0.5、λk=0.001、k0=0；兩個梯度使用同一個更新前狀態，再更新參數與 k。
- 保存步數：0、256、1,024、4,096。每次都用同一批 4,096 個 latent 評估。

`README-training.md` 把更新順序、數據檔欄位、API 和每張圖的讀法展開。Notebook 每次重新執行會載入這些權重重算樣本，並重做三種方法的第一步；完整訓練由下列指令啟動：

```bash
python train.py --output-dir outputs-new-run
```

新訓練輸出寫進指定的新資料夾。若只想從已存資料重畫八張訓練圖：

```bash
python train.py --plot-only
```

## 看結果時，把位置、距離與能量放一起

模式編號是 0–7。每個生成點先找最近的真實群中心；距離在 0.24 以內才記入「靠近該群」的計數。所有點都有最近中心，而近群計數只累計落在八個圓內的點。

| 方法，第 4,096 步 | 距離最近中心 ≤0.24 | 有近群樣本的中心數 | 平均最近中心距離 |
|---|---:|---:|---:|
| EBGAN | 497/4,096，12.133789% | 4 | 0.522233 |
| MAGAN | 0/4,096 | 0 | 3.445753 |
| BEGAN | 0/4,096 | 0 | 0.291829 |

BEGAN 第 1,024 步的 4,096 點全部靠近 mode 3，也就是第四個中心；第 4,096 步仍集中在同一方向，位置已移到 0.24 圓外。這兩次快照的 `M_eval` 分別約 1.098116、0.145256。對照 `training-distances.png` 的放大圖，可以直接看見位置的改變。

`M_eval` 使用全部 2,048 個真實點和固定 4,096 個生成點計算。CSV 每步的 `M_global` 使用該步更新前的 batch；Notebook 把兩種計算範圍各自標清楚。

全範圍散點圖保留所有點；放大圖固定看 ±2.6，並列出落在畫面之外的點數。能量圖的 12 格共用線性色階，方便跨時間比較。

## 檔案怎麼用

| 檔案 | 內容 |
|---|---|
| `numerics.py` | 20 組手算例子的可執行函式 |
| `plots.py` | 15 張數值示意圖 |
| `verify_numbers.py` | 以另一種算法核對算例 |
| `train.py` | 三種模型、訓練、載入權重與八張訓練圖 |
| `outputs/training-checkpoints.pt` | 12 個模型快照，含 optimizer state |
| `outputs/training-streams.pt` | 真實資料、初始權重、資料順序與 latent 序列 |
| `outputs/training-snapshots.npz` | 保存的樣本、能量網格、距離與模式分配 |
| `outputs/training-*-history.csv` | 每步更新的損失、能量與控制值 |
| `outputs/training-magan-epochs.csv` | 256 輪的三條件檢查與 margin |
| `sources/` | 原課 PDF/PPTX、文字與備註、動畫、五份當時版本論文 |

完整來源對照見 `SOURCES.md`。本次八團二維實驗與手算皆為配合講義新寫的例子；原課的人臉、狗圖、toy 地形和論文實驗在講義中逐圖連回原頁。
