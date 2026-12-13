# 2020 HW13：MAML、五步 AdaGrad 與 Reptile

先開 `hw13-meta-2020.ipynb`。前幾格會建立一個真實的五類 task、追蹤 fast weights，再執行短訓練；後半讀取完整訓練的模型與逐張答案，重新計算 120 個測試 task。

## 開始執行

在解壓目錄開終端機：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook hw13-meta-2020.ipynb
```

Linux／macOS 啟動環境使用 `source .venv/bin/activate`。本包實跑環境為 Python 3.12.14、PyTorch 2.15.0+cpu、NumPy 2.5.4；14 個程式格已執行，含 6 張圖。分類訓練入口可加 `--device cuda` 使用可用的 GPU。

Notebook 的短訓練寫入 `results/notebook-quickstart/`。完整訓練模型與記錄已放在 `results/`；改設定時可指定新的 `--output` 目錄，保留前一組供比較。

## 四題怎麼接程式

| 原題 | 入口 | 修改的位置 |
|---|---|---|
| Q1 classification | `p1_classification.py` | `core.adapt` 的 `create_graph=False`，保留 fast weights 到 θ 的直通路 |
| Q1 regression | `p1_regression.py` | 同一個 adapt，改用一階 support gradient |
| Q2 | `p2.py` | 五步 AdaGrad，每個 task 重設 G，累加器的梯度路徑保留 |
| Q3 | `p3.py` | 外層 Adam 的 cosine LR：0.001 → 0.00001 |
| Q4 training | `reptile_train.sh` | task 內交替使用兩組圖片，外層平均參數位移 |
| Q4 testing | `reptile_test.sh` | 載入 model.bin，只對 support 適應再評 query |

`report-template.md` 對應原作業四題的說明、圖與結果；原作業最後交件檔為四份 Python、兩份 shell 和 report.pdf。

## 資料與 split

`data/` 內附目前官方 Colab 指定資料的兩個 cache 與固定 split：

- `images_background.npz`：3,856 個旋轉後類別，各 20 張 28×28 灰階圖；對應 964 個基礎字元的四種旋轉。
- `images_evaluation.npz`：659 類，各 20 張；此下載檔的 evaluation 只有 0°。
- `split.json`：seed 202013，training 3,200 類、validation 656 類。排序類別後用 torch.randperm 切分。

共 90,300 張實際 PNG；資料附帶的 `._*.png` AppleDouble sidecar 已排除。固定 split 中，508 個基礎字元家族同時出現在 training 與 validation 的不同旋轉類別；training 962 個家族、validation 510 個。最後測試使用 evaluation。

這次測試固定 seed 72013，類別排列取 600 類，組成 120 個 task、每 task 五張 query，共 600 個答案；659 類裡其餘 59 類未放進這次完整六批評估。

原片使用另一個 Drive 檔案，畫面顯示 36.1 MB、26 個測試批次，最後為 **2453/2600 = 94.34615384615385%**。目前 Colab 指定檔為 26,414,668 bytes，其保存的第 28 格輸出是 **6/6、0.92 = 552/600**。本包新實跑的原訓練預算 MAML 是 **568/600**。來源與抽題條件分別保留。

### 從官方 PNG 重新準備

包內的 original/Omniglot.tar.gz 是這次使用的原始封裝；也可從 [官方 Colab 指定的 Omniglot.tar.gz](https://drive.google.com/file/d/1FLDrQ0k-iJ-mk8ors0WItqvwgu0w9J0U/view) 重新下載。準備 PNG 目錄與 cache：

```bash
python prepare_data.py "original/Omniglot.tar.gz" "prepared"
```

之後快取在 `prepared/`，原 PNG 在 `prepared/Omniglot/`。分類入口使用 `--data prepared`；原作業 shell 接收 PNG 目錄：

```bash
bash reptile_train.sh "prepared/Omniglot/images_background" "my model"
bash reptile_test.sh "prepared/Omniglot/images_evaluation" "my model"
```

兩個 shell 都以第二個參數當模型目錄，保存／讀取 `model.bin`。可用 `PYTHON` 指定解譯器，例如 Git Bash 中 `PYTHON=".venv/Scripts/python.exe" bash reptile_train.sh ...`。本包已用含空白的 training、testing、model 路徑實際跑過訓練與測試。

## 分類實驗

共同模型為四組 Conv64／BN／ReLU／MaxPool，28→14→7→3→1，接 5 類輸出。BN affine 參數參與內層更新，每次 forward 使用當批統計。初始化 seed 202013，training task seed 202014，validation seed 62013，test seed 72013。

六組各跑 400 outer updates × 8 tasks = 3,200 個 task。固定 validation 80 tasks／400 query；測試 120 tasks／600 query。每組使用最後一次更新的模型。

| 方法 | Inner train/test | Inner LR | 正確數 | Test accuracy | 訓練秒數 |
|---|---:|---:|---:|---:|---:|
| MAML | 1/3 | SGD 0.4 | 527/600 | 87.8333% | 212.1 |
| FOMAML | 1/3 | SGD 0.4 | 345/600 | 57.5000% | 121.1 |
| MAML 五步 SGD | 5/5 | SGD 0.4 | 462/600 | 77.0000% | 767.4 |
| MAML 五步 AdaGrad | 5/5 | AdaGrad 0.1 | 347/600 | 57.8333% | 817.2 |
| MAML outer cosine | 1/3 | SGD 0.4 | 461/600 | 76.8333% | 212.6 |
| Reptile | 5/5 | SGD 0.4 | 452/600 | 75.3333% | 272.7 |

```bash
python run_classification.py --data data --variants maml fomaml maml5 adagrad5 cosine reptile --updates 400 --meta-batch 8
```

各方法結果在 `results/classification/<variant>/`：

- `model.bin`：最後模型。
- `training.json`、`history.json`：設定、訓練量、validation 曲線。
- `test.json`：分母與成績。
- `test_predictions.csv`：全部 600 列，包含 task、類別、support/query 檔名、真實 label、預測。

### 原分類訓練預算

```bash
python run_classification.py --data data --variants maml --updates 800 --meta-batch 32 --eval-tasks 120 --eval-every 100 --output results/reference-budget
```

800×32 = 25,600 task exposures，等於原作業 40 epoch × 每 epoch 20 次 outer update。訓練 inner 一步、測試三步、SGD 0.4、outer Adam 0.001。第 800 次更新的模型答對 **568/600 = 94.6667%**，訓練記錄 1468.5 秒。

本包固定 validation 名單；原 Notebook 的 val_iter 跨 epoch 沿用，用盡才重新洗牌。第 700 次更新 validation 590/600、第 800 次 586/600；test 使用第 800 次模型。Notebook 會實際重新評估這個 checkpoint，對回全部 600 個預測。

## 回歸實驗

模型是 1→40→40→1 的 ReLU MLP。task 振幅 0.1–5、相位 0–2π，x 在 −5 到 5。初始化 seed 130020，training task seed 130021；每 task 五個 support、五個 query，inner SGD 0.01，outer Adam 0.001。

三組各跑 50,000×10 = 500,000 training tasks。一般預訓練每個 task 使用全部十點，整批平均後做一次 Adam step；原示範的預訓練每個 task 會做兩次 Adam step。這裡固定每批一次 outer 更新，便於比較學到的起點。

測試 seed 84013，100 個新 task、每 task 十個 support，三組都用 SGD 0.01 適應，在 201 點 query grid 評分。

| 起點 | 0 步 MSE | 1 步 | 5 步 | 10 步 |
|---|---:|---:|---:|---:|
| MAML | 4.323279 | 0.850937 | 0.311388 | 0.267683 |
| FOMAML | 4.348326 | 0.839938 | 0.334632 | 0.267911 |
| 一般預訓練 | 4.310657 | 4.305806 | 4.291606 | 4.283628 |

```bash
python run_regression.py --variants maml fomaml pretrain --updates 50000 --meta-batch 10
```

完整預算在 `results/regression/`，每組包含 model.bin 與 results.json；後者含 100 個 task 的逐步 MSE、固定前四個 task 的 support 與完整曲線。三組 CPU 記錄約 879.9、561.5、301.3 秒，當時三個單執行緒程序同時執行。

先前 2,000×10 的結果完整保存在 `results/regression-short/`；其一步 MSE 為 2.739469、3.301297、4.275643。本包兩張回歸圖都使用完整 50,000 次更新的模型。

## 重算機制與畫圖

```bash
python mechanisms.py
python inspect_episode.py
python plot_results.py
```

`mechanisms.py` 可重算純量 MAML/FOMAML（外層梯度 1.98／2.2）、clone 連結，以及五步 AdaGrad 完整微分對有限差分。AdaGrad 使用 `sqrt(G + 1e-8)`，每個 task 的 G 從零開始，步與步之間保留計算圖。

`inspect_episode.py` 使用短預算 MAML，繪出固定 task 0。再保持第一張 query 和模型參數不變，只換其他四張 query，第一類機率由 0.855234 變成 0.818546，直接呈現當批 BN 的影響。

六張圖在 `figures/`。Notebook 會呈現同一組圖，也保留完整數值輸出。

## 原始來源

- [官方課表 HW13](https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php)
- [作業說明影片](https://www.youtube.com/watch?v=JtUMoR4CQEI)
- [回歸示範影片](https://www.youtube.com/watch?v=CzkuNX5Ijdk)
- [分類示範影片](https://www.youtube.com/watch?v=kqu3S7M_esE)
- [作業投影片](https://docs.google.com/presentation/d/1nqZBCsDWbq-a892py5LoqESNkUCRMFvIc_q2iaAxD_w/edit)
- [Regression Colab](https://colab.research.google.com/drive/1MFJwRdOTefd6UOYRsNjdc7BWuB7Qe3lY)
- [Classification Colab](https://colab.research.google.com/drive/1OcF5TQCCd7WNK0cbXyzYxAzWpMKW_r8B)
- [MAML 論文](https://arxiv.org/abs/1703.03400)
- [How to train your MAML](https://arxiv.org/abs/1810.09502)
- [Reptile 論文](https://arxiv.org/abs/1803.02999)

`original/` 附兩份官方 Notebook、12 頁作業 PDF、11 頁分類示範 PPTX 與原始 Omniglot.tar.gz。原 Notebook 的資料連結、既有輸出與程式保留，方便和可執行的跟做包逐段對照。
