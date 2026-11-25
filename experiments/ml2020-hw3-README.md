# ML2020 HW3：CNN 跟做包

從真實 Food-11 照片開始，完成讀圖、模型訓練、參數量比較、混淆矩陣、模型讀回與 CSV。Notebook 已在 CPU、PyTorch 2.15.0+cpu 執行全部 18 個程式格。

## 開始

在解壓後、含有 `experiments` 的根目錄執行：

```bash
python -m pip install -r experiments/ml2020-hw3-requirements.txt
```

包內附這次訓練出的四層 CNN 權重，以及取自 validation 的 11 張 CSV 演練照片。先跑一次讀回與輸出：

```bash
python experiments/ml2020_hw3_cnn.py test experiments/results/ml2020-hw3-cnn/csv-demo predict-demo.csv --checkpoint experiments/ml2020-hw3-model/model.pt
bash experiments/hw3_test.sh experiments/results/ml2020-hw3-cnn/csv-demo predict-shell.csv
```

Windows 的第二行可在 Git Bash 執行。若 Bash 的 `python` 與安裝套件的 Python 不同，先設定 `HW3_PYTHON` 為該 Python 的完整路徑。演練照片的原始檔名保存在 `csv-demo/filename-map.json`。

## 下載訓練資料與跑五組比較

```bash
python experiments/ml2020_hw3_cnn.py download --out data
python experiments/ml2020_hw3_cnn.py demo --data-dir data/food-11 --epochs 12
jupyter lab experiments/ml2020-hw3-cnn-follow-along.ipynb
```

下載約 1.16 GB。資料連結來自 2020 HW5 官方 Colab 連出的 Python 教學倉庫，內含 training 9,866 張、validation 3,430 張，以及 evaluation 3,347 張。跟做實驗使用 training／validation；CSV 演練另外從 validation 複製 11 張，完整保留檔名對照。

2020 HW3 的正式介面使用數字檔名的 `testing`。手邊若有當年作業的完整資料，把含 `training`、`validation`、`testing` 的資料夾交給下方 train／test 命令即可。

五組預設各取每類 training 30 張、validation 20 張，使用同一份檔名清單與 seed 2020，跑 12 epochs：
- 四層 CNN：70,791 個參數。
- 兩層 CNN：71,115 個參數。
- DNN：70,943 個參數。
- 四層 CNN，保留 0–255 像素。
- 四層 CNN，0–1 像素加水平翻轉與 ±15° 旋轉。

Notebook 第一格可改 `DATA_DIR`、`EPOCHS`、`TRAIN_PER_CLASS`、`VAL_PER_CLASS` 與 `SEED`。每類數量設 0 會使用該 split 全部照片。已有資料可直接改 `DATA_DIR`，或設定環境變數 `HW3_DATA_DIR`。修改外部 Python 後，先重跑第一格的 `importlib.reload`，再跑後續格子。

## 跑官方五層架構

`OriginalClassifier` 保留官方 Notebook 的 128×128 輸入、五層 Conv＋BN＋ReLU＋Pool、三層 Linear，共 12,833,803 個可訓練參數。

```bash
python experiments/ml2020_hw3_cnn.py train data/food-11 --model original --epochs 30 --batch-size 128 --out my-hw3-model
```

會用 validation 選出 accuracy 最高的 checkpoint，同分時保留較早的 epoch。選好設定後，把 training 與 validation 合併、重新初始化模型，固定訓練 30 輪：

```bash
python experiments/ml2020_hw3_cnn.py train data/food-11 --model original --epochs 30 --batch-size 128 --combine-train-validation --out my-hw3-refit
```

合併後的 13,296 張都參與訓練，這段直接回報 training loss。可用 `--device cuda` 選擇已安裝 CUDA 版 PyTorch 的 GPU。

## 正式 testing 介面

```bash
python experiments/ml2020_hw3_cnn.py test "my food data" "output/predict.csv" --checkpoint my-hw3-refit/model.pt
```

`my food data/testing` 裡放原年度數字檔名照片。輸出標頭為 `Id,Category`，Id 取自每張照片的數字檔名，預測類別範圍 0–10。路徑有空格時加引號。

2020 指定的 shell 介面：

```bash
bash experiments/hw3_train.sh "my food data"
bash experiments/hw3_test.sh "my food data" "output/predict.csv"
```

`hw3_train.sh` 預設用原五層架構、30 epochs、batch 128，把模型存到 `experiments/ml2020-hw3-model/model.pt`。可設定 `HW3_EPOCHS`、`HW3_BATCH_SIZE`、`HW3_DEVICE`、`HW3_THREADS`、`HW3_MODEL_DIR` 或 `HW3_PYTHON`。

`hw3_test.sh` 預設讀包內模型；改用自己的權重時設定 `HW3_CHECKPOINT`。若該路徑沒有檔案，腳本會用 `HW3_MODEL_URL` 下載你訓練好的權重再推論。

## 輸出在哪裡

命令列五組實驗輸出在 `experiments/results/ml2020-hw3-cnn`，Notebook 在 `experiments/results/ml2020-hw3-cnn-notebook`。每組都有 `model.pt` 和 `results.json`；總表是 `suite.json`。圖表寫入 `assets/figures/ml2020-hw3-cnn`，由實測資料動態產生。

原範例使用 OpenCV BGR，這份跟做使用 PIL RGB並重新訓練；模型設定把通道順序存成 RGB。Epoch loss 改為逐批乘回實際筆數再除以總筆數。官方 `model_best` 是合併資料後重新建立的模型，跟做版另示範 validation 選 checkpoint 的流程。

## 2020 作業與來源

官方課表列截止日 4/30；原年度套件表用 Python 3.6.8、PyTorch 1.2.0。繳交 `report.pdf`、`hw3_train.sh`、`hw3_test.sh`、其餘 Python 檔與腳本可取得的自己訓練模型。報告工作稿見 `ml2020-hw3-report-template.md`。作業禁止上傳資料集；若結果無法重現，該份作業的 Kaggle 分數不列入計算。

- 課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php
- 影片：https://youtu.be/L_ebtE4qk14
- 作業投影片：https://docs.google.com/presentation/d/1_6TJrFs3JGBsJpdRGLK1Fy_EiJlNvLm_lTZ9sjLsaKE/edit
- 原 Notebook：https://colab.research.google.com/drive/16a3G7Hh8Pv1X1PhZAUBEnZEkXThzDeHJ
- 可取得的資料連結出處：https://github.com/leo19941227/MLHW4-Explainable
- Food-11 類別定義：https://www.epfl.ch/labs/mmspg/downloads/food-image-datasets/
