# 把照片放進 GAN：2017 Feature Representation

解壓後，直接開啟 **gan-feature-representation-2017.ipynb**。完成的 G、E、資料子集與逐張結果都已附上。Notebook 會重算結果、做新的小型更新，並重新產生圖。

## 執行

在這個資料夾建立 Python 環境，安裝依賴：

~~~bash
python -m pip install -r requirements.txt
python run_notebook.py
~~~

也可以用 Jupyter 開啟 Notebook，從上到下執行。完成版有 47 格、23 個程式格與 17 個圖片輸出；作者這一輪在 CPU 上約 15.67 秒，0 errors。它會：

- 從載入的 Generator 和保存的 code，重新計算 200 張圖 × 3 種方法的誤差。
- 重畫 15 張比較圖。
- 固定 G，對 E 做一次 16 張圖的 SGD 更新。
- 對四張圖重新做 20 步 latent 最佳化，使用不同於主比較的學習率 0.03。
- 執行 9 步、另一張圖、另一個方向的命令列範例。
- 計算 InfoGAN 下界、XOR 互資訊、BiGAN 最佳判別器、隨機 ALI 往返、VAE-GAN 梯度與 IAN 局部混合。

新的結果放在 `outputs/notebook-run/`，執行統計放在 `outputs/notebook-execution.json`。

## 自己選圖片與參數

~~~bash
python invert_image.py --test-index 60 --steps 25 --lr 0.05 --init encoder --alpha 1 --direction attribute --output-dir outputs/my-run
~~~

輸出是目標圖、起點重建、反推後重建與沿方向移動後的圖。每張 28×28 PNG 另存，另有 `comparison.png`、`latent-vectors.npz`、`result.json`。

換一組已實際執行的參數：

~~~bash
python invert_image.py --test-index 91 --steps 7 --lr 0.02 --init random --seed 20170516 --alpha -0.5 --direction random --output-dir outputs/changed-run
~~~

| 參數 | 作用 |
|---|---|
| `--test-index` | 附帶 200 張測試圖中的索引，0～199；每 20 張為同一數字 |
| `--image` | 讀自己的圖片，轉成灰階並在需要時縮成 28×28；以白字黑底準備 |
| `--steps`、`--lr` | z 的 Adam 更新次數與學習率 |
| `--init encoder` | 從 E(x) 開始 |
| `--init random` | 從 Gaussian code 開始，隨機性由 seed 決定 |
| `--direction attribute` | 訓練 code 的「8 平均減 3 平均」方向 |
| `--direction random` | 與上述方向等長的固定隨機方向 |
| `--alpha` | 沿方向移動的倍數，可正可負 |
| `--output-dir` | 本次圖片、向量與設定的輸出位置 |

自己的圖片範例：

~~~bash
python invert_image.py --image my-digit.png --steps 40 --lr 0.03 --alpha 0.5 --output-dir outputs/my-image
~~~

## 完成的主實驗

| 項目 | 設定 |
|---|---|
| Generator | 前一份 DCGAN 實驗完成的 2,400-step 模型，759,680 參數 |
| 原 G 訓練 | 8,000 張 MNIST，Adam 0.0002，β=(0.5,0.999)，batch 64，seed 20170421 |
| Encoder | 複製 D 前兩層卷積與 BatchNorm，另建 100 維 head，759,652 參數 |
| E 訓練 | 2,000 步、Adam 0.001、β=(0.9,0.999)、batch 64、seed 20170512 |
| E 選模 | 800 張固定 validation，每 100 步評估，選最低 MSE 的第 2,000 步 |
| 測試 | 原 MNIST test 每類最前面的 20 張，共 200 張 |
| 反推 | 每張一個起點，100 次 Adam z 更新，lr 0.05；G 全程 eval 且固定 |
| loss | 0～1 像素尺度的平均平方差；程式用 `((G(z)-x)/2)**2` |
| 屬性方向 | 769 張 8 的 E-code 平均，減 848 張 3 的平均 |
| 固定展示 | 每類第一張，共十張；所有結果保留 |

訓練與驗證依原 training split 的固定排列切出，索引無重疊。完整來源與索引規則見 `data/provenance.json`。

| 方法 | 200 張平均 MSE |
|---|---:|
| Encoder only | 0.0102092205 |
| Random + 100 | 0.0174019579 |
| Encoder + 100 | 0.0019318241 |

本次 hybrid 對 200/200 張都比另兩條路低。平均值、逐類值與逐張值都在 `results/`；比較圖保留十張預先固定的輸入。

另對 20 張由已知 z 生成的圖反推：像素 MSE 0.000587633、latent MSE 1.838029981、平均 cosine 0.266530186。圖片與向量的復原品質分開記錄。

## 檔案怎麼讀

| 檔案 | 內容 |
|---|---|
| `core.py` | G/E 架構、固定權重、inversion，以及三組數學算例 |
| `train_encoder.py` | E 主訓練、驗證選模、兩種反推、屬性與隨機方向、已知生成目標 |
| `invert_image.py` | 一張圖的可調參數入口 |
| `make_figures.py` | 從保存結果重畫 15 張圖 |
| `fresh_step.py` | E 單步與四張圖的 10-step／0.05 反推 |
| `prepare_data.py` | 從完整 MNIST npz 重建相同子集 |
| `data/mnist-subset.npz` | 訓練、驗證、測試圖片與原資料索引 |
| `weights/` | 原 G/D、完成的 E 以及 G 原訓練紀錄 |
| `results/results.json` | 所有設定、history、逐類與逐張結果 |
| `results/arrays.npz` | 每張圖的 code、各 checkpoint 圖像、編輯結果 |
| `figures/` | 可直接閱讀的 15 張 PNG |
| `SOURCE_NOTES.md` | 原課、論文與實作版本的對照 |

## 完整重訓

~~~bash
python train_encoder.py --steps 2000 --seed 20170512
python make_figures.py
~~~

這會重寫 E 權重與 `results/`，並重做兩種 200 張 × 100 步反推。作者原一輪含主訓練與評估約 174 秒，CPU、2 threads。Notebook 預設載入這份完成結果。

要由原始完整 MNIST 檔重建子集：

~~~bash
python prepare_data.py --data path/to/mnist.npz
~~~

原資料 URL：

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

若指定新的 G，可以傳入 `--gan-weights` 與 `--gan-record`，並依 G 實際架構調整 `core.py`。

## 作者實際環境

Python 3.12；PyTorch 2.15.0+cpu、NumPy 2.5.4、Matplotlib 3.11.2、Pillow 13.0.0、nbformat 5.11.1、nbclient 0.11.0、ipykernel 7.4.0。這些是本次執行紀錄；依賴檔列出程式使用功能所需的版本範圍。

## 原課與論文

- [GAN Feature v3，42 頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20feature%20(v3).pdf)
- [iGAN，2016 v2](https://arxiv.org/pdf/1609.03552v2)
- [IAN，2017 v3](https://arxiv.org/pdf/1609.07093v3)
- [VAE-GAN，ICML 2016](https://proceedings.mlr.press/v48/larsen16.pdf)
- [InfoGAN，2016 v1](https://arxiv.org/pdf/1606.03657v1)
- [BiGAN，2017 v7](https://arxiv.org/pdf/1605.09782v7)
- [ALI，2017 v3](https://arxiv.org/pdf/1606.00704v3)
