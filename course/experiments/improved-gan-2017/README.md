# Improved GAN 跟做

對應李宏毅 MLDS 2017 Spring，2017-05-05 的 Improved Generative Adversarial Network：
https://www.youtube.com/watch?v=KSN4QYgAtao

## 從哪裡開始

在這個資料夾開啟 companion.ipynb，依序執行 20 個 code cells。Notebook 已附執行輸出與 8 張結果圖。

環境需要 Python 3.10 以上。建立自己的 Python 環境後執行：

~~~bash
python -m pip install -r requirements.txt
~~~

Notebook 可由 Jupyter 或支援 ipynb 的編輯器開啟。所有二維資料都由程式產生，權重、資料座標與結果已包含在 outputs。

## 重新執行

只重新計算公式、配對/循環更新與保存模型的輸出：

~~~bash
python reproduce.py
~~~

把三組固定 critic 與 generator 訓練全部重跑：

~~~bash
python reproduce.py --train
~~~

只執行各部分：

~~~bash
python mechanics.py
python image_objectives.py
python train.py
python plots.py
~~~

train.py 預設是固定 critic 各 6,000 步，joint generator 5,000 步（每步 5 次 critic）。
可以指定自己的實驗預算：

~~~bash
python train.py --fixed-steps 6000 --joint-steps 5000
~~~

重跑會更新本資料夾 outputs 的對應實驗結果。修改步數後，結果圖與數值跟著新設定更新。

## 檔案與閱讀順序

| 檔案 | 內容 |
|---|---|
| mechanics.py | 九組可重算的數學機制 |
| train.py | 固定 critic 與 joint 八群高斯的完整訓練 |
| plots.py | 從保存的固定實驗座標重畫曲面與梯度分布 |
| image_objectives.py | 配對影像與兩循環影像的完整更新步驟 |
| reproduce.py | 重算數學、更新步驟與模型輸出 |
| companion.ipynb | 把上述步驟接起來的繁中跟做 |
| outputs/*-critic.pt | 三個已訓練 critic 的權重 |
| outputs/joint-models.pt | 已訓練的 generator 與 critic |
| outputs/fixed-study.npz | 固定資料、插值點、曲面、權重值與梯度長度 |
| outputs/joint-study.npz | 固定雜訊、群中心、四階段生成結果與最近群距離 |

## 這次實際執行的設定

### 固定生成器的 critic 比較

真資料是八群高斯：官方 toy 程式的八個中心在半徑 2 的圓周上，單軸標準差 0.02，再把全部座標除以 1.414。假資料固定為真資料加 N(0,I)。

三組 critic 都是 2→64→64→64→1，共 8,577 個參數；初始權重與資料批次相同。
每組 6,000 步、batch 256、RMSprop 1e-4；約束分別為 clip ±0.01、clip ±0.1、GP λ=10。

| 約束 | 平均輸入梯度長度 | 真減假 gap | 參數位於裁剪邊界 |
|---|---:|---:|---:|
| clip ±0.01 | 0.0005146951 | 0.0002612870 | 92.12% |
| clip ±0.1 | 4.4154329300 | 1.8266286850 | 73.66% |
| GP λ=10 | 1.0217096800 | 0.5465424061 | 未做裁剪 |

分數差要連同函數梯度尺度閱讀；三個 raw gap 的尺度不同。

### 交替訓練 generator

同樣八群資料，G 與 D 各三個64單元隱藏層，雜訊維度2。
Adam 1e-4、β=(0.5,0.9)、batch256、λ=0.1、每5D更新做1G更新。
總共5,000G與25,000D；原執行CPU2threads約110秒。

固定4,096個生成點在八個最近群的數量為：
516、478、514、498、510、515、531、534。

距離中心小於3×(0.02/1.414)者占58.91%，最近中心距離中位數0.0323797。
八群位置都有覆蓋，仍有較散的點和群間連接；圖中保留完整結果。

### 配對與循環影像

兩張16×16合成條紋圖，使用小型卷積網路各跑三步：
paired_step 採 non-saturating cGAN + 100×L1；
cycle_step 採兩個LSGAN generator項 + 10×兩個L1 cycle，兩個D各有history pool。
它們用來閱讀實際loss與梯度路徑。原論文的U-Net、ResNet與影像結果在講義中另列。

## 原課與論文版本

原課日期為2017-05-05。
WGAN 使用2017-03-09 v2；Improved WGAN 使用2017-03-31 v1；pix2pix使用2016-11-21 v1。
這樣可以對照當時的 Adam β1=0.5、GP配置與原碼。
官方toy程式的GP λ=0.1、語言程式每輪10次critic，也各自記錄。

- f-GAN：https://arxiv.org/abs/1606.00709
- WGAN v2：https://arxiv.org/abs/1701.07875v2
- Improved WGAN v1：https://arxiv.org/abs/1704.00028v1
- 官方WGAN-GP程式：https://github.com/igul222/improved_wgan_training
- pix2pix v1：https://arxiv.org/abs/1611.07004v1
- 官方pix2pix Lua程式：https://github.com/phillipi/pix2pix
- CycleGAN v1：https://arxiv.org/abs/1703.10593v1
- DiscoGAN v1：https://arxiv.org/abs/1703.05192v1
