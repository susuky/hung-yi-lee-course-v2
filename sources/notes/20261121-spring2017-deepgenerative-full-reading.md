# 2017 Deep Generative Model：閱讀路線

先沿講義看完整課堂，再從下面的問題進原文。頁碼一律指 PDF 頁；Bowman 另外列印刷頁碼。

## 原課的兩次上課

- [完整錄影](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/GAN.mp4)：131:12.052245。0–66:46 為第一次，66:48 起為第二次；中間有兩秒切換。
- [官方 v3 投影片](../pdf/ml2017-gan-v3.pdf)：70 頁，全文與全部原頁 contact sheet 已讀。
- [官方 PPTX](../pptx/ml2017-gan-v3-pptx.pptx)：70 張，22 份非空備註中有 19 份實質內容。
- 全片以 OpenAI Audio API、gpt-transcribe 轉錄，共 22 段。每段完整閱讀，逐段對應到講義；73 張採用原幀均原尺寸檢視。

第一堂的主線是「像素接龍 → VAE 的 code 與噪聲 → GAN 交替學習」。第二堂先回到 GMM、likelihood、ELBO，再接 WGAN、文字生成、條件生成與影像轉換。投影片的數學頁在第二堂才展開，正文保留這個上課順序。

## 原始資料

官稿第 10 頁列的三個檔案都收入實作包：

- [pixel_color.txt](../data/ml2023-hw08-pokemon2016/pixel_color.txt)：792 列，每列 400 個色碼。
- [colormap.txt](../data/ml2023-hw08-pokemon2016/colormap.txt)：167×3 的 RGB 色表，色碼 0 是白色。
- [image.rar](../data/ml2023-hw08-pokemon2016/image.rar)：原課提供的 40×40 原圖。

官方資料入口：http://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Pokemon_creation/pixel_color.txt；同目錄另有 colormap.txt 與 image.rar。此檔名中的 ml2023-hw08 是專案沿用的資料存放位置，資料來源仍是原課的 2016 Pokémon Creation 檔案。

## 原論文與本次實讀範圍

| 來源 | 這次讀到哪裡 |
|---|---|
| [Pixel Recurrent Neural Networks — arXiv v3](../papers/autoregressive2017-pixelrnn2016.pdf) | 本次獨立覆讀 PDF 第 1–3 頁與原圖；狗的上半部補全、掃描順序、RGB 條件分解與 256 類輸出。沿用既有第 1–5 頁閱讀紀錄。 |
| [WaveNet: A Generative Model for Raw Audio — arXiv v2](../papers/vocoder2020-wavenet.pdf) | 本次完整讀 PDF 第 1–4 頁，原尺寸看第 2–3 頁；因果卷積、dilation、波形逐點生成與 256 類 μ-law 量化。 |
| [Video Pixel Networks — arXiv v1](../papers/deepgenerative2017-video-pixel.pdf) | 本次完整讀 PDF 第 1–4 頁，原尺寸看第 2–3 頁；時間、空間與 RGB 的條件分解，ConvLSTM 與 PixelCNN 的工作分配。 |
| [Auto-Encoding Variational Bayes — arXiv v11](../pdf/kingma2013-autoencoding-variational-bayes.pdf) | 使用 2022-12-10 的 v11。完整讀 PDF 第 1–5、10–11 頁，原尺寸看第 5、11 頁；ELBO、reparameterization、對角 Gaussian KL 與 Bernoulli／Gaussian decoder。 |
| [Generating Sentences from a Continuous Space — CoNLL 2016](../papers/bowman-sentence-vae-K16-1002.pdf) | 獨立 peer 完整讀 12 PDF 頁（印刷第 10–21 頁）及 7 張原頁；本文採 Table 1 與 Table 8 完整原表，並對照 KL annealing、word dropout 與隨機 latent 插值。 |
| [Generating Sentences from a Continuous Space — arXiv v1](../papers/bowman-sentence-vae-1511.06349v1.pdf) | 本次獨立讀第 2、13 頁及原圖，核對一般 AE Table 1 與 VAE Table 10；對應正式版 PDF 第 1、9 頁。 |
| [Generative Adversarial Nets — arXiv v1](../papers/gan-1406.2661v1.pdf) | 本次完整覆讀 PDF 第 3–5 頁；交替更新、non-saturating 目標、最佳 D、JS 恆等式與分布空間的理想條件。站內既有 GAN 講義另有全 9 頁閱讀紀錄。 |
| [Wasserstein GAN — arXiv v2](../pdf/arjovsky2017-wgan-v2.pdf) | 本次獨立 peer 覆讀第 2–5 頁與第 4–5 頁原圖；作者另完整讀第 6–8 頁。涵蓋平行線、標準 JS 係數、W1=\|θ\|、Kantorovich–Rubinstein duality 與原始更新法；沿用既有全 32 頁閱讀。 |
| [Improved Training of Wasserstein GANs — arXiv v1](../pdf/gulrajani2017-wgangp-v1.pdf) | 本次獨立覆讀第 9–10 頁及第 10 頁原圖；另完整讀 gan_language.py 188 行，確認 32 字元 softmax 直接送 critic 的訓練路徑。沿用既有全 19 頁閱讀。 |
| [Image-to-Image Translation with Conditional Adversarial Networks — v1](../pdf/isola2016-pix2pix-v1.pdf) | 本次獨立覆讀第 2–4 頁文字與原圖：配對條件、L1、U-Net、PatchGAN、訓練與測試 dropout。沿用既有全 16 頁閱讀。 |
| [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks — v1](../pdf/zhu2017-cyclegan-v1.pdf) | 本次獨立覆讀第 3–5、8 頁文字與原圖：雙向共用參數、cycle、實際 least-squares 目標與 optional identity；另核官方程式對 G 的真標籤目標 1。沿用既有全 18 頁閱讀。 |
| [Learning to Discover Cross-Domain Relations with Generative Adversarial Networks — v1](../pdf/kim2017-discogan-v1.pdf) | 本次獨立覆讀第 2–4 頁文字與原圖：兩方向 reconstruction、non-saturating G 損失及 L1／L2／Huber 距離。沿用既有全 10 頁閱讀。 |


## 三處需要連原圖一起讀的地方

### VAE 的尺度

官稿第 19、30 頁的取樣尺度與 KL 記號未採同一種定義。講義固定用 ℓ=log variance，因此標準差為 exp(ℓ/2)，KL 為 1/2 Σ[μ²+exp(ℓ)−1−ℓ]。二維算例將十個參數的導數與一次更新都算完。

### Bowman 的句子內插

官稿第 34 頁將兩組實驗片段放在一條線上：購物句來自一般 sequence autoencoder 的反例；對話句來自另一條 VAE 隨機 latent 路徑。正式版 PDF 第 1 頁／印刷 10 的 Table 1，與 PDF 第 9 頁／印刷 18 的 Table 8 都已完整附圖。2015 v1 對應 PDF 第 2、13 頁。讀一條 VAE 路徑時，沿 Table 8 同一組的兩端與中間句追。

### JS、W1 與實際更新目標

WGAN v2 第 4 頁的 JS 定義行漏了兩個 1/2；同頁平行線例子與圖採 log 2 的標準定義。講義使用標準 JS，並寫出 W1=|θ| 在原點的次梯度。GAN 的最佳 D／JS 關係、non-saturating G loss，以及 CycleGAN 實際使用的 least-squares 目標，分別依其計算式求梯度。

## 課堂引用的網頁

| 網頁 | 閱讀範圍與用途 |
|---|---|
| [OpenAI：Generative models](https://openai.com/index/generative-models/) | 本次讀導論、模型家族與 CIFAR 人類判別段落；21.3% 為整體判斷錯誤率，50% 為隨機猜測。 |
| [mattya：Chainer DCGAN 動漫角色生成與 latent 操作](https://qiita.com/mattya/items/e5bfe5e04b9d2f0bbd47) | 本次讀完整文章正文；訓練階段、約三十萬張臉、96×96 圖與屬性 code 均值相減。 |
| [Hi-king：照片轉插畫的三階段實驗](https://qiita.com/Hi-king/items/8d36d9029ad1203aac55) | 本次讀完整文章正文：插畫 DCGAN、固定 G 訓練 inverse Vectorizer、CelebA 屬性共同微調。 |


## 程式與實際結果

- [執行過的 Notebook](../../notebooks/20261121-deepgenerative-spring2017.ipynb)：56 格／27 code，14 組小算例、test NLL 重算、兩個 baseline 與可直接改 seed 的補圖。
- [十四組算例](../../experiments/deepgenerative2017_examples.py) 與 [完整數值](../../experiments/output/deepgenerative2017/numeric.json)。
- [像素 LSTM 訓練](../../experiments/deepgenerative2017_train.py)、[設定](../../experiments/output/deepgenerative2017/config.json)、[25 次驗證紀錄](../../experiments/output/deepgenerative2017/history.json) 與 [結果](../../experiments/output/deepgenerative2017/results.json)。
- [九張圖的產生程式](../../experiments/deepgenerative2017_plots.py)。
- [獨立數值覆核](20261121-spring2017-deepgenerative-independent-numerics.json)：815 比較，14 組全部通過。
- [獨立訓練與生成覆核](20261121-spring2017-deepgenerative-independent-training.json)：982 比較／1,439,250 值；70 組生成序列完整重播一致。
- [原論文獨立覆核](20261121-spring2017-deepgenerative-independent-primary-peer.json)：各篇本次讀取的頁碼、原圖與勘誤。

這次 LSTM 在 79 張 test 上得到 NLL 1.914271 nats/pixel，非白色目標 NLL 2.866076。自由生成保留所有輸出：greedy 的全白路徑、過長色帶、抽樣形成的破碎輪廓，都可以直接與機率值一起看。


CycleGAN 的 D 係數依本次保存的[官方 PyTorch 程式](../code/cyclegan-cycle_gan_model.py)：backward_D_basic 將真假兩批 MSE 相加後乘 0.5。講義公式按此平均，G 的假圖目標仍為 1。
