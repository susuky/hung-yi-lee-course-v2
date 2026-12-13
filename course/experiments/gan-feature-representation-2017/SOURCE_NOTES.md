# 原課與實作對照

## 原課

李宏毅 MLDS 2017 Spring，2017/05/12，**GAN: Feature Representation**。

- [課表](https://speech.ee.ntu.edu.tw/~hylee/mlds/2017-spring.php)
- [PDF，42 頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20feature%20(v3).pdf)
- [PPTX，42 張投影片](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20feature%20(v3).pptx)

PPTX 內有三支 demo，講義依原檔抽出連續畫面。屬性滑桿影片是無口語示範；iGAN 與 IAN 使用 OpenAI audio transcription，model request 為 gpt-transcribe，全文對照操作順序。

| 示範 | 長度 | 來源 |
|---|---:|---|
| 屬性滑桿 | 69.288 秒 | [DIGITS-GAN](https://www.youtube.com/watch?v=kPEIJJsQr7U) |
| iGAN | 290.087 秒 | [Interactive Generative Adversarial Networks](https://www.youtube.com/watch?v=9c4z6YsBGQ0) |
| IAN | 131.053 秒 | [Neural Photo Editor](https://www.youtube.com/watch?v=FDELBFSeqQs) |

## 本實驗採用哪條路

本包使用原課第 6、12～13 頁的固定 G、Encoder 與逐張 latent 最佳化：

- G 沿用已完成的 MNIST DCGAN。
- E 從 D 的前兩層與 BatchNorm 初始化，再以像素 MSE 訓練。
- 以一個隨機起點及 E 起點，各做 100 次 z 更新。
- 用訓練標籤做事後 code 平均方向，另外放入等長隨機方向。
- InfoGAN、BiGAN、VAE-GAN、IAN 的關鍵式子以可枚舉或可微分的算例執行。

原 iGAN 用 64×64 自然物件圖、uniform latent、像素／AlexNet conv4 特徵距離與 L-BFGS-B。本包用 28×28 MNIST、Gaussian latent、像素 MSE 與 Adam。兩者的資料、loss 與 optimizer 明列在講義中。

## 原始論文

| 方法 | 版本與頁數 | 主要對照 |
|---|---|---|
| iGAN | [2016 v2，16 頁](https://arxiv.org/pdf/1609.03552v2) | 三種 projection、筆刷、候選圖、編輯轉回原圖 |
| IAN | [2017 v3，15 頁](https://arxiv.org/pdf/1609.07093v3) | 三分類、特徵／像素重建、MDC、orthogonal regularization、mask |
| VAE-GAN | [ICML 2016，9 頁](https://proceedings.mlr.press/v48/larsen16.pdf) | learned feature metric、KL、三網路梯度分配 |
| InfoGAN | [2016 v1，14 頁](https://arxiv.org/pdf/1606.03657v1) | 互資訊下界、Q、實驗配置與 traversal |
| BiGAN | [2017 v7，18 頁](https://arxiv.org/pdf/1605.09782v7) | joint matching、JS、deterministic 互逆、表示評估 |
| ALI | [2017 v3，18 頁](https://arxiv.org/pdf/1606.00704v3) | stochastic encoder/decoder、反標籤 loss、重建圖 |

iGAN 已有較晚的 2018 v3 存檔；作者完整讀取該版，再逐頁比較 2016 v2 的所有文字差異。教材引用課程當時已存在的 v2，表格與公式也依 v2 原頁核對。

## 會影響理解的版本細節

| 位置 | 本講義採用的解讀 |
|---|---|
| 原課第 9 頁 | 分數是 z·d/‖d‖，為投影長度；cosine 另多除 ‖z‖ |
| 第 13 頁包包表 | 第 9 個例子 hybrid 0.183 高於 opt 0.178，完整保留 |
| iGAN 類別平均表 | Church hybrid 是 0.250；v2、v3 本機原表均已核對 |
| iGAN D 項 | 原課寫 −D；論文可選 log(1−D)；公開 solver 用 −log D，預設 d_weight=0 |
| iGAN 候選數 | 論文用 64 候選、顯示 9；公開碼預設 batch 32／topK 16，設定分列 |
| IAN blend | Y=X̂+MΔ+(1−M)(X−X̂)=M Xedited+(1−M)X |
| IAN mask | 論文式子在 Gaussian smoothing 後 clip；NPE.py 的當前公開碼在 smoothing 前 clip |
| 原課第 19 頁 | 兩處 En(z) 依箭頭讀作 De(z)，右方三分類是 IAN 延伸 |
| VAE-GAN 梯度 | E：KL＋feature；G：feature＋GAN；D：GAN。原碼切斷 E 的 GAN 梯度 |
| VAE-GAN CelebA 範例 | 目前公開設定只把 prior samples 送 GAN 分支，論文演算法列兩種 fake |
| IAN 梯度 | 共用影像特徵/D 分支由來源分類與正則項更新；Z_params 排除這組共享參數，Encoder 專屬推論分支接 adversarial、feature、pixel、KL；和 Larsen 路由分列 |
| InfoGAN MNIST | 類別展示經重排；continuous 訓練 −1～1，展示 −2～2 |
| InfoGAN 3D faces | 各因素分別從五次訓練中挑選最接近 supervised 結果的表示；pose、elevation、lighting 分配置，width 與 lighting 共用模型 |
| InfoGAN CelebA | 橫向是 categorical 類別切換，展示順序由作者安排 |
| BiGAN 互逆 | deterministic E/G 與全域最優時，在相應分布幾乎處處成立 |
| ALI stochastic | joint matching 可描述一致條件分布；Notebook 用 bit 例子算往返 0.5 |
| 原課第 34／35 頁 | 均出自 ALI v3：第 5 頁 Figure 3(b) CelebA、第 7 頁 Figure 5(b) Tiny ImageNet；全圖奇數欄為原圖，偶數欄為重建 |

## 已核對的原碼

- [DIGITS-GAN v0.1](https://github.com/gheinrich/DIGITS-GAN/tree/DIGITS-GAN-v0.1/examples/gan)：README、gan_features.py、network-celebA.py、network-celebA-encoder.py。
- [junyanz/iGAN](https://github.com/junyanz/iGAN)：README、constrained_opt.py、constrained_opt_theano.py、iGAN_predict.py。
- [ajbrock/Neural-Photo-Editor](https://github.com/ajbrock/Neural-Photo-Editor)：README、API.py、IAN.py、mask_generator.py、NPE.py、train_IAN.py。mask_generator.py 是 MADE masks，照片局部混合在 NPE.py。
- [OpenAI InfoGAN](https://github.com/openai/InfoGAN)：infogan_trainer.py。
- [andersbll/autoencoding_beyond_pixels](https://github.com/andersbll/autoencoding_beyond_pixels)：README、aegan.py、celeba_aegan.py，以及 model/aegan.py、ae.py、gan.py、util.py。

除了指定 tag 的 DIGITS-GAN，其他公開碼使用本次取得的 master 檔案；各來源 URL 與取得內容已在課程來源紀錄留存。程式目前設定與論文有差異時，教材以表格分列。

## 資料來源

MNIST 完整檔 URL：

https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

本包保留實際使用的子集與原資料索引。Generator 的原訓練紀錄在 weights/dcgan-training-record.json；本次 Encoder／inversion／方向結果在 results/results.json。
