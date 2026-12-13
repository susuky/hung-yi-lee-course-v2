# 原課與實作對照

## 原課

李宏毅，MLDS 2017 Spring，Video Generation。六頁原始投影片，以及第二頁的「Conditional version」講者 notes。

- [PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/Video%20Generation.pdf)
- [PPTX](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/Video%20Generation.pptx)

原課的三個 GIF 各有 68 幀：前四幀是輸入，索引 4 是第一張預測，索引 67 是第 64 張預測。網站講義保留原始 GIF 和足夠的逐幀圖，方便對照物體消散、輪廓及長期漂移。

## 影片預測

Mathieu、Couprie、LeCun，Deep multi-scale video prediction beyond mean square error，ICLR 2016。本文使用 [arXiv v6](https://arxiv.org/abs/1511.05440v6)，完整 14 頁。

原模型是四尺度 RGB；本實作縮成兩尺度灰階，保留多尺度殘差、條件 D、L1/GDL/對抗項和交替更新，讓整個資料流能在 CPU 直接操作。各項 reduction 在 Notebook 與正文中逐項列出。本實作生成的移動方塊與量測結果都由附帶程式產生。

原文 §3.2 寫 Adv+GDL 使用 p=2；其他實驗標籤與釋出模型另含 L1+GDL。講義將各處的設定分別對回原文。原官方 Torch 程式會將歷史四幀和候選串起來交給 D，並把 D 的輸入梯度傳回 G。

課程連結中的當時 Pac-Man TensorFlow 程式另有一條透過 session.run／NumPy／placeholder 傳遞 D 分數的路徑，G 的對抗梯度在這裡斷開。它的實際預設 loss 權重、p 與 alpha，也和檔案中部分 constants 不同。Notebook 第六節用同值 loss 的連通與斷開版本把差異算出來。

- [官方 Torch 實作](https://github.com/coupriec/VideoPredictionICLR2016)，本次對照 2016-10-04 版本。
- [課程連結的 Pac-Man TensorFlow 實作](https://github.com/dyelax/Adversarial_Video_Generation)，本次對照 2017-05-04 版本。

## 四倍超解析度

Ledig 等人，Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network，CVPR 2017。[arXiv 1609.04802v5](https://arxiv.org/abs/1609.04802v5)，完整 19 頁含補充。

原課的 CVPR 2016 標示在講義更正為 CVPR 2017。正文包含 16 個 residual blocks、長 skip、兩次 pixel shuffle、VGG feature loss、訓練次序、PSNR／SSIM／MOS 與補充的深度／速度比較。Notebook 的 pixel shuffle 與 feature loss 是可手算的小例子。

## 語音後處理

Kaneko 等人，Generative Adversarial Network-based Postfilter for Statistical Parametric Speech Synthesis，ICASSP 2017。

- [出版 PDF](https://www.kecl.ntt.co.jp/people/kameoka.hirokazu/publications/Kaneko2017ICASSP03_published.pdf)

五頁全文。條件殘差後處理器讓合成 MCC 軌跡更接近自然分布；FCN 與固定長度 D 的輸入範圍、GANv 的 voiced-only 混合、AB 聆聽表的 neutral 選項，均在網站講義保留。實作圖中的簡單波形是數學示意，圖名與正文已註明。

## 把對抗項接進聲學模型

Saito 等人，Statistical Parametric Speech Synthesis Incorporating Generative Adversarial Networks，ICASSP 2017。

- [出版 PDF](https://sython.org/papers/ICASSP/saito2017icassp.pdf)

五頁全文。正文由靜態／動態係數推到 R 矩陣與 MGE，再接 adversarial 項、期望 loss 比例、固定 ASV 評分器、單句係數圖與 AB 主觀測試。Notebook 的兩點例子精確算出 R、[4/3,5/3] 軌跡、1/9 損失，以及 [1/9,−1/9,−2/9] 梯度；再用 autograd 與有限差分重算。

