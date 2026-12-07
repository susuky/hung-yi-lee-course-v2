# 原始資料

## 原課與演講

- 李宏毅，MLDS 2017 Spring，2017-05-26，EnsembleGAN (v5)：[PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/EnsembleGAN%20(v5).pdf)、[PPTX](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/EnsembleGAN%20(v5).pptx)。九頁原圖與正文已讀，PPTX 第 5、7 頁的非空 notes 已讀。
- Sanjeev Arora，2017-03-30，Simons Institute：[完整 43:27 演講](https://www.youtube.com/watch?v=V7TliSCqOwI)。完整 gpt-transcribe 轉錄分八段閱讀；177 張候選幀逐張檢視，講義採用 31 張對應畫面。
- [Off the convex path：GANs, Part 2](https://www.offconvex.org/2017/03/30/GANs2/)：原課第 7 頁 notes 所連文章，完整讀取。

## 九篇論文

| 主題 | 原始版本 | 頁數 |
|---|---|---:|
| Standard / Self / Cascade ensemble | [Ensembles of Generative Adversarial Networks](https://arxiv.org/abs/1612.00991v1) | 8 |
| GAM 的原始評量脈絡 | [Generating Images with Recurrent Adversarial Networks](https://arxiv.org/abs/1602.05110v5) | 20 |
| GAP | [Generative Adversarial Parallelization](https://arxiv.org/abs/1612.04021v1) | 20 |
| Neural net distance、均衡、MIX | [Generalization and Equilibrium in Generative Adversarial Nets](https://arxiv.org/abs/1703.00573v3) | 27 |
| MAD-GAN | [Multi-Agent Diverse Generative Adversarial Networks](https://arxiv.org/abs/1704.02906v1) | 12 |
| Message Passing | [Message Passing Multi-Agent GANs](https://arxiv.org/abs/1612.01294v1) | 15 |
| AdaGAN | [AdaGAN: Boosting Generative Models](https://arxiv.org/abs/1701.02386v2) | 31 |
| GoGAN | [Gang of GANs: Generative Adversarial Networks with Maximum Margin Ranking](https://arxiv.org/abs/1704.04865v1) | 16 |
| Unrolled | [Unrolled Generative Adversarial Networks](https://arxiv.org/abs/1611.02163v3) | 25 |

以上 174 頁的完整文字、圖表與附錄均讀取。講義的每節來源連到使用的 PDF 頁碼；數值例子中的四區離散分布、scalar game、GoGAN 反例和八團重新執行結果是本次可重算示例。

## 課程連結的原始程式

- [poolio/unrolled_gan](https://github.com/poolio/unrolled_gan)
- [2017-04-17 版本的 Unrolled GAN demo](https://github.com/poolio/unrolled_gan/blob/e3c09c573017fbd41a45f02257478bca89a6af7a/Unrolled%20GAN%20demo.ipynb)
- 附帶原檔：original/Unrolled_GAN_demo_2017.ipynb，23 個 cells 全讀。

原程式使用 TensorFlow 1 的 contrib、Keras Adam 與 graph_replace。本次重新實作以明確函式表示每一步可微分 Adam，依原 demo 的網路、batch、學習率與迴圈設定執行。兩個明確變更是八團角度 endpoint=False，以及把真實 G/D 更新順序固定為從共同舊參數取得梯度後各更新一次。訓練輸出完整保留。

## 讀原稿時的具體更正

- GAM 的交叉比率方向為 err(D1,G2)/err(D2,G1)；GAM-II 排除整段訓練曾遇過的 D。
- Arora 演講約 16:37 的定理畫面寫到 generator capacity；口述與論文的條件是 discriminator capacity。
- MIX v3 的 CIFAR-10 表格為 7.72±0.09；正文另出現 7.65，引用時標明位置。
- AdaGAN Eq.18 的相鄰區間給出 λ 的 active-set 檢查；Algorithm 2 的 while 若只用當前項會提早停下，程式採相鄰區間並重算分布總質量。
- AdaGAN 的密度比 h=(1-D)/D=q/p；生成不足對應較小 h。
- GoGAN 的兩個 hinge 可同時為 0 而 new fake 低於 old fake；理論中的 gap 縮減還使用額外分數與 margin 條件。
- Original demo 的八個 components 含重複端點，因此是七個不同位置；本次資料為八個不同中心。
