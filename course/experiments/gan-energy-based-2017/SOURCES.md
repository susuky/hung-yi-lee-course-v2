# Energy-based GAN 來源與版本

## 原課

- 李宏毅，MLDS 2017 Spring，2017/05/26，Energy-based GAN。
- [官方 PDF](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/EBGAN%20(v9).pdf)：包內 `sources/lecture.pdf`，共 25 頁。
- [官方 PPTX](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/EBGAN%20(v9).pptx)：包內 `sources/lecture.pptx`。
- 逐頁抽取內容：`sources/lecture-pdf-text.json` 與 `sources/lecture-pptx-text-notes.json`。
- 全部 25 頁原文和原圖均已閱讀。非空講者備註在第 1、2、5、19、21 頁，共五頁。

| 原課頁數 | 講義中的主題 |
|---|---|
| 1–3 | GAN 的判別地形、權重沿用、內嵌動畫六個時間點 |
| 4–6 | 高分搜尋、structured perceptron、生成器提供候選 |
| 7–11 | 原點、線狀、一維高斯資料；G/D 更新次數和深度 |
| 12–15 | EBGAN 影像實驗、AE 能量、hinge、理想平衡 |
| 16 | AE 的重建限制、pulling-away |
| 17 | MAGAN 固定 margin 問題與適應規則 |
| 18–20 | Loss-sensitive GAN、距離 margin、物件框的結構化預測 |
| 21–24 | BEGAN、比例回饋、γ、人臉範例與學生的 CelebA 實驗 |
| 25 | 十組靜態端點人臉；接到原論文的完整 interpolation 圖 |

第 8 頁的「100」是 G 或 D 的更新次數。第 9 頁把資料設成線，列出 G/D 的 1/1、2/1、1/2 個隱藏層配置，每層 100 個單元。第 10 頁的資料設定明寫 1-D Gaussian。

## 原課內嵌動畫

第 3 頁引用 [Benjamin Striner 的二維 GAN 示範](https://www.youtube.com/watch?v=ebMei6bYeWw)。包內 `sources/embedded-animation.mp4` 為原 PPTX 內嵌檔，長 20.062041 秒，480×360。完整抽取並閱讀 21 幀；講義選入 0、1、3、6、10、19.9 秒六格，分段說明位置與地形的改變。

音軌解碼後的 PCM 最大振幅及 RMS 均為 0，這段內容以影像閱讀。保存的取得紀錄是 `sources/embedded-animation-acquisition.json`。

## 五份當時版本的原論文

| 論文版本 | 頁數 | 包內檔案 | 對照重點 |
|---|---:|---|---|
| [EBGAN v4](https://arxiv.org/abs/1609.03126v4)，2017/03/06 | 17 | `sources/ebgan-v4.pdf` | 目標、理想平衡、L2 能量、式 14 pulling-away、ImageNet 實驗 |
| [MAGAN v1](https://arxiv.org/abs/1704.03817v1)，2017/04/12 | 11 | `sources/magan-v1.pdf` | 原課 m=70/m=30 圖，v1 的嚴格比較條件 |
| [MAGAN v3](https://arxiv.org/abs/1704.03817v3)，2017/05/23 | 14 | `sources/magan-v3.pdf` | Algorithm 1、預訓練與三個 margin 更新條件 |
| [Loss-sensitive GAN v5](https://arxiv.org/abs/1701.06264v5)，2017/03/15 | 18 | `sources/loss-sensitive-v5.pdf` | 距離 loss、理論條件、距離比較與條件式延伸 |
| [BEGAN v3](https://arxiv.org/abs/1703.10717v3)，2017/05/18 | 10 | `sources/began-v3.pdf` | k 的回饋、M 指標、架構、資料、γ 與 interpolation |

以上五份 PDF 共 70 頁，正文、附錄、圖表均已完整閱讀。各版本的逐頁文字保存在同名 `*-text.json`。

## 幾個讀原圖時要對齊的地方

- 原課第 16 頁用餘弦相似度加總表達 pulling-away 的想法。Notebook 實作採 EBGAN 原論文式 14：餘弦平方，排除自配對，再除以 N(N−1)。
- 第 17 頁的 m=70/m=30 圖對應 MAGAN v1。訓練程式採 v3 Algorithm 1；手算同時列出 v1 與 v3，讓相等條件造成的差異可直接算出來。
- 框距離的 1−IoU 是本講義補寫的算例。原課用一般符號 Δ 表示候選框的差異。
- 原課第 23 頁的 γ 比較接到 BEGAN 論文實驗；第 24 頁另標示陳柏文的 CelebA 實驗，兩者各自依原頁介紹。
- 第 25 頁的原始 PPTX 含十條靜態端點圖片。講義另引用 BEGAN v3 第 7 頁 Figure 4，逐步說明固定 G、優化端點 latent，再做線性 interpolation。
- Figure 4 的 (a) 為 ALI 64×64，(b) 為 conditional PixelCNN 32×32，(c)、(d) 為 BEGAN 128×128；各方法使用原實驗各自的資料集。

## 本次補寫的程式與實驗

`numerics.py`、`plots.py`、Notebook 和八團二維訓練為本次講義的可重算例子。手算包括 structured perceptron、五種能量、scalar AE 的 D/G 更新、點對點最佳能量、PT 梯度、MAGAN 的 epoch 條件、框 IoU、Loss-sensitive margin、BEGAN 回饋、能量分布反例和 nonlinear interpolation。

`train.py` 以 seed 2017 完成三種方法各 4,096 步。原始資料、訓練順序、latent 序列、全部模型快照與逐步紀錄均在 `outputs/`。每個方法只保留這次指定種子的完整歷程；正文的數字直接使用這批資料。
