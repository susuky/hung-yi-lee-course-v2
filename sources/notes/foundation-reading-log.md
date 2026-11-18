# 基礎與訓練講義閱讀紀錄

日期：2026-11-09

## 閱讀與用圖方法

每份投影片均逐頁讀取完整抽取文字；各篇實際引用的投影片另開啟原頁圖，核對公式、標籤與圖示關係。以下頁碼為 PDF 的 1-based 頁序。原始 PDF、逐頁文字與 WebP 均保留在專案內。

## 已讀素材

| 素材 | 全文範圍 | 原始 PDF | 逐頁文字 |
|---|---|---|---|
| Machine Learning 2021：Introduction of Deep Learning（`ml2021-regression-v16`） | 第 1–61 頁 | [ml2021-regression-v16.pdf](../pdf/ml2021-regression-v16.pdf) | [ml2021-regression-v16.json](../text/ml2021-regression-v16.json) |
| Machine Learning 2021：Classification（`ml2021-classification-v2`） | 第 1–9 頁 | [ml2021-classification-v2.pdf](../pdf/ml2021-classification-v2.pdf) | [ml2021-classification-v2.json](../text/ml2021-classification-v2.json) |
| Machine Learning 2021：General Guide（`ml2021-overfit-v6`） | 第 1–29 頁 | [ml2021-overfit-v6.pdf](../pdf/ml2021-overfit-v6.pdf) | [ml2021-overfit-v6.json](../text/ml2021-overfit-v6.json) |
| Machine Learning 2022：Validation（`ml2022-validation`） | 第 1–4 頁 | [ml2022-validation.pdf](../pdf/ml2022-validation.pdf) | [ml2022-validation.json](../text/ml2022-validation.json) |
| Machine Learning 2021：Critical Point、Batch 與 Momentum（`ml2021-small-gradient-v7`） | 第 1–37 頁 | [ml2021-small-gradient-v7.pdf](../pdf/ml2021-small-gradient-v7.pdf) | [ml2021-small-gradient-v7.json](../text/ml2021-small-gradient-v7.json) |
| Machine Learning 2021：Adaptive Learning Rate（`ml2021-optimizer-v4`） | 第 1–19 頁 | [ml2021-optimizer-v4.pdf](../pdf/ml2021-optimizer-v4.pdf) | [ml2021-optimizer-v4.json](../text/ml2021-optimizer-v4.json) |
| MLDS 2015：Backpropagation（`mlds2015-dnn-backprop`） | 第 1–19 頁 | [mlds2015-dnn-backprop.pdf](../pdf/mlds2015-dnn-backprop.pdf) | [mlds2015-dnn-backprop.json](../text/mlds2015-dnn-backprop.json) |
| Machine Learning 2017：Tips for Deep Learning（`ml2020-dnn-tip`） | 第 1–52 頁 | [ml2020-dnn-tip.pdf](../pdf/ml2020-dnn-tip.pdf) | [ml2020-dnn-tip.json](../text/ml2020-dnn-tip.json) |
| Machine Learning 2021：Convolutional Neural Network（`ml2021-cnn-v4`） | 第 1–35 頁 | [ml2021-cnn-v4.pdf](../pdf/ml2021-cnn-v4.pdf) | [ml2021-cnn-v4.json](../text/ml2021-cnn-v4.json) |
| Machine Learning 2021：Self-supervised Learning 與 BERT（`ml2021-bert-v8`） | 第 1–67 頁 | [ml2021-bert-v8.pdf](../pdf/ml2021-bert-v8.pdf) | [ml2021-bert-v8.json](../text/ml2021-bert-v8.json) |
| Machine Learning 2021：Auto-encoder（`ml2021-auto-v8`） | 第 1–38 頁 | [ml2021-auto-v8.pdf](../pdf/ml2021-auto-v8.pdf) | [ml2021-auto-v8.json](../text/ml2021-auto-v8.json) |
| Machine Learning 2021：Domain Adaptation（`ml2021-da-v6`） | 第 1–16 頁 | [ml2021-da-v6.pdf](../pdf/ml2021-da-v6.pdf) | [ml2021-da-v6.json](../text/ml2021-da-v6.json) |
| Machine Learning 2021：Meta Learning（`ml2021-meta-v3`） | 第 1–57 頁 | [ml2021-meta-v3.pdf](../pdf/ml2021-meta-v3.pdf) | [ml2021-meta-v3.json](../text/ml2021-meta-v3.json) |
| Machine Learning 2022：More about Meta Learning（`ml2022-more-meta-v6`） | 第 1–32 頁 | [ml2022-more-meta-v6.pdf](../pdf/ml2022-more-meta-v6.pdf) | [ml2022-more-meta-v6.json](../text/ml2022-more-meta-v6.json) |
| Machine Learning 2021：Deep Reinforcement Learning（`ml2021-drl-v5`） | 第 1–64 頁 | [ml2021-drl-v5.pdf](../pdf/ml2021-drl-v5.pdf) | [ml2021-drl-v5.json](../text/ml2021-drl-v5.json) |
| Machine Learning 2021：Network Compression（`ml2021-tiny-v7`） | 第 1–37 頁 | [ml2021-tiny-v7.pdf](../pdf/ml2021-tiny-v7.pdf) | [ml2021-tiny-v7.json](../text/ml2021-tiny-v7.json) |

合計 16 份投影片、576 頁完整文字。

另讀完整公開作者字幕：[Backpropagation](../transcripts/ibJpTrp5mcE.zh-TW.json)，影片 ID `ibJpTrp5mcE`，語言 zh-TW，共 570 段，時間範圍 0.000–1885.640 秒。已比對計算圖、chain rule、前向與反向傳遞的講解。

## 各篇用圖核對

| 順序 | 講義 | 已檢視並使用的投影片頁碼 |
|---|---|---|
| 1 | [把問題變成模型：輸入、答案與損失](../../content/lessons/ml-problem.json) | `ml2021-regression-v16`：2, 9, 12, 29, 36, 44 |
| 2 | [模型學不好時，先看哪條曲線？](../../content/lessons/training-diagnosis.json) | `ml2021-overfit-v6`：4, 5, 9, 10, 14, 15, 18, 28 |
| 3 | [驗證集怎麼切，模型就朝哪裡進步](../../content/lessons/generalization-validation.json) | `ml2022-validation`：2, 3；`ml2021-overfit-v6`：23, 14, 24 |
| 4 | [梯度下降為什麼會卡住？](../../content/lessons/gradient-optimization.json) | `ml2021-optimizer-v4`：4, 9, 11；`ml2021-small-gradient-v7`：16, 8, 19, 33 |
| 5 | [反向傳播：把共同的導數只算一次](../../content/lessons/backpropagation.json) | `mlds2015-dnn-backprop`：3, 4, 6, 10, 13, 17 |
| 6 | [正則化與 Dropout：指定模型應偏好的解](../../content/lessons/regularization-dropout.json) | `ml2020-dnn-tip`：33, 34, 35, 38, 39, 46, 43, 31 |
| 7 | [CNN 如何用同一個偵測器掃過整張圖](../../content/lessons/cnn.json) | `ml2021-cnn-v4`：3, 4, 8, 12, 19, 10, 22, 28, 30 |
| 8 | [自監督學習：答案就藏在資料裡](../../content/lessons/self-supervised.json) | `ml2021-bert-v8`：10, 11, 12, 51, 32, 20, 14, 23 |
| 9 | [Autoencoder：把資料壓成表示，再找出重建不了的地方](../../content/lessons/autoencoder-anomaly.json) | `ml2021-auto-v8`：4, 7, 31, 10, 14, 18, 23, 35, 36 |
| 10 | [換了資料來源，模型要適應什麼？](../../content/lessons/domain-adaptation.json) | `ml2021-da-v6`：2, 3, 4, 6, 7, 8, 10, 11, 15 |
| 11 | [Meta-learning：把學習流程也放進訓練](../../content/lessons/meta-learning.json) | `ml2021-meta-v3`：9, 12, 26, 23, 33, 30, 54；`ml2022-more-meta-v6`：6, 14, 18 |
| 12 | [強化學習：把未來的結果分給現在的選擇](../../content/lessons/reinforcement-basics.json) | `ml2021-drl-v5`：4, 11, 22, 23, 19, 24, 37, 39, 48 |
| 13 | [模型壓縮：省下的到底是哪一筆成本](../../content/lessons/compression.json) | `ml2021-tiny-v7`：6, 7, 9, 16, 18, 20, 25, 27, 29, 36 |

13 篇合計 104 張原始投影片圖、39 題互動練習。所有圖檔路徑均已驗證存在。

## 教學中的更新與算例

- Dropout 採 PyTorch 的 inverted dropout 寫法，訓練時乘上 `1/(1−p)`，評估時使用 identity；對照原投影片的測試時縮放寫法，解釋兩者如何維持期望值。核對來源：[PyTorch 官方文件](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)。
- Weight decay 分開說明 SGD 下的 L2 梯度與 AdamW 的 decoupled weight decay。核對來源：[Decoupled Weight Decay Regularization 作者摘要](https://arxiv.org/abs/1711.05101)。
- 正規化的 L1 推導統一使用 `L + λΣ|w|`，讓目標函數與偏導數的係數一致。
- 強化學習以 return、policy、value、advantage、TD、on-policy 與 off-policy 的資料使用方式串起概念。
- Backpropagation 自行建立兩層純量網路算例，完整驗算前向值、反向梯度、更新後 loss；補上 2×3 權重矩陣的外積梯度與參數共享時的梯度加總。
- Domain adaptation 用 DANN 的兩個最佳化方向解釋 gradient reversal，並加入類別錯位的反例與數值梯度例子。
- Meta-learning 以 support/query 的角色分工與兩個二次函數任務，實際計算有限步數適應後的 outer loss。

## 素材命名備註

`ml2020-dnn-tip` 的官方 PDF 位於 2017 課程目錄，2020 課綱沿用該檔。ID 保留最初索引關聯，講義來源年份與標題標為 2017。
