# 2017 Spring Mythbusters 題目導覽

依原網站 2017-06-11 題單的八類與各類原編號排列。題意已改寫成簡短繁中；「可以先比較」是這份講義提供的起步方法。原題目是研究問題，結論由研究與實驗回答。

[原題單](https://ntumlds.wordpress.com/topics/)

## 一般問題

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| G01 | 深度和單隱藏層的表示能力 | 固定參數量，分開量表達誤差與訓練難度 |
| G02 | 深度網路與決策樹的適用資料 | 在同一資料切分比較準確率與耗時 |
| G03 | 相近參數量下，深與淺誰較好訓練 | 固定初始化規則和更新預算，畫訓練曲線 |
| G04 | 隱藏神經元數量的經驗法則 | 掃描寬度，觀察驗證誤差如何變化 |
| G05 | NEC 與 DQN 的學習效率 | 比較相同互動次數下的累積回報 |
| G06 | 記憶訓練資料如何牽涉泛化 | 對照真實標籤與打亂標籤的學習曲線 |
| G07 | 半監督學習需要多少標籤 | 固定未標記資料，改變標記比例 |
| G08 | 集成方法如何搭配強弱模型 | 比較不同基模型與 bagging、boosting、stacking |
| G09 | 加入強化學習何時有幫助 | 固定任務，列出回報與額外互動成本 |
| G10 | Highway gate 能否協助刪減層數 | 消融高低 gate 層，重新測量誤差 |

原題附的參考連結：

- G01 — [https://arxiv.org/abs/1312.6184](https://arxiv.org/abs/1312.6184)
- G01 — [https://arxiv.org/abs/1402.1869](https://arxiv.org/abs/1402.1869)
- G04 — [Introduction to Neural Networks for Java, Second Edition](https://goo.gl/0kvZxr或https://goo.gl/CVQ5RE)
- G05 — [https://courses.cs.ut.ee/MTAT.03.292/2017_spring/uploads/Main/Neural%20Episodic%20Control.pdf](https://courses.cs.ut.ee/MTAT.03.292/2017_spring/uploads/Main/Neural%20Episodic%20Control.pdf)
- G06 — [DEEP NETS DON’T LEARN VIA MEMORIZATION](https://openreview.net/pdf?id=rJv6ZgHYg)
- G06 — [UNDERSTANDING DEEP LEARNING REQUIRES RETHINKING](https://arxiv.org/abs/1611.03530)
- G06 — [GENERALIZATION](https://arxiv.org/abs/1611.03530)

## 模型

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| M01 | RBM 預訓練是否仍有助益 | 改變資料量與 optimizer，對照有無預訓練 |
| M02 | GRU 與 LSTM 的取捨 | 固定參數或耗時預算，比較序列任務 |
| M03 | 好初始化的普通 RNN 能否追上 LSTM | 比較初始化與長距離記憶 |
| M04 | LSTM forget gate 較大的起始 bias | 掃描 bias，量測保留時間與梯度 |
| M05 | CNN padding 的大小 | 同時記錄邊界效果、輸出尺寸與準確率 |
| M06 | 不等長序列的補值與遮罩 | 比較補 0、其他補值及 mask |
| M07 | forget bias 設 1 是否合適 | 將 sigmoid 值與長序列結果一起看 |
| M08 | 卷積如何使用不同輸入通道 | 比較全通道與分組式連接 |
| M09 | bias 的初始值會改變什麼 | 固定權重起點，比較收斂與活化比例 |
| M10 | pairwise 訓練在 CNN 的效益 | 比較同一特徵網路的單樣本與配對目標 |
| M11 | CNN 加深的作用 | 同時固定參數預算並觀察訓練誤差 |
| M12 | Jordan 與 Elman 循環結構 | 比較回饋訊息來源與序列預測 |
| M13 | 深網路加入 skip connection | 對照深度、梯度與訓練成功率 |
| M14 | 多層特徵對定位和分類的幫助 | 比較單層與多層特徵、耗時與分數 |
| M15 | LSTM 各 gate 是否分工 | 記錄 gate 活動並做個別消融 |
| M16 | AlphaGo 的局面表示為何使用 CNN | 比較局面資訊與需要額外記憶的訊息 |
| M17 | Seq2Seq 將機率向量傳到下一步 | 與抽樣或 argmax 比較訓練和生成 |
| M18 | 不使用舊資料的持續學習與遺忘 | 逐批加入類別，同時量新舊任務 |
| M19 | 端到端訓練和模組化的取捨 | 觀察中間訊號、錯誤傳遞與資料需求 |
| M20 | GAN 生成離散文字或複雜影像 | 分別定義文字品質、影像多樣性與失敗例 |
| M21 | VAE 中 variational 設計的作用 | 比較重建、生成與潛在空間 |
| M22 | CTC 與其他序列對齊方法 | 固定輸入特徵，量對齊限制與錯誤率 |
| M23 | Highway／Grid LSTM 深度與過擬合 | 分開畫訓練、驗證和長度外推誤差 |
| M24 | GAN 與 actor-critic 的連結 | 寫清楚狀態、動作、回饋及對應損失 |
| M25 | 無監督學習如何觀察過擬合 | 保留未見資料，衡量重建或生成品質 |
| M26 | Attention 加入 RNN 後的效果 | 做有無 attention 與不同計分函數對照 |
| M27 | CNN filters 是否學到重複特徵 | 量相似度，再移除或合併 filter |
| M28 | 把深模型蒸餾成淺模型 | 比較 teacher、student 及蒸餾前後 |
| M29 | 生成式與辨識式模型的分類差距 | 固定資料量，分開看估計與分類誤差 |
| M30 | ResNet 不同層的實際作用 | 逐段消融，觀察輸出與梯度改變 |

原題附的參考連結：

- M03 — [https://arxiv.org/abs/1504.00941](https://arxiv.org/abs/1504.00941)
- M07 — [https://arxiv.org/pdf/1701.03441.pdf](https://arxiv.org/pdf/1701.03441.pdf)
- M07 — [http://jmlr.org/proceedings/papers/v37/jozefowicz15.pdf](http://jmlr.org/proceedings/papers/v37/jozefowicz15.pdf)
- M07 — [https://github.com/Lasagne/Lasagne/issues/368](https://github.com/Lasagne/Lasagne/issues/368)
- M10 — [https://arxiv.org/pdf/1511.06452.pdf](https://arxiv.org/pdf/1511.06452.pdf)
- M13 — [https://cs224d.stanford.edu/reports/mmongia.pdf](https://cs224d.stanford.edu/reports/mmongia.pdf)
- M14 — [https://arxiv.org/abs/1503.04065](https://arxiv.org/abs/1503.04065)
- M14 — [https://pdfs.semanticscholar.org/6da4/11b5885904781a586ca68ac82f26161bca57.pdf](https://pdfs.semanticscholar.org/6da4/11b5885904781a586ca68ac82f26161bca57.pdf)
- M19 — [Berkeley的研究](https://simons.berkeley.edu/sites/default/files/docs/6455/berkeley2017.pdf)
- M19 — [在Facebook利用RL 產生sequence 的task 中](https://michaelauli.github.io/papers/iclr2016_mixer.pdf)
- M21 — [VAE 的 variational autoencoder](https://arxiv.org/pdf/1601.00670.pdf)
- M24 — [Connecting Generative Adversarial Networks and Actor-Critic Methods](https://arxiv.org/pdf/1610.01945.pdf)
- M29 — [有一說](https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf)

## 損失與最佳化

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| L01 | 訓練受困於局部極小、鞍點或平坦區 | 同時記錄 loss、梯度及局部曲率 |
| L02 | loss 停住但梯度仍很大 | 檢查步長、方向與震盪軌跡 |
| L03 | L1 和 L2 正則化的差異 | 比較稀疏度與驗證誤差 |
| L04 | 分類可以使用哪些損失 | 固定 logits 模型，比較校準與分類分數 |
| L05 | 影像重建只看 L2 是否足夠 | 把像素誤差與結構或感知品質並排 |

原題附的參考連結：

- L03 — [http://stats.stackexchange.com/questions/45643/why-l1-norm-for-sparse-models](http://stats.stackexchange.com/questions/45643/why-l1-norm-for-sparse-models)

## 最佳化器

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| O01 | Adam、NAdam 與其他 optimizer | 對每種方法給相同調參預算 |
| O02 | Adam 的 beta1、beta2 預設值 | 掃描動量常數，觀察收斂與分數 |
| O03 | LSTM 適合哪種 optimizer | 固定序列長度與更新次數做對照 |
| O04 | 能否依任務挑選 optimizer | 先定義任務特徵，再比較選擇規則 |
| O05 | 二值或三值網路的參數更新 | 比較離散化方式與梯度估計 |
| O06 | 演化策略與梯度下降 | 比較回報及函數評估次數 |
| O07 | 學會更新規則的 optimizer | 分開訓練 optimizer 和測試新任務 |
| O08 | WGAN 中 momentum 的影響 | 改變 optimizer 並觀察 critic 與 generator |
| O09 | 初始化和 optimizer 的交互作用 | 以二因子表比較各組設定 |
| O10 | 離散 reward 的學習方法 | 比較 policy gradient 與可微近似的偏差 |
| O11 | 各種 optimizer 的更新差異 | 追蹤相同梯度序列下的參數路徑 |
| O12 | 訓練停滯時切換 optimizer | 預先訂切換規則，與持續原法比較 |

原題附的參考連結：

- O02 — [https://keras.io/optimizers/](https://keras.io/optimizers/)
- O06 — [OpenAI最近提出的Evolution strategies](https://blog.openai.com/evolution-strategies)
- O09 — [Bengio 對SGD的initialization等等做出了改良](http://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf)

## 活化與初始化

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| A01 | ReLU、ELU 如何影響訓練與泛化 | 同時畫訓練、驗證曲線及活化分布 |
| A02 | sigmoid 搭配逐層 learning rate | 觀察逐層梯度與最終準確率 |
| A03 | Dropout 與近線性活化的搭配 | 對照活化函數與 dropout 的交互作用 |
| A04 | 測試時也開啟 dropout | 比較單次預測和多次平均的變異 |
| A05 | Xavier 初始化的實際幫助 | 畫逐層訊號尺度，再比較訓練結果 |
| A06 | GAN 的 ReLU 與 LeakyReLU | 分開改 generator 和 discriminator |
| A07 | 初始化範圍與輸入維度的關係 | 比較不同尺度下的訊號與梯度 |
| A08 | uniform、normal 初始化如何選參數 | 控制變異數，分開比較分布與尺度 |
| A09 | RNN 的 dropout 位置 | 比較輸入、輸出與循環連線遮罩 |
| A10 | dropout 和移除訓練樣本的效果 | 各自定義作用位置，再做兩種干預 |
| A11 | 二元分類的 sigmoid 與 softmax | 對照 logits 參數化與相同機率 |
| A12 | RNN 活化、初始化與梯度傳遞 | 把 tanh、ReLU、ELU 和初始化交叉比較 |
| A13 | 多層 RNN 中間再加活化 | 比較訊號分布與收斂 |
| A14 | LSTM gate 使用哪種函數 | 檢查 gate 的範圍與記憶更新 |

原題附的參考連結：

- A05 — [http://jmlr.org/proceedings/papers/v9/glorot10a/glorot10a.pdf](http://jmlr.org/proceedings/papers/v9/glorot10a/glorot10a.pdf)
- A12 — [故有人提出使用relu作為RNN的內部參數(IRNN)](https://arxiv.org/pdf/1504.00941.pdf)

## 訓練過程

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| T01 | 類別特徵應怎麼編碼 | 比較 one-hot 與序數編碼的幾何關係 |
| T02 | batch size 設 1 是否較好 | 分別固定樣本數、更新次數和耗時 |
| T03 | 較大模型雖過擬合卻有較佳測試表現 | 同時看絕對誤差與 train-validation 差距 |
| T04 | max、average、min 等 pooling | 依任務比較局部訊號與分數 |
| T05 | stochastic pooling 與 dropout | 比較兩者單用和合用 |
| T06 | Batch Normalization 的收斂效果 | 記錄梯度、loss 與不同 batch 的統計 |
| T07 | 跨領域模型的 adaptation layer | 量目標任務分數與特徵分布 |
| T08 | 多裝置訓練何時加速 | 分開量運算、資料傳輸和同步時間 |
| T09 | 演化策略與反向傳播的成本 | 固定回報目標，比較時間及互動量 |
| T10 | 每個 epoch 打亂資料 | 比較固定順序和逐輪打亂的曲線 |
| T11 | 每個 batch 的類別組成 | 比較自然抽樣、平衡抽樣與目標分布 |
| T12 | Batch Normalization 對最終表現的影響 | 固定訓練預算，報訓練和驗證結果 |
| T13 | 類別不平衡的處理 | 比較抽樣、加權損失與每類指標 |
| T14 | 加入雜訊能否改善過擬合 | 清楚定義雜訊位置、大小與測試方式 |
| T15 | dropout 的隨機遮罩能否改良 | 比較不同遮罩選擇及相同保留率 |
| T16 | 卷積層使用 dropout | 一起調整訓練長度，檢查泛化曲線 |
| T17 | early stopping 的品質與時間 | 事先訂停止規則，記錄成本和分數 |
| T18 | BN 放在 activation 前或後 | 分開看正規化位置與後續分布 |
| T19 | WGAN 的 weight clipping | 比較約束強度與 critic 行為 |
| T20 | 其他模型使用 weight clipping | 記錄有效參數範圍及學習結果 |
| T21 | 相似樣本集中出現的資料順序 | 比較隨機、分類分組和其他排列 |
| T22 | 資料量能否預測合適模型大小 | 掃描資料與參數量形成二維對照 |
| T23 | 訓練途中改變 batch size | 固定總預算，比較事先定好的變更時點 |
| T24 | 驗證停滯時切換 optimizer | 用同一驗證規則，保留完整切換紀錄 |
| T25 | 多加一層為何反而訓練失敗 | 觀察初始化後的訊號、梯度與優化路徑 |
| T26 | GAN 搭配 active learning | 定義取得新標籤的成本和選樣策略 |
| T27 | DCGAN 的 filter 大小與 BN 位置 | 拆開兩個變因，記錄 shape 和穩定度 |
| T28 | GAN 輸入雜訊的分布 | 比較生成品質、多樣性與訓練曲線 |
| T29 | WGAN 改動各自帶來什麼效果 | 逐項消融損失、輸出函數與 optimizer |
| T30 | 資料量與 hidden units 的固定比例 | 改變任務難度，檢驗所提比例 |
| T31 | Weight normalization 的效果 | 記錄更新尺度、耗時與驗證分數 |
| T32 | mini-batch 和鞍點的關係 | 追蹤梯度雜訊及同一初始點的軌跡 |

原題附的參考連結：

- T07 — [Deep Exemplar 2D-3D Detection by Adapting from Real to Rendered Views](https://arxiv.org/pdf/1512.02497.pdf)
- T07 — [原連結](https://arxiv.org/pdf/1512.02497.pdf)
- T07 — [Deep Domain Confusion: Maximizing for Domain Invariance](https://arxiv.org/pdf/1412.3474.pdf)
- T09 — [https://blog.openai.com/evolution-strategies/](https://blog.openai.com/evolution-strategies/)
- T15 — [https://arxiv.org/pdf/1506.02626.pdf](https://arxiv.org/pdf/1506.02626.pdf)
- T29 — [https://arxiv.org/abs/1701.07875](https://arxiv.org/abs/1701.07875)

## 應用

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| P01 | CNN 與 RNN 的句子表示 | 固定資料與分類器，比較句向量 |
| P02 | 加入字元層級 embedding | 在罕見字和拼字變化上分開評估 |
| P03 | 字彙表大小如何影響模型 | 同時量覆蓋率、未知字及訓練成本 |
| P04 | 預訓練 word embedding 用在語言模型 | 比較輸入、輸出及初始化三種用法 |
| P05 | 文字分類選 CNN 或 RNN | 控制參數預算並量短長文本 |
| P06 | 序列輸出使用抽樣、argmax 或 soft 向量 | 比較生成多樣性與訓練落差 |
| P07 | scheduled sampling 的效益與目標 | 拆開訓練目標和自回饋生成的分數 |
| P08 | Video caption 使用單層 RNN | 與較複雜基線比較相同資料與預算 |
| P09 | perplexity 和語言模型品質 | 固定 tokenizer，搭配下游或生成評量 |
| P10 | 多層 embedding 轉換 | 控制參數量，比較詞向量與任務分數 |
| P11 | 影像遷移學習新增哪些層 | 比較新增 fc、conv 及解凍範圍 |
| P12 | 分類模型尾端的全連接層 | 比較 FC、全卷積與 pooling 的參數量 |
| P13 | 小物件偵測 | 依物件面積分組報告召回與定位 |
| P14 | 單標籤與多標籤影像訓練 | 定義對應任務，選適合的 per-class 指標 |
| P15 | 影像辨識的 max pooling | 追蹤被保留的局部特徵並與平均池化比較 |
| P16 | CNN 和全連接網路的影像效果 | 同時控制參數、資料量和局部結構 |
| P17 | CNN 對平移的反應 | 逐像素平移，畫分類或特徵變化 |
| P18 | 兩層 3×3 與一層 5×5 卷積 | 先算感受野與參數，再比較非線性效果 |
| P19 | open-set 中的 unknown 類別 | 分開測已知辨識與未知拒絕 |
| P20 | 影像資料數量、品質與增強 | 固定模型，檢查增強是否保留標籤 |
| P21 | 如何理解網路每一層 | 結合特徵視覺化與有目標的消融 |
| P22 | GAN 圖像轉換的物件混淆 | 保留錯誤例，觀察背景及局部改動 |
| P23 | 其他動物的視覺能否啟發網路 | 先明確定義生理機制和可測的設計 |
| P24 | VGG 特徵的優缺點 | 比較層次、任務與其他特徵來源 |
| P25 | 雜訊及對抗擾動造成的誤判 | 分開比較隨機與有方向的擾動 |
| P26 | softmax 對分類訓練的作用 | 分開檢查 argmax 結果和損失梯度 |
| P27 | 用深度學習解程式題 | 在未見輸入範圍檢查正確率與外推 |
| P28 | Tree LSTM 的句子表示 | 比較樹結構與線性順序的輸入 |
| P29 | 從聲譜直接訓練語音辨識 | 固定資料與解碼條件，比較特徵流程 |
| P30 | Video caption 的 attention 是否使用影像 | 遮掉、打亂或替換影像後重測 |

原題附的參考連結：

- P05 — [Disscussion on Quora](https://www.quora.com/Which-is-better-for-text-classification-CNN-or-RNN)
- P05 — [Supervised Sequence Labelling with Recurrent Neural Networks](http://www.cs.toronto.edu/~graves/preprint.pdf)
- P05 — [Semi-supervised Convolutional Neural Networks for Text Categorization via Region Embedding](https://arxiv.org/abs/1504.01255)
- P05 — [Comparative Study of CNN and RNN for Natural Language Processing](https://arxiv.org/pdf/1702.01923.pdf)
- P06 — [https://arxiv.org/pdf/1511.06732.pdf](https://arxiv.org/pdf/1511.06732.pdf)
- P07 — [How (not) to Train your Generative Model: Scheduled Sampling, Likelihood, Adversary?](https://arxiv.org/abs/1511.05101)
- P12 — [有人提出了 fully convolutional network 的概念](https://people.eecs.berkeley.edu/~jonlong/long_shelhamer_fcn.pdf)
- P27 — [例如這題](https://leetcode.com/problems/fizz-buzz/#/description)
- P30 — [https://arxiv.org/abs/1508.04025](https://arxiv.org/abs/1508.04025)

## 其他

| 編號 | 研究問題 | 可以先比較 |
| --- | --- | --- |
| F01 | 2017 深度學習框架的彈性與速度 | 固定版本、硬體和模型，拆開建圖及執行時間 |

原題附的參考連結：

- F01 — [https://github.com/tensorflow/tensorflow/issues/7187](https://github.com/tensorflow/tensorflow/issues/7187)
