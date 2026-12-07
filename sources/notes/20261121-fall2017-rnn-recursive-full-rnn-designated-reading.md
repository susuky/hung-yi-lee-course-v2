# Fall 2017 RNN：六篇指定閱讀路線

本補充接在 RNN 主講義的 LM／BPTT、NLU、encoder-decoder 和聊天四個段落之後。六篇共 40 個 PDF 頁面已全文閱讀；圖與公式另外核對的原頁列在 source-reading.json。這份路線以 PDF 頁碼為準，Mesnil 期刊版另附印刷頁碼。

## 1. 從狀態回饋，讀到語言模型

- **Mikolov et al. 2010，4 頁**：第 2 頁看 one-hot 與前一狀態串接、sigmoid、softmax、τ=1，以及 rare token 的均分機率。第 3–4 頁看模型組合、動態適應、PPL／WER 與資料順序。
- **Mikolov et al. 2011，4 頁**：第 2 頁把單步 BP 和 BPTT 放在同表比較；第 3 頁 Eq. (8)–(10) 看 class-factorized output；第 4 頁 Table 3 看速度與 PPL。
- 連回主課：hidden state 的資訊路徑，與訓練時梯度回傳範圍；類別 softmax 與類別內詞 softmax 的兩路 loss。
- 手算：四詞的完整機率為 (0.15,0.45,0.20,0.20)，總和 1；dog 的 NLL 0.7985076962。

原文：
https://www.fit.vutbr.cz/research/groups/speech/publi/2010/mikolov_interspeech2010_IS100722.pdf
https://www.fit.vutbr.cz/research/groups/speech/publi/2011/mikolov_icassp2011_5528.pdf

## 2. 從詞標籤，讀到完整語意表

- **Mesnil et al. 2015，10 頁**：PDF 第 2 頁／期刊 531 頁先看 IOB 例子；第 3–4 頁／532–533 頁看 Elman、Jordan、hybrid、context window 與雙向狀態；第 4–5 頁看 tag LM、Viterbi、R-CRF。第 6–8 頁把 ATIS、Movies、Entertainment 的結果連回資料特性。
- 原官鏈的正式文章現存 Google Research 與 Microsoft Research 官方庫。這次取得期刊版 530–539 頁，DOI 10.1109/TASLP.2014.2383614。
- **Hakkani-Tür et al. 2016，5 頁**：第 3 頁 §3 是最重要的接點：輸入末尾加 EOS，輸出末尾放 domain_intent compound label。第 4 頁將單領域／多領域、分開／聯訓四種配置放在一起。
- 連回主課：每個位置讀到哪些詞、局部 token 分數與整句標籤路徑、最後一個位置如何學整句 intent。
- 手算：New York 的兩路徑權重 0.33／0.66，整句可選 B-arr、I-arr；六詞 slot loss 1.5349800015，加句尾聯合標籤 loss 0.2231435513，得到 1.7581235528。
- 結果語境：單領域配置在 slot／intent 表使用正確 domain；完整 frame error 表加入 domain 預測。最佳 frame error 13.4%，相對常用 14.4% 低 1 個百分點。

原文：
https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/TASLP_RNN_SLU_2015.pdf
https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/44628.pdf
https://www.csie.ntu.edu.tw/~yvchen/doc/IS16_MultiJoint.pdf

## 3. 從 encoder-decoder，讀到訓練與搜尋

- **Sutskever et al. 2014，9 頁**：第 2–3 頁看 Figure 1、條件機率連乘與 EOS。第 4 頁看正確翻譯 likelihood、beam search、source reversal。第 5 頁是訓練設定；第 6–7 頁對照 BLEU、句長與句子表示圖。
- 連回主課：輸入與輸出長度不同；teacher forcing 的正確前綴；生成時逐步累計候選句分數。
- 手算：三個 target token 機率 .6、.7、.8 → 整句 .336、NLL 1.0906441190、每 token PPL 1.4384239567。
- 倒序算例：位置差 (4,4,4) → (2,4,6)，平均仍 4，最小值由 4 變 2。
- Beam 算例：A EOS 的 .30，會被保留下來的 B EOS .36 超過。
- 34.81 BLEU 的配置是五個 reversed LSTM ensemble、beam 12；36.5 是重排 SMT 的 1,000-best。原文 §3.3 的 25.9／30.6 與 Table 1 的 26.17／30.59 依各自報告保留。

原文：
https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks.pdf

## 4. 把 next-sentence prediction 放進對話

- **Vinyals 與 Le 2015，8 頁**：第 2 頁看訓練時正確 token、生成時預測 token；第 2–4 頁看 IT helpdesk 與 OpenSubtitles 的資料配對、模型與 PPL。第 3–6 頁完整讀成功和失敗的對話。第 7 頁看人工比較及 discussion。
- 連回主課：同一個 encoder-decoder 能換成 context→reply；連續對話要追蹤條件、已問資訊與人物設定。
- 人工比較：200 題、四位評分者、三人同意門檻。97 題選神經模型、60 題選 CleverBot、20 題平手、23 題未達一致門檻。
- 主講義的泛用回答反思仍接原片口述。論文提供的是短回覆、人物不一致、模型輸出及評估結果；本補充加入改動人名／條件後重問的練習。

原文：
https://arxiv.org/pdf/1506.05869v3

## 可直接整合的檔案

- 四段 HTML：sources/notes/20261121-fall2017-rnn-recursive-full-rnn-reading-additions.json
- 逐篇閱讀證據：sources/notes/20261121-fall2017-rnn-readings-source-reading.json
- 原圖與寬高：assets/papers/fall2017-rnn-readings/figure-manifest.json
- 可重跑算例：experiments/fall2017_rnn_readings.py
- 全部中間值：experiments/output/fall2017-rnn-readings/summary.json

執行方式：python experiments/fall2017_rnn_readings.py。這些是編寫的機率、損失和位置差算例。

## HW1 接點

官方作業為 TIMIT frame-level speech sequence → phone sequence；要求實作 RNN 與 CNN，以 phone sequence edit distance 評分。主課可連既有講義 mlds2017-fall-a1-phoneme。

官方頁：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A1.html
課表 A1 介紹：https://docs.google.com/presentation/d/1k5-gTusho2SQdtcB2p3fiBwNiYVqou00p1QOi9uO_-4/edit?usp=sharing
