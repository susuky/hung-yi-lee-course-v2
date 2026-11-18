# ML2021 英文 Self-supervised 三部：閱讀與取幀紀錄

日期：2026-11-14。作者：final_links_images。目標講義：self-supervised。相關講義連到 bert-three-stories-2022 與 gpt3-in-context-learning-supplement-2020。

## 完整閱讀

三支創作者 en-US 字幕已逐 cue 全文讀取，共2542段。mEcVirwmrkA：175段、0–410.53秒；L-ZQ-6vKOxU：1934段、0–4530.21秒；6sAf24QvJEY：433段、0–1029.34秒。字幕在 sources/transcripts/各ID.en-US.json，未重取或替換。

官方 sources/pdf/ml2021-bert-v8.pdf 的67頁全文文字已讀取（sources/text/ml2021-bert-v8.json），圖解再以本次59張原片畫面逐張核對。既有 content/lessons/self-supervised.json 的39節正文與來源全部讀過，新增部分補數值與操作細節。

下載到 sources/video/三個ID.mp4；ffprobe 原尺寸均為960×720，長度分別410.575238、4529.888073、1029.410249秒。沿用 scripts/extract_keyframes.py，manifest 位於 sources/frames/各ID.json。三片共擷取59張，59張均以原尺寸逐張檢視，每批最多3張；採用25張，另外3張數值圖由實跑 Notebook 產生並逐張看過。

## 全片內容對照

| 來源與區間 | 內容 | 對應正文 |
|---|---|---|
| 1/3 0–411秒 | 模型命名、參數規模與歷史尺寸比喻 | pretraining-family；新增 capacity-cost-en2021 |
| 2/3 0–620秒 | self-supervised 的訊號來源、MLM與輸入擾動 | signal、input-vectors、mask、corruption-branches、ce-update、mask-reduction、context-gradient |
| 2/3 620–890秒 | NSP、RoBERTa、SOP | sentence-pair-pretraining；新增 nsp-shortcut-en2021 |
| 2/3 895–1352秒 | 預訓練／微調、GLUE彙總 | transfer、benchmark-and-training；新增 benchmark-weighting-en2021 |
| 2/3 1355–2047秒 | 句子分類、POS、NLI、更新哪些參數 | task-heads、fine-tune-step；新增 head-parameters-en2021 |
| 2/3 2050–2513秒 | 抽取式QA、兩個向量、輸入長度問答 | qa-two-heads、qa-valid-spans；新增三個 QA 數值／視窗章節 |
| 2/3 2523–2801秒 | BERT訓練與ALBERT胚胎學 | pretraining-development |
| 2/3 2803–3016秒 | MASS、BART、T5去噪序列 | denoising-sequence、t5-spans |
| 2/3 3020–3513秒 | 上下文詞向量、蘋果熱圖、CBOW | representation、miniature-data/model/training/context |
| 2/3 3522–3831秒 | DNA、蛋白質、音樂的跨領域移轉 | cross-domain |
| 2/3 3860–4305秒 | 跨語QA、MRR、語料量與平台期 | multilingual-qa、retrieval-and-data、training-plateau |
| 2/3 4315–4530秒 | 語言均值位移、英文輸入轉中文 | language-information、language-mixture；新增 language-shift-logits-en2021 |
| 3/3 0–273秒 | GPT next-token、causal遮罩、生成 | causal、causal-mask、shifted-targets、generation-loop；新增 parallel-causal-en2021 |
| 3/3 274–678秒 | GPT-3固定權重、zero/one/few-shot、42任務平均 | in-context-examples、GPT-3補充講義；新增 icl-fixed-memory-en2021、benchmark-weighting-en2021 |
| 3/3 679–804秒 | 影像自監督、SimCLR、BYOL | beyond-text、simclr、byol；新增 false-negative與collapse兩節 |
| 3/3 805–1029秒 | 語音遮蔽、SUPERB多任務 | speech-superb；新增 speech-information-probes-en2021 |

## 來源用語與原理核對

- BERT-large 是340M；base是110M、hidden 768。GPT-3 175B /340M =514.705882；新算例採精確比值，歷史圖留原片內容。
- BERT原論文讀第3–6、13頁；QA是開始／結束兩個向量，對文件位置做softmax，打包輸入與512長度、二次方注意力成本皆有原文。
- ALBERT原論文第4–5頁：NSP主題捷徑是作者解釋，SOP負例交換同文相鄰片段。本次100%／50%來自明列的八筆自製資料。
- 影片BERT末段4481–4493秒口述修正方向；4505秒畫面明示 Input(en)、Ground Truth(zh)、en→zh。MDS原論文第2–3頁確認加的是目標語言均值減來源語言均值。新二維線性頭為教學構造，權重完整列出。
- GPT字幕173–180秒把cross attention與masked attention混在口述裡。講義使用decoder-only的masked self-attention；與BERT原論文第3頁GPT限制左側注意力一致。
- BART最後採text infilling與sentence permutation、T5完整名、GLUE原始指標，以及SUPERB初版10個任務，既有正文已有原論文校正；本次沿用這些版本資訊。
- SimCLR第2–3頁：同原圖兩個增強為正例，批次其餘2(N−1)個view為負例，分母包含正例、排除anchor自己。新例採3張原圖、6個view，一個anchor對5個候選。
- BYOL第3–4頁：online predictor、target stop-gradient、EMA；新例計算零對齊損失的兩組表示，加上變異數和四筆線性讀出率。
- SUPERB第2頁：初版以固定共享上游和輕量任務頭評估；四類面向包含內容、說話者、語意與副語言資訊。本次四筆人工向量直接檢查內容與說話者各自能否讀出。

## 原尺寸逐張檢視


### mEcVirwmrkA

| 秒 | 畫面 | 用途／取捨 |
|---:|---|---|
| 105 | ELMo/BERT/ERNIE 名稱圖 | 未採用：既有 pretraining-family 已涵蓋 |
| 175 | BERT 340M 角色比喻 | 未採用：與參數表重複 |
| 273 | ELMo 94M、BERT 340M 的早期尺寸比較 | 未採用：動畫尚未展開後續型號 |
| 309 | GPT-2、Megatron、T5、Turing NLG 尺寸 | 採用：capacity-cost-en2021 |
| 334 | BERT 與 GPT-3 的台北101尺寸比較 | 採用：capacity-cost-en2021 |
| 356 | 加入 Switch Transformer 1.6T | 未採用：本次容量算例聚焦 BERT-large/GPT-3 |

### L-ZQ-6vKOxU

| 秒 | 畫面 | 用途／取捨 |
|---:|---|---|
| 115 | 原始資料拆出輸入與目標 | 未採用：既有 signal |
| 430 | MASK 或隨機 token 的輸入 | 未採用：既有 corruption-branches |
| 549 | MLM 輸出分類與交叉熵 | 未採用：既有 mask/ce-update |
| 724 | NSP 的兩句與 CLS 二分類 | 採用：nsp-shortcut-en2021 |
| 855 | RoBERTa 與 ALBERT SOP | 採用：nsp-shortcut-en2021 |
| 1045 | 預訓練分出不同下游模型 | 未採用：既有 transfer |
| 1250 | 各 GLUE 任務與彙總曲線 | 採用：benchmark-weighting-en2021 |
| 1425 | CLS 句子分類頭 | 採用：head-parameters-en2021 |
| 1515 | 隨機頭與預訓練編碼器共同訓練 | 未採用：既有 fine-tune-step |
| 1615 | 預訓練與從零訓練的 loss 曲線 | 未採用：既有 benchmark-and-training |
| 1815 | 每個位置做 POS 標註 | 採用：head-parameters-en2021 |
| 1960 | NLI 前提、假設、三類結果 | 未採用：採用2017秒的完整網路圖 |
| 2017 | NLI 兩句輸入與單一 CLS 頭 | 採用：head-parameters-en2021 |
| 2165 | QA 文件答案位置與原文範圍 | 採用：qa-window-offset-en2021 |
| 2250 | QA 開始與結束的兩個向量 | 採用：head-parameters-en2021 |
| 2310 | 開始位置機率 0.3/0.5/0.2 | 採用：qa-head-gradient-en2021 |
| 2342 | 結束位置機率 0.1/0.2/0.7 | 採用：qa-head-gradient-en2021 |
| 2427 | QA 完整答案 d2 d3 | 採用：qa-window-budget-en2021 |
| 2670 | ALBERT 預訓練步數與 GLUE | 未採用：既有 pretraining-development |
| 2780 | BERT 胚胎學探針 | 未採用：既有 pretraining-development |
| 2855 | Encoder-decoder 重建原序列 | 未採用：既有 denoising-sequence |
| 2898 | MASS/BART 擾動方式 | 未採用：既有 denoising-sequence |
| 2950 | T5 擾動比較 | 未採用：既有 t5-spans |
| 3090 | 上下文表示的語意相近 | 未採用：既有 representation |
| 3155 | 蘋果兩種語境做 cosine | 未採用：既有 representation |
| 3255 | 十句蘋果語境的相似度熱圖 | 未採用：既有 representation/miniature-context |
| 3390 | 由上下文預測的直覺 | 未採用：既有 representation |
| 3499 | CBOW 與 contextualized embedding | 未採用：既有 representation |
| 3595 | DNA 序列分類 | 未採用：既有 cross-domain；原畫面右側內容切邊 |
| 3665 | DNA 字母映射為英文 token | 未採用：既有 cross-domain |
| 3745 | 跨領域預訓練與隨機比較 | 未採用：既有 cross-domain |
| 3900 | 英文 QA 訓練、中文 QA 測試 | 未採用：既有 multilingual-qa |
| 3965 | SQuAD→DRCD EM/F1 | 未採用：既有 multilingual-qa |
| 4105 | 跨語 MRR 比較 | 未採用：既有 retrieval-and-data |
| 4225 | 長平台期後 loss 下降 | 未採用：既有 training-plateau |
| 4265 | 20萬與100萬句的對齊 | 未採用：既有 retrieval-and-data |
| 4355 | 重建目標需要語言資訊 | 採用：language-shift-logits-en2021 |
| 4405 | 中文均值減英文均值 | 採用：language-shift-logits-en2021 |
| 4505 | 英文輸入、中文輸出與不同 alpha | 採用：language-shift-logits-en2021 |

### 6sAf24QvJEY

| 秒 | 畫面 | 用途／取捨 |
|---:|---|---|
| 65 | BOS 預測第一個詞 | 未採用：採用115/185秒的完整過程 |
| 115 | 前綴與下一詞目標 | 採用：parallel-causal-en2021 |
| 185 | 完整 causal 遮罩和四位置目標 | 採用：parallel-causal-en2021 |
| 235 | GPT-2 獨角獸生成示例 | 未採用：既有 generation-loop |
| 300 | 考題說明與示例類比 | 未採用：採用原片直接 prompt |
| 445 | 英法翻譯 few-shot prompt | 採用：icl-fixed-memory-en2021 |
| 535 | few-shot no gradient descent | 未採用：565秒同時包含 zero/one/few |
| 565 | zero/one/few-shot 比較 | 採用：icl-fixed-memory-en2021 |
| 630 | 42個 accuracy 任務平均 | 採用：benchmark-weighting-en2021 |
| 715 | 文字、影像、語音方法脈絡 | 未採用：既有 beyond-text |
| 755 | SimCLR 正例拉近、其他原圖排斥 | 採用：simclr-false-negative-en2021 |
| 790 | BYOL online/target/predictor/stop-gradient | 採用：representation-collapse-en2021 |
| 832 | 語音片段遮蔽 | 採用：speech-information-probes-en2021 |
| 975 | SUPERB 內容、說話者、情緒與語意 | 採用：speech-information-probes-en2021 |

## 數值產物

- experiments/20261114-self-supervised-english.py
- notebooks/20261114-self-supervised-english.ipynb：13個code cells順序實跑，stdout與3個圖像display outputs已保存。
- experiments/output/20261114-self-supervised-english/results.json
- assets/diagrams/20261114-ssl-qa-windows.png（1440×792）
- assets/diagrams/20261114-ssl-language-shift.png（1440×792）
- assets/diagrams/20261114-ssl-collapse.png（1440×720）

QA梯度有限差分最大誤差1.70e-10；一步head更新loss 1.9751114028→1.7218973320；causal一次批次與逐前綴logits最大差0。視窗與線性探針數值均由上述Notebook產生。

## HTML與行文

已讀video-to-illustrated-lesson、im-human與direct-answer-no-preemptive-defense。已讀現代網頁html／responsive-table完整指南（暫存檔mwg-guide-7216-1794598330007.md）。新HTML使用圖片width/height、第一張eager、其餘lazy；表格包含caption、thead、th scope，外層可鍵盤捲動。圖說描述原理與差異，來源鏈接回原秒數。
