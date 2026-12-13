# RNN：原課、投影片與算例閱讀路線

兩支官方 MP4 共約 140 分鐘。講義先沿原課走完 RNN／LSTM，再把 CTC、attention 與整段解碼拆成能動手重算的步驟。

## 原課與版本

| 來源 | 內容與讀取範圍 |
|---|---|
| [Part 1](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/RNN1.mp4) | 48:59.228；與 xCGidAeyS4M 同錄影，完整 662 段作者字幕、148 候選幀。 |
| [Part 2](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/RNN2.mp4) | 90:49.305；與 rTqmWlnwz_0 同錄影，完整 1,203 段作者字幕、275 候選／補幀；87:10 後課務以 Audio API 補轉錄。 |
| [官方 PDF](../pdf/ml2017-rnn.pdf) | 89 頁文字與圖面全讀。 |
| [官方 PPTX](../pptx/ml2017-rnn-pptx.pptx) | 89 張投影片，37 張非空講者備註全讀。 |

官網把這堂課標為 2016/12/30。新 MP4 與既有 YouTube 錄影的全段 20 秒取樣畫面相符；Part 2 兩處舊檔黑幀另用前後一秒畫面比對。字幕得以沿用，片尾課務再補語音。

## 沿時間讀

| 原課區間 | 內容 |
|---|---|
| Part 1 0:00–2:04 | 訂機票、destination／time；同一個 Taipei 的標籤依前文改變。 |
| Part 1 2:04–3:44 | one-hot／other；Gandalf、Sauron；apple 的 app、ppl、ple 與 26³ 字元座標。 |
| Part 1 3:44–5:54 | arrive 與 leave 的語境，逐詞分類為何需要記憶。 |
| Part 1 5:54–7:03 | 上一個 hidden state 帶著更早輸入的資訊。 |
| Part 1 7:03–10:59 | 全一權重、線性單元三步動畫；改詞序後狀態與輸出一起變動。 |
| Part 1 10:59–13:29 | 同一網路重複使用；展開圖中的 copy 是同一組參數。 |
| Part 1 13:29–14:21 | 每一層各有自己的時間狀態。 |
| Part 1 14:21–15:21 | Elman 回傳 hidden、Jordan 回傳輸出；口頭的效果比較保留課堂語境。 |
| Part 1 15:21–17:48 | 雙向讀取前後文；反向狀態與離線完整序列。 |
| Part 1 17:48–22:28 | 三道門與內容、Long Short-term Memory 的命名。 |
| Part 1 22:28–28:00 | sigmoid 門、加法記憶、讀出轉換與保留條件。 |
| Part 1 28:00–36:51 | 完整九步輸入與清除／寫入／讀出動畫；藍色 cell 值在更新前，候選和輸出用線性轉換。 |
| Part 1 36:51–40:18 | 一個單元換成四組 affine 變換，參數量的比較基準。 |
| Part 1 40:18–45:56 | 向量 cell 與 hidden 的元素乘法、整層 LSTM。 |
| Part 1 45:56–47:03 | hidden feedback 與 peephole。 |
| Part 1 47:03–48:59 | Keras SimpleRNN／LSTM／GRU；GRU 參數口述的基準差異、片尾。 |
| Part 2 0:00–1:38 | 第二段開場與投影調整；教學內容由 1:38 開始。 |
| Part 2 1:38–4:21 | 每時間點 cross-entropy、句子間可重排，句內詞序保留。 |
| Part 2 4:21–5:56 | BPTT 展開與共同參數。 |
| Part 2 5:56–12:18 | 藍／綠訓練曲線、NaN、陡坡與 clipping；口頭 15 門檻。 |
| Part 2 12:18–18:21 | 一千步線性遞迴的 999 次乘法，1／1.01／.99／.01。 |
| Part 2 18:21–22:53 | LSTM 的直接保留路與 forget gate 條件。 |
| Part 2 22:53–24:35 | GRU 耦合與簡化；接既有參數手算。 |
| Part 2 24:35–26:19 | IRNN 的 ReLU＋identity 初始化、Clockwork、SCRN。 |
| Part 2 26:19–30:05 | 五級情緒標籤、長句關鍵詞抽取與 attention。 |
| Part 2 30:05–35:10 | 聲學時間點與較短文字；blank、重複字、所有合法對齊的機率加總。 |
| Part 2 35:10–36:40 | HIS FRIEND'S 例子的字元、真正空格與 blank。 |
| Part 2 36:40–40:52 | machine learning→機器學習慣性、PTT 接龍與斷；原課講生成，teacher forcing 另由原論文補齊。 |
| Part 2 40:52–43:19 | 語音直接翻譯與 alignment 圖；圖中是法語到英語，原論文另列 Google ASR＋SMT baseline。 |
| Part 2 43:19–45:46 | John has a dog 的句法樹、逐深度走訪與括號序列。 |
| Part 2 45:46–49:16 | white blood cells destroy infection 與調序；文字 autoencoder、Skip-thought、階層表示。 |
| Part 2 49:16–54:27 | 可變長語音壓成固定向量、離線建庫／線上檢索、fear／near／fame／name。 |
| Part 2 54:27–55:42 | 約四萬句電視影集與辯論對話；3284 秒將 autoencoder 更正為 sequence-to-sequence。 |
| Part 2 55:42–58:44 | 早餐／整堂課記憶比喻、reading head／controller；NTM 加入寫入。 |
| Part 2 58:44–61:35 | Greg→frog→Brian→yellow 三 hop；五句節錄與原表八句補齊。 |
| Part 2 61:35–62:41 | 香蕉與鬍子問題；圖像區域各轉成向量後依問題讀取。 |
| Part 2 62:41–67:00 | 五分鐘 TOEFL 音訊、Venus 雲來源、ASR／問答架構、選項基線與課堂長條圖。 |
| Part 2 67:00–79:30 | 完整輸入與輸出依存、至少五個標籤、frame error 與 phone sequence error、Bayes prior 修正、HMM／CRF／structured SVM。 |
| Part 2 79:30–87:10 | GAN／conditional GAN 的 learned inference 觀點、藍鳥條件例、參考連結。 |
| Part 2 87:10–90:49 | ML／MLDS、Deep Learning Part II／III、2–4 人、作業合併、加簽與 HW0；完整 Audio API 補段。 |

投影片 62–66 頁的 video／image captioning 範例在錄影中略過，講義另依官稿補上。第 79 頁的延伸閱讀連結保留在官方 PDF。

## 原論文：需要哪個步驟，再讀哪幾頁

表中頁碼都是 PDF 頁碼。全文與相關頁閱讀範圍分別列出。

| 論文 | 本篇實讀與用途 |
|---|---|
| [Listen and Translate: A Proof of Concept for End-to-End Speech-to-Text Translation](../papers/20261121-spring2017-rnn-legacy-full-listen-translate2016v1.pdf) | 全文 5 頁；合成法語到英語、BTEC 分割、listener、訓練對齊圖及 Table 3。 |
| [Neural Attention Models for Sequence Classification: Analysis and Application to Key Term Extraction and Dialogue Act Detection](../papers/20261121-spring2017-rnn-legacy-full-keyterm2016.pdf) | 全文 5 頁；輸入 embedding 的 cosine attention、exp／sigmoid 正規化、多標籤目標、資料分割與 Table 2。 |
| [Grammar as a Foreign Language](../papers/20261121-spring2017-rnn-legacy-full-grammar2015.pdf) | 全文 9 頁；樹線性化、XX 標籤、訓練資料條件、格式修補、Table 1 與 attention 圖。 |
| [Hierarchical Attention Model for Improved Machine Comprehension of Spoken Content](../papers/20261121-spring2017-rnn-legacy-full-ham2016.pdf) | 作者讀 PDF 2–5 頁；獨立覆核讀全文 7 頁與原圖 2、4、5、6 頁。實讀 v3（2017-01-01）；Tree-LSTM 節點集合、key／value 投影、多答案目標與十次平均。 |
| [A Clockwork RNN](../papers/20261121-spring2017-rnn-legacy-full-clockwork2014.pdf) | PDF 1–4 頁：不同模組的更新週期，以及慢模組到快模組的 recurrent 連線。 |
| [Learning Longer Memory in Recurrent Neural Networks](../papers/20261121-spring2017-rnn-legacy-full-scrn2015.pdf) | PDF 1–4 頁：SCRN 的緩慢 context 更新、與一般 hidden state 的分工。 |
| [Towards Machine Comprehension of Spoken Content: Initial TOEFL Listening Comprehension Test by Machine](../papers/qa1-2020-toefl2016.pdf) | 全文 5 頁；選項與記憶模型、717／124／122 分割、manual 訓練與 ASR 測試、Table 1 的公布比例。 |
| [Audio Word2Vec: Unsupervised Learning of Audio Segment Representations Using Sequence-to-Sequence Autoencoder](../papers/speech-audioword2vec-1603.00982v4.pdf) | 全文 5 頁；SA／DSA、oracle 詞段邊界、重建、檢索 MAP、Table 1 與語音向量的音素替換。 |
| [A Hierarchical Neural Autoencoder for Paragraphs and Documents](../papers/wordemb2016-hierarchical2015.pdf) | PDF 1–4 頁：詞到句、句到段落的 sequence encoder／decoder；獨立覆核再讀第 3–4 頁。 |
| [On the Difficulty of Training Recurrent Neural Networks](../papers/gatedrnn2017-pascanu2013.pdf) | PDF 3–6 頁：梯度 cliff、方向與長度，第 6 頁 Algorithm 1 norm clipping。 |
| [Sequence to Sequence Learning with Neural Networks](../papers/autoregressive2017-seq2seq2014.pdf) | PDF 2–4 頁：條件序列機率、以正確前綴訓練、EOS 與生成解碼；用來補齊原課只概述的訓練步驟。 |
| [A Simple Way to Initialize Recurrent Networks of Rectified Linear Units](../papers/fall2017-irnn2015.pdf) | PDF 1–2 頁：ReLU RNN 的 identity 初始化；沿正區域保留狀態與 Jacobian 的條件。 |
| [End-To-End Memory Networks](../papers/attention2018-memory2015v5.pdf) | PDF 2–3 頁單層／多 hop 方法與第 11 頁完整八句 Greg 例子；沿既有原論文覆核核對課堂五句節錄。 |
| [Connectionist Temporal Classification](../papers/asr3-ctc-graves2006.pdf) | PDF 2–6 頁：路徑映射、blank、forward-backward、序列目標與 softmax logit 梯度；沿既有 CTC 來源補手算。 |

## 動手重算

- [本次 Notebook](../../notebooks/20261121-ml2017-rnn-supplement.ipynb)：42 格、20 格已執行程式；12 組算例與三張圖。
- [前半堂 Notebook](../../notebooks/20261114-rnn-english2016.ipynb)：8 組權重共用、狀態邊界、雙向、九步 LSTM 與參數量算例。
- [本次 Python](../../assets/labs/rnn-spring2017/rnn_supplement.py) 與 [全部數值](../../assets/labs/rnn-spring2017/results.json)。
- [前半堂 Python](../../experiments/20261114-rnn-english2016.py) 與 [全部數值](../../experiments/output/20261114-rnn-english2016/results.json)。

CTC 例子枚舉四幀的 81 條路，五條合成 AA；forward 表得出同一機率 0.2204。HMM 例子列出全部 16 條路，再沿 Viterbi backpointer 找到 BBBB。每一格保留中間數字，改輸入就能觀察路徑如何改變。

## 讀結果表時的條件

- Listen and Translate 的 alignment 是訓練期間畫面；Agnes 的結果使用七份參考翻譯，ASR＋SMT 另外作 baseline。
- Grammar 的 WSJ-only 約四萬句；large 使用約一千一百萬句高信心解析與九萬人工樹。原文在 1,700 個 development 句子檢查格式。
- Key-term attention 加權的是輸入 embedding；多個正確標籤各給 1/n，候選詞可以沒有出現在原句。
- Tseng TOEFL 表列 manual 訓練、manual／ASR 測試。HAM 的 48.8±3.3% 是 phrase-level、兩 hop、ASR、十次初始化的平均與標準差。
- Greg 的完整原表有八句；課堂五句節錄省略了第一 hop 權重 .04 的 Bernhard is yellow.。
