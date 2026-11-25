# 2017 Fall Delta Chinese QA：閱讀與實作路線

## 課堂來源

這篇沿 2017 秋季課表的 Final QA 正式教學投影片整理。課表列的是投影片與討論頁；本列沒有錄影 ID。

- 課表：https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML17_2.html
- 正式 Slides：https://docs.google.com/presentation/d/1WQ2m6CbnCTkgUoDca782GPk9sqnCLxkc-hPxfg8y9p4/edit#slide=id.p
- 本地 PDF：[19 頁正式投影片](../pdf/20261120-ml2017fall-final-qa.pdf)
- 本地 PPTX：[原始投影片與附註](../pptx/ml2017-fall-final-qa.pptx)
- 討論頁：https://www.facebook.com/notes/machine-learning-2017-fall/final-qa/450518728682943/

PDF 的 19 頁全文與 19 張原頁已逐頁閱讀；PPTX 的 19 頁文字、超連結及 7 份非空附註均已讀。討論頁取得的公開回應可見文字是「Facebook」，保存於本地 acquisition 記錄；本文的技術說明沿正式投影片與下列具名論文。

| 官稿頁 | 讀什麼 | 講義接到哪裡 |
|---|---|---|
| 1–3 | Delta QA、資料使用規則、baseline／hint 日期與章節順序 | task、baseline-and-course-notes、reading-route |
| 4–6 | 文章＋問題→連續片段；英國、GAI和PG ONE 兩例 | task、naval-example、mixed-answer |
| 7 | Embedder／Encoder／Interaction／Answer 與三條 optional dotted links | architecture、optional-connections、lab-encoder |
| 8 | word／character embeddings、OOV | embedding-choices、oov-and-copy、shared-embedding |
| 9 | Luong global attention；附註的 attention-over-attention 提示 | attention 系列、AoA 系列 |
| 10 | start／end 與 sequence／pointer 的比較 | pointer 系列、sequence 系列、兩模型實訓 |
| 11 | precision／recall／F1，SQuAD 參考 | f1-formula、tokenization、macro、text-and-position |
| 12 | jieba繁中、gensim 與 baseline 提示 | baseline-and-course-notes |
| 13–15 | JSON 格式、原稿數量、Guangzhou 範例 | data-shape、data-versions、guangzhou-json |
| 16–17 | id／answer_text，零起算原文字元位置 | submission-format |
| 18–19 | FAQ 及當年助教聯絡資訊 | baseline-and-course-notes |

PPTX 非空附註在第 6、9、11、12、14、15、17 頁。第 11–12 頁留下 EM/F1 的編稿提問，第 15 頁有起點 0/1 的提問；正式投影片第 11 頁採 F1，第 17 頁明寫從 0 起算。講義依正式頁面說明評分與輸出，並記錄原始附註。

## 三篇原論文

### Luong et al., EMNLP 2015

[Effective Approaches to Attention-based Neural Machine Translation](../papers/finalqa2017-luong2015-publisher.pdf)

來源：https://aclanthology.org/D15-1166.pdf

正式版本 10 頁全文已讀。原尺寸讀圖頁為 PDF 3、4、5、6、8。

- 第 3 頁：Figure 2、global attention、目前 hidden→attention→context→attentional vector→詞分布。
- 第 4 頁：local-m、local-p，預測中心及 Gaussian 權重，σ=D/2。
- 第 5 頁：input feeding，把前一步 attentional vector 串入下步輸入。
- 第 6 頁：WMT14 tokenized BLEU 的同表比較；14.0→16.8→18.1 依次是 baseline、global attention、再加入 input feeding。
- 第 8 頁：alignment 分析的條件與 footnote 14。content-based attention 的原文 alignment 分析對前一輸入詞取對齊；圖與當前輸出詞的關係依原文步驟閱讀。

### Rajpurkar et al., EMNLP 2016

[SQuAD: 100,000+ Questions for Machine Comprehension of Text](../papers/finalqa2017-squad2016-publisher.pdf)

來源：https://aclanthology.org/D16-1264.pdf

正式版本 10 頁全文已讀。原尺寸讀圖頁為 PDF 1、2、7、8。原論文明註實驗使用 SQuAD v1.0；107,785 題、536 篇文章等數字沿這個版本。

- 第 7 頁：答案 tokens 的 multiset overlap；一題多參考答案取最佳分數，再對題目做 macro 平均。
- 第 8 頁：原 log-linear 模型、51.0 F1、人類 86.8 F1、找對句子 79.3% 的各自條件。
- 另完整讀取 AllenAI 保存的官方 v1.1 scorer：[evaluate-v1.1.py](../code/finalqa2017-squad-evaluate-v1.1.py)。
- scorer 會 lowercase、刪 ASCII string.punctuation、刪 a/an/the，再按空白切詞。中文實驗在本文明定自己的 token 單位；本篇採原 code points，含空白與標點。文字 EM 使用完整原字串相等，位置 F1 使用原文位置。

### Cui et al., ACL 2017

[Attention-over-Attention Neural Networks for Reading Comprehension](../papers/finalqa2017-aoa2017.pdf)

來源：https://aclanthology.org/P17-1055.pdf

正式版本 10 頁全文已讀。原尺寸讀圖頁為 PDF 2、3、4、6；Figure 1 的完整架構與 caption 另裁出入文。

- 第 2 頁：cloze 任務，通常預測 document 內的一個詞；CNN 與 Children’s Book Test 設定。
- 第 3–4 頁：D×Q matching matrix；α 的每欄沿文件 softmax；另一支每列沿 query softmax，再沿文件平均成 β。
- 原 Eq.10 印成 αᵀβ；按前述 α 以各 query 排成欄的形狀，本文實作用 s=αβ，得到 D 維位置分布。
- 同一答案詞出現在不同位置時，把位置機率相加。第 5–6 頁另有 5-best reranking 與資料集條件。
- 本篇自製中文區間模型採問題感知的文章表示加端點頭；AoA 的單詞加總另以 3×2 手算保留。

## 2017 作業資料

公開保存：https://github.com/jacksukk/ML2017Fall_Final_QA

完整本地檔：
- [train-v1.1.json](../data/ml2017-fall-final-qa/train-v1.1.json)
- [test-v1.1.json](../data/ml2017-fall-final-qa/test-v1.1.json)

| 版本 | train段落／題數 | test段落／題數 |
|---|---:|---:|
| 官稿第14頁 | 4,404／14,611 | 500／1,741 |
| 公開保存 JSON | 4,403／14,611 | 479／1,741 |

保存 train 有 719 篇文章，test 有 140 篇。全部 14,611 個標註都能以 answer_start 切回答案；其中 4,590 個答案文字在相應段落出現多次。Guangzhou 範例中的2200，保存檔仍從139開始；截圖與保存檔的個別 UUID、其他字串位置依各自版本記錄。

## 可重跑實驗

固定算例 14 組：字元 offsets、Unicode、padding mask、attention 及反傳、AoA、18參數共享 pointer、合法區間、條件終點、F1、macro/多參考、teacher forcing/EOS、視窗、訓練詞彙表與原資料逐筆位置。

兩模型實訓：
- 先按文章切分575／72／72篇，再以長度條件篩選並抽512／96／96題。
- 16維字元embedding、每方向16維BiGRU、32維互動表示。
- 同一份encoder初始權重，各自更新；同600組batch，每組16題。
- Adam .003、gradient norm上限5，驗證最低NLL選模。
- pointer best第100步，sequence best第300步；原last第600步也保留。
- 文字F1採原字元；另列位置F1、EM、copy狀態。
- 原問題與輪替問題的96題逐筆比較，76題pointer區間不變。
- Notebook預設重算小例子與載入權重推論，重訓由獨立指令啟動。

獨立覆核：
- [14組數值](20261121-ml2017fall-finalqa-independent-numerics.json)：819比較，682數值與137 exact，含所有原答案座標。
- [實訓與推論](20261121-ml2017fall-finalqa-independent-training.json)：50,690比較組，1,788,279數值與34,887 exact；六checkpoint、18組逐題輸出、輪替問題、首步梯度與Adam均已核。
- [Notebook執行記錄](20261121-fall2017-finalqa-full-notebook-run.json)：55格、27code、9張輸出圖。
