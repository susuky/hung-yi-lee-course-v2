# ML2017 Fall HW4：來源閱讀路線

本篇主題是 Sentence Sentiment Classification。原作業、TA 程式、五題 Report 與實際可重跑的比較，放在同一條閱讀路線。

## 先看原題怎麼定義問題

[2017 保存版作業頁](../html/ml2017-fall-hw4-page-2017.html) 列出投影片、資料、RNN tutorial、Report、Kaggle 與提交入口。保存自官方 repository 的 2017-12-02 revision：
https://github.com/ntumlta/2017fall-ml-hw4/commit/96e86aa34ecada71777983dec4aabde94e6afb3f

目前同一 repository 的首頁後來改成 ML2018 Spring HW5。講義的日期、題號與規範採 2017 保存頁和這次的原投影片；版本取得記錄在 [2017-version.json](20261121-ml2017fall-hw4-full-2017-version.json)。

[25 頁官稿](../pdf/ml2017-fall-hw4-slides.pdf) 已完整讀取文字、原頁圖、PPTX notes 與連結。頁面順序：

| 原頁 | 讀到的內容 | 講義段落 |
| --- | --- | --- |
| 1–4 | HW4 題目、以 RNN 做情緒分類、資料及版本要求 | reading-map、historical-deliverables |
| 5 | i / like / you / . 逐詞進 LSTM，最後狀態分類 | sentence-score |
| 6–10 | 三種資料、word ID、embedding、480GB例子、預訓練或共同訓練 | data-files 至 joint-or-pretrained |
| 11 | 兩個完整句子的詞頻向量 | bow-counts、bow-same-input |
| 12 | 用高信心預測做 pseudo labels | self-training-loop、threshold-boundary |
| 13–16 | 原始文字格式、範例、Kaggle、id,label、accuracy | read-delimiters、unlabeled-text、historical-kaggle |
| 17–21 | 日期、GitHub 檔案、兩參數 shell 介面、分數與補交 | historical-deliverables、historical-schedule |
| 22 | 五題 Report | report-five-answers |
| 23–25 | 小老師、詢問管道、模型下載教學入口 | historical-kaggle、historical-schedule |

PPTX 第 8 頁 note 為「nice」；其餘沒有額外的實質教學講解。所有頁內連結另外保存在逐頁解析 JSON。第 25 頁的模型下載短教學保留原入口，這次講義實作的載入流程則由本包程式完整提供。

[Report 原檔](../pdf/ml2017-fall-hw4-report.pdf) 共一頁，五題與格式要求全部讀完：RNN、BoW、兩句轉折例、標點比較、semi-supervised。原件要求保留題號，合作討論需列對方學號姓名，交 Report.pdf，建議三頁。完整實驗回答在 [五題回答](../../assets/downloads/hw4-2017fall-report-example.md)。

原課表保存於 [2017 歷史頁](../html/20261115-twentyfourth-ml-introduction2017-legacy2017.html)：HTML comment 內第 154 行列 2017/11/17 HW4 與官方 repo；另一段 comment 第 188 行列 2017/12/01 HW4 手把手教學。這兩項日期及其來源性質在索引提案分開記錄。

## 再把 TA 的程式一段段走完

[2017 RNN_model.html](../code/ml2017-fall-hw4/RNN_model-2017.html) 的全文與全部 16 個 code blocks 都已讀取。主線是 DataManager → tokenizer → sequence → split → model → callbacks → self-training → testing TODO。

幾個會實際改變結果的約定：

- tokenizer 以詞頻排序，平手保持第一次出現的順序。0 給 PAD；num_words 只保留 index 小於上限的詞；未知詞略過。
- 前補與前截斷為預設。Embedding 的 mask_zero=False，PAD 列可訓練，LSTM 會處理所有 40 個位置。
- 原碼在切 validation 前建立詞表與 sequence；validation 取最前 10%，這一步沒有先 shuffle。
- to_bow 印出的字串寫 tfidf，實際呼叫 mode='count'。
- learning_rate 旗標沒有傳進 Adam()；batch_size 的旗標 type=float；兩個測試 TODO 要自行補齊。
- Dense(1,sigmoid) 搭 binary labels 是原預設。改 categorical_crossentropy 時，兩類輸出與標籤也要同步改。
- self-training 每輪重預測整個無標籤池，以嚴格門檻取句，和原 X/Y 重新拼接。原碼拼接順序為 pseudo 在前、原資料在後。
- 每輪 fit 2 epochs；EarlyStopping 的 wait 每次 fit 重設。ModelCheckpoint 的 best 可跨 fit 保留；第一次新建為 −∞，載入的 supervised baseline 分數沒有先放進去。
- 每輪 load_weights 只回載權重；Adam 的動量沒有一起回載。

[16 區塊解析](../text/ml2017-fall-hw4-rnn-code-blocks.json) 保留原文。講義的現代兩參數介面與原骨架一起提供，便於直接執行讀檔、編碼與輸出 CSV。

## 用 Keras 2.0.8 原碼釐清版本細節

全部快取在 sources/code/ml2017-fall-hw4/。這次實讀範圍如下，沒有把局部閱讀寫成整個套件全文：

| 原檔 | 實讀範圍 |
| --- | --- |
| keras208-preprocessing-text.py.py | text_to_word_sequence、Tokenizer 全 class，所有分詞/索引/矩陣模式 |
| keras208-preprocessing-sequence.py.py | pad_sequences 完整函式 |
| keras208-layers-embeddings.py.py | Embedding 完整 class |
| keras208-layers-recurrent.py.py | LSTM/GRU 的建構、build、get_constants、step；peer 另讀完整 GRU class |
| keras208-callbacks.py.py | EarlyStopping 與 ModelCheckpoint 完整 class |
| keras208-optimizers.py.py | Adam 完整 class |
| keras208-regularizers.py | L1L2 與 l2 |
| keras208-backend-tensorflow_backend.py | hard_sigmoid 完整函式 |

官方版本入口：
https://github.com/keras-team/keras/tree/2.0.8/keras

由這些原碼可以直接算出 hard_sigmoid=clip(.2x+.5,0,1)、LSTM forget bias=1、GRU reset-before、一組 bias、L2=λΣW²，以及舊版 Adam 的 ε 所在位置。EarlyStopping 在未改善的 epoch 先檢查 wait，再增加；講義的指定序列在 epoch6 停止。

## 原資料的來源與實際範圍

完整文字檔在 sources/datasets/ml2017-fall-hw4/：

| 檔案 | 列數 | 取得與比對 |
| --- | ---: | --- |
| training_label.txt | 200,000 | 2017 學生 repository 的 train_df/valid_df 合併原索引；所有文字及標籤與後續官方保存副本逐列相同 |
| training_nolabel.txt | 1,178,614 | 後續官方 ML2020 HW4 保存的同題檔；本次另核原 2017 投影片第14頁展示的十行 |
| testing_data.txt | 200,000 題 + 標頭 | 2017 repository 保存文字檔；完整內容與後續官方副本相同 |

[資料來源記錄](20261121-ml2017fall-hw4-full-data-provenance.json) 與 [歷史檔案紀錄](20261121-ml2017fall-hw4-full-data-history.json) 保留原 URL、檔案日期、原索引及比對範圍。2017 DataFrame 的文字以 pickletools literal opcodes 與字串 memo 還原，沒有執行 pickle 物件。

教學實驗先處理相同文字及標籤衝突，再以 seed17 取 training/validation/heldout，詞表只 fit training。無標籤池排除所有已出現在有標籤檔的文字與重複句。完整規則在 data-report.json、raw-subsets.json 與 split-indices.npz。

## 原規則和本篇實驗怎麼對讀

本篇新增 16 組可逐步手算的例子，另做 keep/drop RNN、BoW、RNN semi/control 五組訓練。原 TA 行為與現代實驗設定分開列在對應段落：

- 原 TA：20k詞表、128/512/256維、hard sigmoid、dropout、Dense L2 .1、前10%validation。
- 本篇實驗：6k詞表、32/48/32維、sigmoid、無dropout、Dense L2 .0001、先切split。
- 原 semi：10輪×2epochs、只回載weights、callback起始未放baseline。
- 本篇 semi/control：3輪×200updates、baseline納best、每輪回載weights+Adam，兩組採相同規則。

[Notebook](../../notebooks/20261121-ml2017fall-hw4.ipynb) 會從保存權重重算新句子、20k pool、validation/heldout、輸入變形與 CSV。需要重訓時，最後一節列出實際命令。

獨立數值核對共 16 組，887 個 numeric paths 與 137 個 exact values；23 個參數另用獨立五點差分。實訓 peer 重建完整資料、五個首步、best/last 全部推論、三輪 pseudo、teacher 回載與 20 萬筆 CSV。詳細讀取與核對方法保存在兩份 independent 報告，沒有另外重跑整段訓練。
