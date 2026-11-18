# Sequence Labeling 2016：獨立互審完成

審閱者：resume_gated_rnn18。正式講義 `content/lessons/sequence-labeling-2016.json` 的 50 節、16 題與 61 張採用圖已完成全文與逐圖核對，數學、程式、實驗數字及來源對應通過。接下來由主代理完成桌面與手機整合。

## 閱讀範圍

完整讀取原片 `o9FPSqobMys` 的 215 段本地 ASR（2.90–6209.78 秒），並逐張以原尺寸開啟講義採用的 50 張原片畫面。另完整讀完 2016 Sequence 54 頁、2015 Sequence v4 58 頁、SVM^struct Tool 14 頁、2017 A1 TA 52 頁，以及 Lafferty 2001（8 頁）、Nguyen 2007（8 頁）、Tsochantaridis 2005（32 頁）。

實驗程式全文、所有保存結果與 Notebook 54 格內容均已讀完。Notebook 的 26 個程式格有連續執行紀錄、0 個錯誤及 5 張內嵌計算圖。5 張計算圖及 6 張工具／TA 採用頁也逐張以原尺寸核對，總計 61 張。

逐張圖片紀錄與修正清單在 `20261114-eighteenth-sequence-labeling2016-peer-review.json`。

## 獨立計算的結果

另寫 `.qa/20261114-eighteenth-sequence-labeling2016-peer-numerical.py`，自行列舉、計數、讀權重和推論，沒有呼叫作者實驗中的函式。

三位置算例列舉全部 27 條路徑，得到最佳 B C A、分數 11.2、log Z = 11.563844894045058。以每條路徑的特徵次數直接算出機率期望，再對全部 24 個參數做中央差分，最大差異為 7.19×10⁻¹¹。gold A B A 的 NLL 為 7.563844894；一次 learning rate 0.1 的更新後，gold 機率由 0.000518876 升至 0.001100963。loss augmentation 的 hinge 7.866666667、BIO 的合法分區函數與第一格 I-X 機率 0，也全部對上。

9/9/1 例子的 HMM 原始乘積為 V 0.45、D 0.1。從保存的條件模型權重重新算 softmax，N、a 對應的 D 機率為 0.798681774。圖中三組長條與這些值一致。

從官方 CoNLL-U 重新讀取整數 ID 的 syntactic words，按指定長度與 seed 重選 1,000／250／250 句，得到 train 14,735、dev 2,777、test 3,037 個詞，與保存資料逐句一致。重新建立特徵表、詞表和計數後，7,511 種輸入特徵、7,512 個含 padding 的索引、1,259 個詞索引及 572 個未見 test 詞次均一致。

HMM 的 START、轉移、END 與 emission 全部重新計數。三種 smoothing 的 dev 答對詞數為 2,262、2,274、2,155，選出 0.1。詞典與 HMM 的 250 句預測逐標籤吻合保存結果。

五組可訓練模型直接讀 checkpoint tensors。線性模型用 NumPy 累加特徵權重；BiLSTM 用手寫 NumPy 的 i、f、g、o recurrence 分別讀正向與反向序列，再接線性輸出層。結構模型使用另寫的 Viterbi，保存完整最佳前綴。五組的 dev 指標以及全部 test 預測都一致。

| 模型 | 答對詞／3037 | 整句全對／250 | 答對未見詞／572 |
|---|---:|---:|---:|
| 詞典 | 2418 | 41 | 187 |
| HMM | 2479 | 55 | 286 |
| 線性逐詞 | 2720 | 88 | 426 |
| 線性 CRF | 2737 | 100 | 437 |
| 線性 Structured SVM | 2751 | 93 | 444 |
| BiLSTM | 2543 | 64 | 325 |
| BiLSTM＋CRF | 2541 | 64 | 309 |

固定 CRF emission，再加入同一份轉移、START 與 END，197 個位置改標籤；答對詞 2702→2737，整句全對 86→100，答對未見詞 423→437。這個比較與另行訓練的逐詞模型有明確的區別，正文也正確分開呈現。

數值結果保存在 `20261114-eighteenth-sequence-labeling2016-peer-numerical.json`。保存預測與獨立推論的差異為 0。

## 已修正四處文字與圖說

1. `crf-update` 的「負 loss 梯度」改成「負對數概似的梯度」，讓名稱、負號和更新方向一致。
2. 5900 秒的 hybrid HMM 圖原本被條件機率豎線切斷 alt／caption，已恢復完整說明：神經網路給 P(yₜ|xₜ)，HMM 使用 P(xₜ|yₜ)，透過 Bayes rule 轉換相對發射分數。正式頁、採用圖清單與 production 記錄同步。
3. 未見詞補明「轉成小寫後，未在 selected train 出現」，Notebook 同步說明。
4. 7,512 改成「7,511 種輸入特徵，加上一個 padding 索引」，Notebook 同步。程式輸出的索引數與所有原執行結果保留。

## 來源與講法的核對

原片 HMM 圖的 N 外出機率總和確實為 1.05；正文使用包含 END 的全部外出次數解釋正規化。START 分母為句子數，END 分母為來源狀態的外出次數。

CRF 的期望特徵與 Viterbi 的最大路徑有完整推導。mixed-order HMM 圖保留課堂 alpha 定義，並交代與原論文 alpha 互補。Nguyen POS 的 Average Loss 是逐句 Hamming 比例再平均，NER 表保留 Tsochantaridis 論文的 Error 與 zero-one loss 描述。

2017 A1 的內容以跨年作業延伸呈現，已核對 48→39 phone mapping、相鄰合併、只移除頭尾 silence、instance ID join、CNN+RNN 接法與歷史繳交要求。八個 frame 的例子兩組同為 7/8 正確率，整理後的 phone edit distance 分別為 0 與 1。

## 完稿檢查

修正後內容檢查：50 節、16 題、61 張圖、26 個已執行程式格，圖片尺寸、連結與 HTML 皆 0 錯誤。141 條公式經 KaTeX 解析，0 錯誤。

production 保持 `status: in_progress`，同行審閱標為通過；剩餘工作是主代理的桌面與手機整合檢查。

