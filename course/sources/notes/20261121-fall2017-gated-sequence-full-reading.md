# Gated RNN、Attention 與序列生成：來源閱讀路線

本篇對應 2017 秋季 ADL×MLDS 第 5 堂，10 月 30 日與 11 月 2 日兩版完整錄影。先看原課的例子，再沿四篇指定閱讀理解實驗；每個數字保留它所屬的版本、資料集與評分方式。

## 原課

| 來源 | 本篇讀取範圍 | 讀什麼 |
|---|---|---|
| [歷年課程入口](https://speech.ee.ntu.edu.tw/~hylee/index.php) | 2017 秋季 | 課程、作業、補充資料入口 |
| [ADL×MLDS 官方課表](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html) | Lecture 5，10/30、11/2 | 兩段影片、官稿與四篇指定閱讀 |
| [10/30 週一錄影](https://www.youtube.com/watch?v=OYM7nBTHYKE) | 0–6905.451973 秒 | 全片 20 段 OpenAI Audio API `gpt-transcribe` 逐字稿；346 張每 20 秒候選幀 |
| [11/2 週四錄影](https://www.youtube.com/watch?v=3e4yf5_XyRI) | 0–7192.729252 秒 | 全片 20 段逐字稿；360 張每 20 秒候選幀；現場公式更正與問答 |
| [72 頁官稿](../pdf/mlds2017-fall-attention.pdf) | 第 1–72 頁文字與原圖 | 兩版共同主線，加上第 44–56 頁的 QA、記憶網路、NTM、stack |

兩版錄影中的口述、動畫與學生問答放回同一條學習路線。63 張入文影片幀逐張看原尺寸；另有 13 張官方頁面、3 張原論文頁面與 7 張實作圖，共 86 圖。詳細時間與檔名在 `20261121-fall2017-gated-sequence-full-figure-manifest.json`。

## 四篇指定閱讀

### 1. Show, Attend and Tell

[正式論文 PDF](../papers/autoregressive2017-showattend2015.pdf) · [PMLR](https://proceedings.mlr.press/v37/xuc15.pdf) · 課表原鏈 [arXiv](https://arxiv.org/pdf/1502.03044.pdf)

實讀 10 頁正式版。第 2–4 頁從 VGG19 的 14×14×512 annotation 走到每個詞的 attention；區分 soft context 的加權平均，以及 hard 分支抽一個位置的 latent variable。非線性 decoder 讓「平均特徵後生成」與「抽特徵、分別生成後平均」有不同結果，Notebook 用兩個數字算出來。

第 4–5 頁接 hard attention 的 score-function 梯度、baseline、entropy 與訓練。hard 分支以 0.5 機率採 expected context；另有 scalar 視覺 gate β 控制讀入 context 的量。第 5 頁的 doubly stochastic penalty 對來源位置累加 attention；本篇再推導固定長度時 τ 改變對 logits 梯度的影響。

第 6 頁 Table 1 保留 Flickr8k、Flickr30k、COCO 的 BLEU／METEOR，以及該文 BLEU 未用 brevity penalty 的設定。第 7–10 頁逐張讀成功與失敗圖；本篇沿著「當下看哪裡」解釋選對物件、動作或物種看錯的案例。來源摘要裡的 Flickr9k 字樣按實驗節的 Flickr8k 說明。

### 2. Describing Videos by Exploiting Temporal Structure

[論文 PDF](../papers/autoregressive2017-temporal2015.pdf) · [課表原鏈](https://arxiv.org/pdf/1502.08029.pdf)

實讀 9 頁。第 2–4 頁先把影片變成多個局部特徵，再比較 local 與 global temporal attention。局部 3D CNN 輸入包含 HOG／HOF／MBH 的時間資訊，另外接 GoogLeNet 外觀特徵。每個詞重新挑相關片段，使 decoder 能在同一支影片中移動焦點。

global attention 的 content score 沒有顯式全局位置；固定所有特徵後，同時重排 key/value 配對，加權和保持相同。時序線索來自已編碼時間資訊的特徵及其他架構設計。原文第 3 頁的 decoder 印式為 h=o⊙c；講義的通用 LSTM 說明沿課堂採 h=o⊙tanh(c)，各自按所屬版本閱讀。

第 5–7 頁比較 YouTube 與 M-VAD。YouTube 的 Basic PPL 33.09，Local 33.42，Global 27.89，Local+Global 27.55；加入單一部件的結果逐項看。表格、描述例子與 attention 圖放在正文的影片段落。

### 3. Listen, Attend and Spell

[實讀 16 頁預印本](../papers/asr2-las2020-chan2015.pdf) · [arXiv 1508.01211v2](https://arxiv.org/pdf/1508.01211v2) · [課表指定 ICASSP 2016 連結](http://williamchan.ca/papers/wchan-icassp-2016.pdf) · [Google Research](https://research.google/pubs/listen-attend-and-spell-a-neural-network-for-large-vocabulary-conversational-speech-recognition/)

本篇頁碼與表格使用 2015-08-20 的 16 頁作者預印本；課表的 2016 正式版 URL 留在來源紀錄。第 2–5 頁讀 listener、三層 pyramidal 降採樣、speller 與 attention。三次二合一把時間長度縮為約八分之一；比較課堂 decoder 時，要對清楚每次算 query、context、hidden 的順序。

第 5–8 頁看訓練與搜尋。10% sampling 從開始固定使用，和後面的 scheduled sampling 排程分開。beam 超過 16 後改善有限；beam 32 的 oracle WER 為 clean 4.3、noisy 5.5。Table 1 的 teacher-forcing LAS 為 16.2／19.0，LAS+Sampling 為 14.1／16.5，Sampling+LM 為 10.3／12.0；原課 14.1／16.5 對應 sampling 那列。曲線用來讀趨勢，精確數字依 Table 1。

第 8–16 頁讀長短句錯誤、attention 與附錄例子。長句常漏詞，短句較多插入與替換；正文用自己的倒序模型中「三個 0 漏掉一個」案例接回這個觀察。

### 4. Sequence Level Training with Recurrent Neural Networks（MIXER）

[論文 PDF](../papers/autoregressive2017-mixer2016.pdf) · [課表原鏈](https://arxiv.org/pdf/1511.06732)

實讀 16 頁。第 2–4 頁把 reference 前綴的 XENT、模型前綴的 DAD／scheduled sampling、soft feedback 與 REINFORCE 接起來。各步 XENT 相加就是完整 reference 的 NLL；MIXER 改成直接最佳化選定的句子評分，並在模型抽到的前綴上訓練。

第 4–7 頁讀 reward baseline、XENT 暖身與逐步延長 RL 後綴。baseline 是 hidden 接 linear regressor，MSE 訓練時將回到 RNN 的梯度停止。Table 2 的 warm start／每階段 epochs／Δ：摘要 20／5／2，翻譯 25／5／3，caption 20／5／2。

第 8–11 頁保留三項任務的架構、切分、metric 與 greedy／beam 比較。MIXER 對 ROUGE 或 BLEU 的選擇會改變結果；例如摘要優化 ROUGE 時，BLEU 有不同走勢。第 12–16 頁的 attentive encoder：word+position 經五詞窗平均作 key，value 仍為 word embedding。摘要與翻譯採 corpus BLEU；caption 依論文設定取五個 reference 中最高的句級 BLEU。

## 接課堂每張研究圖時，從這些頁開始

| 原文 | 已讀頁面 | 對應正文 |
|---|---|---|
| [Greff 2015v1](../papers/gatedrnn2017-greff2015v1.pdf) | 2–6、8、13、16–18 | 課堂箱形圖為 PDF5 Figure2：各架構 200 次中，依 validation 選 top20，再畫 test 表現；灰柱是這 20 次平均參數。PDF16 Figure9 為 TIMIT 全 1,800 次散點 |
| [Greff 後續版](../papers/gatedrnn2017-greff2017.pdf) | 1–10 | peephole、CIFG、NOAF 的操作定義；課堂原圖仍指 2015v1 |
| [Jozefowicz](../papers/gatedrnn2017-jozefowicz2015.pdf) | 全 9 頁 | PDF6 Table1 是 next-step accuracy；PDF7 MUT 的 z 乘新候選；PDF2 output gate 印作 tanh；Table3 主值 NLL、括號 PPL |
| [NAS](../papers/gatedrnn2017-nas2017.pdf) | 2–6、8–10、16 | PTB reward 80/PPL²、35 epochs、15,000 架構；sin 和 max 在擴充搜尋；Figure8 沒選 sin |
| [Cho GRU](../papers/gatedrnn2017-cho2014.pdf) | 2–3 | reset-before；z 保留舊值 |
| [Scheduled Sampling](../papers/autoregressive2017-scheduled2015.pdf) | 全 9 頁 | PDF4 三種 schedule；PDF6 COCO development；PDF8 TIMIT frame-aligned HMM-state 任務，全 model 輸入亦能有效訓練 |
| [End-To-End Memory Networks](../papers/attention2018-memory2015v5.pdf) | 1–7、11 | 三次讀取；PDF11 Greg 原表八句，官稿節錄五句省去 Bernhard is yellow. 的 0.04，因此第一 hop 顯示總和 0.96 |
| [HAM](../papers/autoregressive2017-ham2016.pdf) | 全 7 頁 | dependency Child-Sum Tree-LSTM、片語／句子記憶、TOEFL spoken comprehension、多選目標與結果 |
| [Neural Turing Machines](../papers/attention2018-ntm2014v2.pdf) | 2–9 | content／location addressing、循環 shift、erase/add |
| [Controllable External Memory](../papers/attention2018-memorylm2017.pdf) | 全 5 頁 | 位置以欄表示、讀寫先後、官稿 PDF55 算例、PTT/PTB 與部件刪改 |
| [Stack-Augmented Recurrent Nets](../papers/attention2018-stack2015v4.pdf) | 1–4 | 三種 stack 操作的連續加權與空 stack sentinel |

## 實驗與完整解答

[Notebook](../../notebooks/20261121-fall2017-gated-attention.ipynb) 按課堂順序列出 40 參數 LSTM、30 參數 GRU、attention、coverage、記憶三 hop、NTM、stack、八條 beam 路徑、REINFORCE 與 MIXER。

倒序模型保存固定資料、完整訓練歷程、best／last checkpoint 與逐題輸出。這次 Notebook 載入附帶 checkpoint，重新推論 200 筆 test 和 180 筆長序列；完整重新訓練入口同時提供。三支程式與結果都在 `experiments/` 下，詳見講義「自己重跑」段。

獨立數值覆核使用另一套前向／反向計算，未 import 作者函數作答案：機制算例 265 組、967 個值，完整雙 checkpoint 推論 26,854 組比較、176,539 個值。報告為 `.qa/20261121-gated-root-peer/numeric-peer.json` 與 `training-peer.json`。

課程功課接既有 [秋季 A2 影片描述作業（官方課表）](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html)，把 encoder、attention、teacher forcing、beam 對到作業特徵與輸出規格。
