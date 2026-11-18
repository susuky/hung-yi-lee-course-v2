# Gated RNN 與序列生成：作者交接

狀態：peer-ready。正式講義已寫入，production 仍為 in_progress、reviewed:false；待獨立互審與 root 桌面／手機整合。

## 成品

- 正式：content/lessons/gated-rnn-sequence-generation-2017.json
- 草稿同步：sources/notes/20261114-eighteenth-gated-rnn2017-lesson.json
- 66 節、66 題，66 張影片原幀 + 19 張實驗圖 + 7 張助教頁，共 92 圖。
- 已執行 Notebook：notebooks/20261114-gated-rnn2017.ipynb；53 cells、26 code cells 全執行、0 error、19 inline PNG。
- 題解：notes/gated-rnn-sequence-generation-2017-exercises.md
- 訓練：experiments/gated_rnn2017.py
- 圖表：experiments/gated_rnn2017_figures.py
- 完整資料、權重、batch plan、抽樣 uniforms、前向值及數值核對：experiments/output/gated-rnn-sequence-generation-2017/
- 圖片逐張閱讀紀錄：sources/notes/20261114-eighteenth-gated-rnn2017-native-review.json
- 採用圖片：sources/notes/20261114-eighteenth-gated-rnn2017-selected-assets.json
- 機器交接：sources/notes/20261114-eighteenth-gated-rnn2017-handoff.json

## 完整閱讀

原片 T8mGfIy9dWM：取得 7191.545034 秒、960×720 原片；無公開字幕。原始 medium ASR 247 段與 21 個區間的 342 則重轉錄皆全文閱讀。162 張候選、18 張 contact sheets 已看，66 張採用原幀逐張原尺寸輸出核讀。

官方 seq1 58 頁、companion seq2 8 頁皆全文讀取。seq2 是已完成另一片 VdOyqNQ9aww 的 Pointer Network 材料；本 claim 只對應 T8mGfIy9dWM。兩個猜測 PPTX 回傳 404 後已停止。

完整讀取九篇主要論文，共 101 頁：

| 論文 | 頁數 |
| --- | ---: |
| Cho 2014 RNN Encoder–Decoder | 11 |
| Greff LSTM Odyssey v2 | 12 |
| Jozefowicz 2015 recurrent architectures | 9 |
| Pascanu 2013 RNN training | 9 |
| NAS 2017 v2 | 16 |
| Seq2seq 2014 | 9 |
| Show Attend Tell 2015 | 10 |
| Scheduled Sampling 2015 | 9 |
| MIXER 2016 | 16 |

另讀 ADL×MLDS 2017 Fall 官方 syllabus、assignment 與 HW2 Video Captioning TA PDF 全 53 頁，採用 p.2、10、14、18、22、36、51。A2 HTML 入口回傳 404，Google Slides PDF 可取得。正式 sources.read 僅列實際完整閱讀的論文與材料；其餘已取得的補充論文未列為全文讀過。

## 值得互審者留意的來源細節

- 2017 Fall 課表列日期 12/08；YouTube 上傳 metadata 為 11/02，正文保留不同欄位用途。
- 原片 1545 秒右側 h 標記沿用 hᵗ，依箭頭應為 hᵗ⁺¹；老師口述也修正，圖說已標明。
- LSTM 候選改記 g；GRU z 乘舊 h；MUT 表的 z 乘新候選。
- Greff NOAF 是移除 cell-output tanh，NOG 是移除 output gate；CIFG 仍保留 c/h 與 output gate。
- Greff 比較 9 結構、3 任務、每格 200 組，共 5400 次；前 10% 圖表以 validation 選擇。
- 影片 peephole 示意與 Greff canonical equations 的連線有差別。本文實驗使用無 peephole 公式。
- Jozefowicz Table 1 為 next-token accuracy；PTB 0.09 是 9%。原論文 p.2 output gate 寫 tanh，本文標準 cell 明列 sigmoid。
- NAS 主搜尋算子與另含 max/sin 的控制實驗分開說明；不宣稱論文沒有 sin。
- 影片 attention 的 decoder state 記號 z、context c，講義改用 query q、context a，避免與 cell state 混淆。
- Attention 中 α=0 的課堂圖示以近似零解釋。
- Coverage 是跨時間對同一來源位置加總；一般 τ=T/N 才匹配總量。論文的 τ=1 與對角／均勻兩種零 penalty 算例都有說明。
- 作業 p.2 11/12 更新 BLEU@1(new)≥0.65；舊 captions-average 門檻 0.25，FAQ p.52 保留舊定義。五字算例得到平均 0.6、合併多 reference 1.0。

## 已執行實驗

seed=20261114、float64、CPU。六個記憶模型各 1200 updates，三個語法模型各 600，policy 20，共 9020。所有 route 使用保存的資料、batch plan、uniforms；共用部分初值已核對。

### 最後 WRITE 的八類記憶題

12 個輸入 token：WRITE0..7、noise A/B/C、READ。Train 2944，長度 8..30；dev/test 各 1024。每條最多額外兩次 WRITE。Long-hold 每長度 256，只有第一個 WRITE。

| cell | 參數 | test correct /1024 | hold 30/48/96/192 correct /256 |
| --- | ---: | ---: | --- |
| tanh | 600 | 1020 | 256 / 256 / 256 / 256 |
| LSTM f-bias 0 | 1992 | 1024 | 256 / 256 / 256 / 256 |
| LSTM f-bias 1 | 1992 | 1024 | 256 / 256 / 256 / 256 |
| no forget | 1528 | 1023 | 256 / 256 / 66 / 55 |
| no output tanh | 1992 | 1024 | 256 / 256 / 224 / 224 |
| GRU reset-before | 1528 | 1024 | 256 / 256 / 256 / 256 |

tanh 在這道長 hold 題同樣全對，正文保留。No-forget 的 c RMS 先升後降，未寫成單調爆炸。

### 四句語法

I am ready/tired EOS、you are ready/tired EOS。Teacher / scheduled 1→0.5 / always-model，1719 參數，相同初值。抽樣時共用 2048 組 uniforms，hard one-hot 與 soft probability feedback 分別比較。

| 訓練 | 正確前綴 token NLL | hard exact /2048 | soft exact /2048 |
| --- | ---: | ---: | ---: |
| teacher | 0.347108994 | 2045 | 992 |
| scheduled | 0.414134677 | 1568 | 999 |
| model | 0.519428843 | 1004 | 1001 |

Scheduled/model 仍對固定 gold 下一字算 loss，抽到其他合法開頭時會出現標籤與實際前綴衝突，正文用具體 I/you 例子說明。Teacher 的 I→am=0.999317、you→are=0.999557；soft mix 下一字 am≈0.595648、are≈0.397835。

### 機制算例

- forget bias 0/1/2 對應 f=0.5/0.731059/0.880797；十步保留因子 0.000977/0.043604/0.281034。
- 二步 LSTM 直接 c 路徑乘積 0.522347509，完整導數 0.593985926。
- attention α≈[0.428650,0.153031,0.320743,0.097577]，context≈[0.651816,0.473774]。
- 三步二元樹列出全部 8 句，greedy ABB=.216，beam2 BBB=.324；未指定的 AA/BA 分支補成 .5 是本篇算例設定。
- Reward BBB=1、ABB=.25；J .378→.591047833，P(BBB) .324→.557912790（20 次 lr .3 精確期望梯度）。
- Reset-before / reset-after 的矩陣算例得到 [-.64,-.26] 與 [0,-.9]。

## Notebook 與作者 QA

Notebook 使用另一份 NumPy 前向實作重算保存權重與全 traces，並逐個檢查 hard/soft 抽樣 token。

- Memory logits 最大差 2.6217e-13，trace 最大差 1.7764e-15。
- Grammar forward 最大差 5.3291e-15，token mismatches 0。
- LSTM 完整導數與中央差分差 5.2911e-11。
- Attention autograd 最大差 2.7756e-17、中央差分 1.4272e-11。
- Policy 中央差分最大差 2.4341e-11；baseline 完整期望差 2.7756e-17。
- 所有 26 程式格文字輸出與 19 張輸出圖已讀。

作者檢查：
sources/notes/20261114-eighteenth-gated-rnn2017-author-qa.json。
66 節、66 題、92 圖、30 display formulas、110 local links；KaTeX、檔案、alt、尺寸、caption、題目答案、先備/related 均通過。

modern-web-guidance 已搜尋 responsive data table / responsive image sizing，完整讀 html 與 responsive-table。全部 img 有 width/height、alt、decoding；首張 eager、其餘 lazy；表格有 headers 與具名稱且可鍵盤捲動的容器；較長公式以 aligned 分行。共用 browser 留由 root 整合時做桌面與手機 UI 驗收。

## 下一步

互審者請核讀完整正文、66 題、原片 ASR、官稿、採用圖、Notebook 與上述數字。通過後由 root 更新 production complete/reviewed、同課表列的整合進度與網站建置。此輪未修改共享 app.js、catalog、routeDefs，未 commit/push。


## 完整互審完成

66 節、66 題、全部來源及 92 圖均已覆核；585 checks／2,810,538 values 通過。兩處圖說與 clipping 用字已修正。詳見 sources/notes/20261114-eighteenth-gated-rnn2017-peer-review.md 與同名 JSON。Root 可進行桌機／手機整合。
