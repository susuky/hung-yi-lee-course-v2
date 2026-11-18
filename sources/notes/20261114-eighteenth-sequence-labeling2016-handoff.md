# Sequence Labeling 18 — peer-reviewed

## 成品

- content/lessons/sequence-labeling-2016.json：50 節、16 題、50 張原片 960×720 幀、5 張實算圖、6 張來源投影片，共 61 圖。
- notebooks/20261114-sequence-labeling2016.ipynb：54 cells / 26 code cells，execution_count 1–26，0 errors；約 74.95 秒。
- experiments/sequence_labeling2016.py：Viterbi、forward–backward、CRF、Structured SVM、HMM、BiLSTM 與真實 UD 實驗。
- experiments/results/sequence-labeling-2016/：參數、資料抽樣、全部 test 預測、toy 結果與 notebook-followup.json。
- sources/notes/20261114-eighteenth-sequence-labeling2016-reading-complete.json：完整來源閱讀範圍、修正點、作業來源範圍。
- sources/notes/20261114-eighteenth-sequence-labeling2016-adopted-frames.json：50 張已逐張 native 查看原幀與正文位置/圖說。

## 來源

影片 o9FPSqobMys 全長 6210.874 秒；本地 medium ASR 215 cues（2.90–6209.78 秒）全文已讀。YouTube 描述錄於 2015/11/13；2016 官方課表 12/23 採用。講義清楚保留此年代關係。

官方 2016 Sequence PDF 54 頁、2015 Sequence(v4) 58 頁、SVM^struct Tool 14 頁、2017 A1 TA 52 頁全部全文讀完。三篇論文共 48 頁：Lafferty 2001（8）、Nguyen 2007（8）、Tsochantaridis 2005（32）。9 張 contact sheets 已看，正文 50 張原幀均 native 960×720 個別看過。工具頁 4/13、TA 頁 8/14/20/48，以及 5 張計算圖均 native 查看。

2015 新舊官方課表未列出原 HW2/HW3 入口。SVM^struct Tool 保留自己的課表列 mlds2015-fall-t01-r015，本次僅完成 PDF，未把其影片計為已讀。2017 A1 網頁 404，官方 syllabus 連結的公開 TA PDF 成功下載；正文當作明確跨年練習，包含 TIMIT、48→39、ID 對齊、trim、phone edit distance、CNN+RNN、原繳交介面。

## 需要 peer 留意的推導

1. HMM 原圖 N 出去 0.05+0.9+0.1=1.05；教師在原片注意到。正文說明計數時含 END 同列正規化，路徑乘積明示沿圖因子。
2. END 機率分母為來源標籤出現次數；START 分母才是句子數。
3. 9/9/1 反例 V 為 .9×.5=.45，D .1；條件模型實跑 400 steps，D=.7986817（L2=.002）。
4. CRF 期望用 forward–backward；原片這段泛稱 Viterbi，正文已精確區分 sum 與 max。
5. Lafferty 論文 α 是二階權重，課堂 α 是一階權重，兩者相加為 1。
6. Nguyen POS 是逐句 Hamming 比例取平均；2005 NER Table 2 按原文 Error / zero-one loss 說明，未改成 entity F1。
7. MAP AA=.35 與 token-marginal AB=.34 的例子，預期對位數為 1.05 vs 1.33。
8. 神經 posterior 接 HMM 先除 prior；CRF 接 logits 可直接用；BIO mask 同時用於 Z 與 decode。
9. 原片 cost upper-bound 說明在本文對應 Structured SVM hinge 的推導。
10. toy SSVM 用 Hamming rate 1/T；真實 batch 先用 Hamming count，再把總 hinge 除有效 token 數，正文/Notebook均列清楚。

## 已執行結果

UD English EWT r2.18，官方 train/dev/test 各獨立抽 1000/250/250 句，2–35 詞，seed 71/72/73；詞數 14735/2777/3037，17 tags，7511 個輸入特徵，加上 padding 共 7512 個索引。test OOV 572 詞次，定義為轉小寫後 train 完全沒見過。

| 模型 | 正確 token /3037 | 全對句 /250 | OOV /572 |
|---|---:|---:|---:|
| dictionary | 2418 | 41 | 187 |
| HMM | 2479 | 55 | 286 |
| linear-independent | 2720 | 88 | 426 |
| linear-CRF | 2737 | 100 | 437 |
| linear-SSVM | 2751 | 93 | 444 |
| BiLSTM | 2543 | 64 | 325 |
| BiLSTM+CRF | 2541 | 64 | 309 |

線性模型共享手工特徵；BiLSTM 那一對只用詞向量。BiLSTM+CRF 的負結果原樣保留。Notebook 執行固定同一實驗以重現輸出，沒有為提高 test 分數改設定。

Notebook 新增固定 CRF emission 比較：local 2702 詞/86句，完整 Viterbi 2737詞/100句；197位置改標，淨多對35詞與14句。Phone toy 兩組 frame accuracy皆87.5%，trim後 edit distance為0與1。

## QA

- .qa/20261114-eighteenth-sequence-labeling2016-content-check.json：61 圖路徑與尺寸、HTML 巢狀、所有本地連結、先備/相關講義、16題索引、Notebook執行狀態，0 errors。
- .qa/20261114-eighteenth-sequence-labeling2016-katex-check.json：141 個公式，0 errors。
- sources/notes/20261114-eighteenth-sequence-labeling2016-notebook-run.json：26 code cells全部依序執行，0 errors。
- 小例子 Viterbi=27路徑枚舉；log Z相同；邊際和誤差1.44e-15；解析/autograd梯度最大差1.67e-15；中央差分亦吻合。
- 獨立 peer 全文/數值核對已通過，接續 parent 的桌面/手機整合檢查。
- 未動 app/catalog，未 commit 或 push。

### Modern Web Guidance

已讀 html、responsive-table 指南 555 行。採用 “apply loading=\"lazy\" to off-screen images” 與 “DON'T apply loading=\"lazy\" to above-the-fold or hero images”：首圖 eager，其餘 lazy；61 圖皆有固有寬高、figure/figcaption。表格保留 caption、scope，外層可鍵盤捲動；程式區可捲動；解答使用原生 details/summary。


## 獨立同行審閱完成

resume_gated_rnn18 已完整讀完正文、16 題、215 段 ASR、178 頁課程／工具／TA PDF、48 頁論文及 Notebook，61 張採用圖已逐張原尺寸查看。七組 test 預測經獨立計數／NumPy 推論逐標籤一致；5 組 checkpoint 的 dev 指標亦全符。四處文字與圖說修正已同步正文及 Notebook 說明。詳見 20261114-eighteenth-sequence-labeling2016-peer-review.md、20261114-eighteenth-sequence-labeling2016-peer-review.json 與 20261114-eighteenth-sequence-labeling2016-peer-numerical.json。production 為 in_progress / peer_reviewed，剩主代理桌面與手機整合。
