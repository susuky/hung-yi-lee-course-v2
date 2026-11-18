# BERT 三個故事：DUAL 與人工資料獨立內容審查

審查者：tutorials_2022  
日期：2026-11-14  
稿件：`sources/notes/20261114-bert-three-stories.lesson.json`  
範圍：第 13–22 節 DUAL、第 23–27 節人工資料；另完整閱讀 `content/examples/bert_three_stories_2022.py`。

## 結論

全篇的計算、表格、實驗條件與主論文相符。前半與後半的獨立內容審查均已完成；DUAL 終點邊界與 conversion rate 分母的兩處補充已實際回讀正文確認，內容審查通過。正式網頁的整合與 UI 檢查由 root 接續。

## 實際閱讀的來源

| 來源 | 閱讀範圍與用途 |
| --- | --- |
| [DUAL v3](https://arxiv.org/abs/2203.04911v3)；本地 `sources/pdf/bert-stories-dual-v3-2022.pdf` | 第 1–4 頁全文，核對方法、Table 1–3、FF1/AOS、WER 分組與討論 |
| [On the Transferability of Pre-trained Language Models: A Study from Artificial Datasets v2](https://arxiv.org/abs/2109.03537v2)；本地 `sources/papers/ml2023-aacl-artificial-data-2022.pdf` | 第 2–6 頁全文，並重讀第 7.1–7.2 節；核對人工資料生成、Table 1、任務指標與實驗設定 |
| [作者 DUAL 程式庫](https://github.com/DanielLin94144/DUAL-textless-SQA) | 實讀 train.py、code_answer.py、evaluate-dev.py、utils.py 的訓練標籤、時間轉換與指標程式 |
| 原片 `Pal2DbmiYpk` 的五張原幀 | 2395、2460、2888、2995、3148 秒，以原尺寸 640×360 逐張實看，核對模型圖、WER 圖、paired 與 Shuffle 圖 |

讀取的公開程式另存為：

- `sources/notes/20261114-peer-dual-source-train.py`
- `sources/notes/20261114-peer-dual-source-code_answer.py`
- `sources/notes/20261114-peer-dual-source-evaluate-dev.py`
- `sources/notes/20261114-peer-dual-source-utils.py`

以上程式只用於閱讀與對照。

## 建議補入：起訖單位與累積邊界

位置：第 17 節 `run-length-and-time`。

教材把單位起點 s 與終點 e 都包含在答案內，因此 `counts=[3,2,5]`、`s=1,e=2` 對應 `[0.06,0.20)` 秒；終點累積前三個 count。算例與正文相符。

實際讀取的作者檔案完整網址：

- [GitHub：evaluate-dev.py](https://github.com/DanielLin94144/DUAL-textless-SQA/blob/main/evaluate-dev.py)
- [Raw：evaluate-dev.py](https://raw.githubusercontent.com/DanielLin94144/DUAL-textless-SQA/main/evaluate-dev.py)

作者 `idx2sec` 位於第 190–196 行。關鍵原碼摘錄如下，省略了中間的起點處理與加總：

```python
end_frame_idx = torch.repeat_interleave(torch.ones(context_cnt[:pred_end_idx - context_begin].size()), context_cnt[:pred_end_idx - context_begin])
return float(start_idx*0.02), float(end_idx*0.02)
```

這個函式對終點取 `counts[:end]`。因此教材的含終點單位索引 `(1,2)`，在這個累積邊界介面中要傳 `(1,3)`。若使用完整序列位置，還要分別加上 `context_begin`；該函式會扣回這個位移。

可直接補入的文字：

> 本節手算採包含起訖單位的索引。接作者的 `idx2sec` 時，終點改傳下一個邊界 `e+1`。因此這個例子的邊界索引是 `(1,3)`，得到 `[0.06,0.20)` 秒；完整序列的位置再加上 `context_begin`。

本文保留自己的索引慣例即可；同時讓讀者知道接哪個函式時要換算。

## DUAL 核對結果

- HuBERT-Large 的 24 層、1024 維、20 ms 步長，以及採第 22 層特徵做 K=64/128/512 的 k-means 均相符。連續相同代碼合併後保留各段 count，才有從單位位置回到秒數的資料。
- 文字端是 Longformer-base，搭配新問答頭微調。保留文字預訓練權重與 embedding 初始化的比較交代清楚。
- NMSQA 合成語音的 train/dev 約 297/38 小時、真人 test 2.67 小時；文中的概數對應論文 297.18/37.61 小時。訓練輸入為問題與段落錄音，標籤為答案時間區間。
- Table 3 的最常見詞初始化 54.2/48.5、最少見詞 46.9/41.7、隨機選預訓練詞 51.7/46.2、embedding 重設 8.9/7.2、從頭訓練 6.1/4.9，FF1/AOS 配對正確。
- Table 2 以 v3 為準：HuBERT-64 的 dev AOS 42.2、HuBERT-128 的 test FF1 55.9 均與所引 PDF 一致。作者 README 寫作 42.4 與 56.0；教材已標示 v3，維持現有數字。
- K=512 在合成 dev 與真人 test 的差距，正文把聲學細節的解釋歸給研究者，沒有把推測寫成完成的控制實驗。
- WER 圖是把既有樣本依辨識錯誤率分組；正文照此解讀。
- 起點機率 0.7、終點機率 0.7，聯合 span 為 (1,2)，負對數 loss 約 0.71335，正確。
- 真實區間 [1.0,1.5)、預測 [1.2,1.7)，重疊 0.3 秒，FF1=0.6、AOS=3/7≈0.42857。定義與 `utils.py` 的 frame F1、audio overlap 一致。

## 人工資料核對結果

- RoBERTa-medium、每種預訓練資料約 100M tokens、六項 GLUE、三個微調種子的設定交代正確。STSB 用 Spearman，QQP/MRPC 用 F1，其餘用 accuracy；Table 1 是相對從頭訓練的分數增量。
- Flat 的規則是先抽 T/2 個符號、各複製一次、再打亂；同一符號若被多次抽中，總次數仍為偶數。單遮罩可用次數奇偶補回缺的符號；兩個遮罩時，正文保留了排列歧義。
- Shuffle-N 是每段抽一組連續整數後打亂，再串接多段。單段 N 個 token，模型為了看到同段其他位置，最壞需左右各 N−1 的視野，合計 2N−1。
- Shuffle-4 的 [9,MASK,11,8] 補 10 正確；[9,MASK,11,10] 可補 8 或 12，歧義示例成立。
- Table 1 的平均分數增量 English 20.5、Uniform −0.2、Unigram 1.3、Bigram 2.2、Flat-128 14.5、Shuffle-4/8/16/32/64 為 4.7/7.5/9.8/11.9/12.4，全部一致。
- Flat-128 的 STSB +58.5、SST −1.1；Shuffle-64 的 STSB +49.7、SST −1.7，正文依任務拆開讀，避免平均值遮住不同任務的結果。

## 原幀檢查

| 秒數 | 實看內容 | 講義對照 |
| --- | --- | --- |
| 2395 | 語音編碼器、VQ、文字模型與答案起訖頭；6.12 → 54.22 | 正文的整體結構及論文表格使用相同實驗方向；論文表格以一位小數顯示 |
| 2460 | Cascade 與 DUAL 對 WER 的分組曲線 | 正文說明分桶比較，圖意相符 |
| 2888 | 成對資料的連線及平均增量柱 | 正文補出抽樣、複製、洗牌與遮罩例子，圖文相符 |
| 2995 | Shuffle 的連續整數 1…64 | 正文清楚補出分段洗牌的規則 |
| 3148 | Shuffle-4 的兩個區段與不同 N 的結果 | 正文區分單段長度 N 與所需視野 2N−1 |

沒有修改作者稿件；索引介面補充交由 root 合併。

## 第 1–12 節補審：跨語言、語言位移與 DNA

補審日期：2026-11-14。指定的前 12 節及相關練習已逐節讀完，與後半的審查合併後已涵蓋整篇的主要教學內容；第 28–29 節的程式閱讀與實驗設計也在前次檢查範圍內。

### 實讀來源

- `sources/pdf/self-supervised-language-mean.pdf`：第 1–5 頁全文與第 7 頁輸出例子；實際檔案為 arXiv 2010.10041v4，核對第 2 頁 conversion rate 定義、第 3 頁 Table 1、第 4 頁 Table 4/5 與 MDS 設定。
- `sources/pdf/bert-stories-fake-english-2020.pdf`：第 1–4 頁全文，核對雙語實驗、Unicode 平移與第 4 頁腳註 4。
- `sources/papers/ml2023-aacl-cross-disciplinary-2021.pdf`：第 1–4 頁全文，核對固定映射、已使用詞表項目、整個模型微調、re-embedding 與 1% 訓練資料實驗。
- 原片 265、545、690、1148、1458、1605、1875 秒七張原幀，均以 640×360 原尺寸實看。
- 原片轉錄 553.84–783.70 秒，核對 MRR 的排序與 200k／1000k 的資料量單位；699.18–754.13 秒明確說明每種語言使用的句子數。

### 一處指標定義補充

位置：第 8 節 `mean-shift`。

表格中的 47.8%、90.0%、99.5% 與論文一致。正文把它簡稱為「中文 token 的比例」，需補出原研究分母：先排除來源與目標語言共有的 token，再計算只屬於目標語言的 token 比例。

依原論文第 2 頁，令來源語言 token 集合為 Vs、目標為 Vt：

- 分子：輸出中屬於 Vt−Vs 的 token 數。
- 分母：所有輸出 token 數，扣除屬於 Vs∩Vt 的數量。

建議在表後補一句：

> 這裡先排除英中詞表共有的 token，再計算剩餘輸出中只屬於中文詞表的比例。

同表的位移層為 BERT 第 10 層，可直接寫入表格說明。上述兩點已傳給 root，正文由 root 合併。

### 已核對通過

| 項目 | 結果 |
| --- | --- |
| 中文 DRCD 問答表 | 五列 EM/F1 均與 265 秒原幀一致；英文微調 63.3/78.8、中文微調 81.2/88.7，F1 差距 9.9 正確 |
| zero-shot 的資料流 | 多語預訓練涵蓋中文；本次下游微調採英文問答標籤，敘述正確 |
| 詞彙檢索與 MRR | year→年排名 1、month→月排名 3 與 545 秒矩陣一致；[1,3,2,4] 的 MRR=0.520833、Top-1=0.25、平均名次倒數=0.4，算式正確 |
| 200k／1000k | 原片說的是每種語言的句子數；稿件的單位正確 |
| 英文→中文位移 | 加上 α(μzh−μen)，二維範例 (2,4)+(2,−1)=(4,3)，正確 |
| α 表格 | α=1/2/3 的 conversion rate 47.8/90.0/99.5 與 BLEU-1 15.25/21.51/15.95 全部吻合；第 10 層設定來自 Table 1 |
| 下游測試位移 | 分類器由英文微調，中文測試加上 μen−μzh，方向正確 |
| MDS 平均來源 | 第 4 頁明定 MDS 在測試階段改表示，平均差由微調後模型在 Wikipedia 計算；正文寫法正確 |
| POS／LAS | 13 種目標語言平均 POS：66.9→67.8；LAS：50.8→50.8，與 Table 4/5 一致 |
| Fake-English | Unicode 平移保留排列與分布，拿掉字面重疊；模型接收 token ID 與 embedding，Unicode 的數值差不直接送入 Transformer，第 4 頁腳註支持正文 |
| DNA 映射 | A→we、T→you、C→he、G→she，AGAC→we she we he，與 1458 秒原幀一致 |
| DNA 微調 | 固定映射沿用已訓練 embedding，加新初始化線性頭，再微調整個模型；符合論文第 2 頁方法 |
| 初始化比較 | 沿用、re-embedding、from scratch 三種設定分清楚；1605 秒圖有些欄相同或不同，因此正文用「通常／也常」符合圖中結果 |
| 1% 資料比較 | 論文第 4.2 節與 1875 秒原幀一致：兩種初始化都將訓練 loss 壓低，再看驗證結果；正文沒有把這個實驗寫成完整資料上的結果 |

### 全篇審查結論

已完成跨語言、DNA、DUAL、人工資料與算例的獨立內容審查。需合併的具體補充共兩處：DUAL 的終點邊界介面，以及 conversion rate 的共用 token 排除規則。其餘已核對的公式、數字、資料設定與原幀敘述可通過。


## 修訂回讀確認

2026-11-14 已重新讀取稿件的 `mean-shift` 與 `run-length-and-time` 兩節。conversion rate 已完整交代共用 token 排除規則，表格改標目標語言轉換率並註明第 10 層；`idx2sec` 已交代 e+1 與 context_begin。兩處補充均正確，全篇內容審查通過。
