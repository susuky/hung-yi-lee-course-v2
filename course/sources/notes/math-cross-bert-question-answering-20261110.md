# HW7 BERT 抽取式問答：數學與實作交叉覆核

- 日期：2026-11-10
- reviewer：math_lessons
- 結果：通過；本輪未提出修改。
- 文章版本：.qa/bert-question-answering-workshop-draft.json，SHA-256 709f72f75d929f510f538aebecf72e0290ed09b9dcf69cb27caba29da648ae46。
- 程式：experiments/bert_question_answering_workshop.py，559 行完整閱讀；SHA-256 ac578bf8b1a39cec75503da62ff590163753d605176724d44cf67a66049ab19a。
- 輸出：experiments/output/bert-question-answering-workshop/checks.json，714 行完整閱讀；SHA-256 6be2eb1973e8decf224f00d91c78cc61c4c61cc580723ab62ebfe76d51543ca3。
- 來源程式：sources/code/ml2021-hw07.ipynb cells 17（QA_Dataset）與 19（evaluate）全文。
- 資料結果：experiments/output/bert-question-answering-workshop/upstream_data_checks.json 全部欄位與例子。
- 本輪未重新跑訓練；依作者成功實跑輸出、逐行程式追查及獨立代數核對。

## 實際閱讀範圍

完整讀過以下九節：

1. characters-tokens-and-local-positions
2. training-window
3. inference-windows
4. what-the-real-data-reveals
5. bert-head-and-loss
6. learning-rate-by-updates
7. accumulation-counts-questions
8. decode-a-legal-span
9. window-scores

12 題的題目、全部選項、answer 指向及解析皆已讀。本文其餘十四節由 root 與其他 reviewer 負責；這份記錄的文章範圍以上列九節為準。

## 獨立核對

### 三組位置與可行訓練視窗

- 包含式字元 [4,7] 對應 1970，tokenizer 合成一個文章 token [4,4]；12 個問題 tokens 加 CLS/SEP 為 14 格，因此模型標籤 [18,18]。
- 起點為 s、問題保留 q 個 tokens 時，模型標籤 a'=q+2+a−s、b'=q+2+b−s，與來源 Dataset 的 len(input_ids_question) 位移相同。
- 包住 [a,b] 的完整寬 W 視窗需 s≤a、s≥b−W+1；與合法文章起點相交後得到 low=max(0,b−W+1)、high=min(a,max(0,L−W))。
- L=350、a=148、b=151、W=150 得 [2,148]，含 147 個整數；原置中起點 74，答案視窗位置 [74,77]。
- L<W 時唯一起點為 0，實際文章長度由 make_window 保留，之後 padding 到 193。

### 推論步距與全答案覆蓋

- 原碼的 doc_stride 是視窗起點距離；range(0,L,d) 的窗數為 ceil(L/d)。L=350 時，d=150 得三窗，d=75 得五窗。
- 若答案最長 A 個 tokens，最差起點在新視窗開始前一格；要由前一窗包住整段，需 d+A−1≤W，所以 d≤W−A+1。
- W=150、d=75 對應 A≤76；A=115 時需 d≤36。
- 資料例 2388-5-1 的 [207,321] 含 115 個 tokens、文章長 322；d=75 的各窗均無法完整包住它。作者逐題結果的 train 唯一漏例、dev 全涵蓋與正文相符。
- 原作者 DRCD v1.3 有 train 26,936／dev 3,524 題；正文的 26,935 指歷史作業設定，兩份數量在文章中各有清楚定位。
- 解碼上限 30 排除全資料 train 67／dev 5 個主要標註；文章明寫小例與完整資料的選擇條件。

### BERT head、loss 與 gradient accumulation

- 正式 head 768×2+2=1,538。
- 小模型：word embedding 676,096、position embedding 6,176、type embedding 64、embedding LN 64，合計 682,400；兩層各 8,544，加 QA head 66，總計 699,554。
- 每題 loss=(CE_start+CE_end)/2，batch 再平均；序列位置是 CE 類別。模型和兩 CE 手算均 5.32745457。
- 原實作的 CE 分母包含整條輸入的 logits；context_mask 在解碼控制合法候選。文章有明確交代。
- 三題拆成 2+1 時，(2/3)L₂+(1/3)L₁ 才等於三題平均；關閉 dropout、float64 時全 batch 與累積梯度最大差 4.718e−16，錯誤兩批等權差 0.212136677，程式與數值一致。
- ceil(26935/16)=1684，四個 microbatches 才更新一次為 421 個更新。四步 LR 實際使用 1e−4、7.5e−5、5e−5、2.5e−5，更新後 scheduler 再前進，末次之後為零。

### 合法 span 與跨窗分數

- 北京大學位於模型位置 3..6；獨立 argmax 為 start=5、end=4，來源 evaluate 回傳空字串；合法搜尋選 (3,4)，8+10=18，答案北京。單純交換會變京大。
- PAD=100 的反例在 context_mask 後被排除。
- 合法配對限制：i,j 在文章區、i≤j、j−i+1≤M；兩 head 的 logits 和為排序分數。
- 同一窗 start/end 全加常數，各自 softmax 不變，兩個分數和整體平移。兩窗最高和 [4,2] 變 [4,22]，softmax 差為零；文章說明 raw score 的跨窗排序選擇。
- offset 以原文字元半開區間切回 New York，保留空白；token 內答案如 128/128KB 的邊界例子與資料檢查一致。

### 其餘程式與輸出

- train/dev 的小資料來源、不同段落、0 exact-context overlap、隨機初始化兩層模型、120 次更新均與程式吻合。
- 小模型 train EM 4/8、dev 0/4，文章題解保持此結果。
- checkpoint 重新載入 logits 最大差零；tokenizer IDs 一致。
- 無標籤預測、按 ID 恢復 CSV 順序、缺漏/重複檢查皆與程式執行路徑相符。

## 原片圖逐張覆核

以原尺寸逐張開啟 assets/frames/DoZlp0vfDmI/ 中以下十一張：

- frame-001154.webp：Dataset 的 40、150、doc_stride 150、特殊 token 預算。
- frame-000532.webp：Training、32 格示意、答案附近視窗。
- frame-000844.webp：答案不應固定在中央的 preprocessing 提示與 mid 程式。
- frame-000789.webp：doc_stride 為連續視窗起點距離；跨界答案與重疊。
- frame-001164.webp：驗證分支 range 與各視窗清單。
- frame-000405.webp：start 9/end 2 的空答案、訓練標籤 13/14 與 backward。
- frame-000690.webp：linear decay、scheduler 及 warmup 提示。
- frame-001049.webp：多個小批反傳後更新一次。
- frame-000372.webp：兩個 argmax 與 start:end+1。
- frame-000949.webp：end<start 的 postprocessing 問題。
- frame-000568.webp：0.9/1.0 跨窗分數與位置 35..37。

十一張圖說與實際畫面對應。影片完整字幕及所有 29 張採用幀的作者閱讀紀錄由 official_catalog 保存。

## 實際 SHA

- checks.json：6be2eb1973e8decf224f00d91c78cc61c4c61cc580723ab62ebfe76d51543ca3
