# ML2021 HW7 BERT 問答：來源閱讀與實跑

日期：2026-11-10  
講義：bert-question-answering-workshop  
課表項目：ml2021-spring-t01-r010  
主影片：https://www.youtube.com/watch?v=DoZlp0vfDmI  
官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php

## 已讀來源

- 中文影片全長 1266.044807 秒（21:06.045），原媒體 1280×720。原音訊完整轉錄成 401 段，逐段讀完 0–400，並與官方 PDF、notebook 和原幀交叉對照。
- 官方 PDF HW07.pdf 的 28 頁全文讀完；第 6、10、20 頁另以原頁影像確認欄位、題數、CSV、doc_stride 與影片口誤註記。
- 官方 HW07.ipynb 的 24 cells（0–23）全文讀完；展開來源為 389 行，包含所有 markdown 與程式。
- Google bert-base-chinese 的 model card、config.json、tokenizer_config.json 全文；vocab.txt、tokenizer.json 實際載入與執行。
- transformers v4.5.0 的 BertForQuestionAnswering class 1729–1821 行完整讀取，核對兩份 CE 的平均、兩個 logits 與 attention_mask。
- DRCD 原作者 README 全文；程式掃描 train/dev 共 30,460 題的主要標註。人工全文讀取選用的 8 題 train、4 題 dev 的問題、段落與答案，以及掃描輸出的 token 邊界案例與唯一 d=75 未覆蓋案例。
- BERT 原論文核讀 §3、§3.1、§3.2、§4.2；引用這些段落的輸入表示、fine-tuning、問答目標與合法 span。
- Hugging Face v4.57.1 tokenizer 文件核讀 __call__、stride、offset_mapping、char_to_token。實跑套件為 4.57.3。
- PyTorch 2.15 AMP 文件核讀 Typical Mixed Precision Training、Gradient clipping、Gradient accumulation。

英文影片 SnqP5HnOBD8 只取得 metadata，未列入本次全文來源。

## 來源路徑

| 類型 | 路徑 |
|---|---|
| 原影片 | sources/video/DoZlp0vfDmI.mp4 |
| 16 kHz 單聲道音訊 | sources/audio/DoZlp0vfDmI.wav |
| 全片 ASR | sources/transcripts/DoZlp0vfDmI.asr.json |
| 原 PDF | sources/pdf/ml2021-hw07.pdf |
| 逐頁文字 | sources/text/ml2021-hw07.json |
| PDF 原頁 | assets/slides/ml2021-hw07/page-001.webp 至 page-028.webp |
| 原 notebook | sources/code/ml2021-hw07.ipynb |
| Notebook 展開文字 | sources/code/ml2021-hw07-source.txt |
| Tokenizer／config／model card | sources/code/ml2021-hw07-tokenizer/ |
| 原問答模型實作 | sources/code/ml2021-hw07-reference/modeling_bert-4.5.0.py |
| 原作者 train | sources/data/drcd-upstream/DRCD_training.json |
| 原作者 dev | sources/data/drcd-upstream/DRCD_dev.json |
| 資料來源與授權 | sources/data/drcd-upstream/README.md |
| 原幀 manifest | sources/frames/DoZlp0vfDmI.json |
| 主來源取得紀錄 | sources/notes/catalog-bert-question-answering-acquisition.json |
| 模型參考取得紀錄 | sources/notes/catalog-bert-question-answering-reference-acquisition.json |
| 資料取得紀錄 | sources/notes/catalog-bert-question-answering-data-acquisition.json |

## 全片閱讀脈絡

ASR 使用 faster-whisper small、CPU int8、2 threads、beam size 5、VAD、無 initial_prompt，condition_on_previous_text=False，以非 batch 模式完整轉錄。第一段開始於 0.14 秒，最後一段原始結尾為 1266.13 秒，較影片尾端多約 0.085 秒；原轉錄保留不改，引用範圍以媒體長度為準。片尾是提問與下一份作業的宣布，沒有未讀段落。

| 時段（秒） | 閱讀內容與後續核對 |
|---|---|
| 0–38 | HW7、預訓練與 fine-tuning |
| 38–111 | Extractive QA、DRCD、題號與段落索引；dev 可用於訓練的歷史作業說明 |
| 115–152 | Exact Match、baseline 與交件 |
| 152–433 | 載入 BERT/tokenizer、中文與英文斷詞、encode/decode、三種輸入欄位、start/end、單題訓練後的大金答案 |
| 443–541 | 512 輸入限制、attention 長度成本、答案附近訓練視窗 |
| 541–649 | 測試視窗、分數相加、baseline 改善提示與當年時間表 |
| 652–755 | Linear LR decay、scheduler、warmup |
| 761–822 | doc_stride 為起點步距；影片翻倍字詞依 PDF 第 20 頁註記和程式定義處理 |
| 824–936 | 避免答案永遠位在中間、替換預訓練模型 |
| 937–1069 | end < start、AMP、梯度累積 |
| 1069–1211 | 當年規則與官方 notebook 全流程走讀 |
| 1211–1266.045 | CSV 完成畫面、結尾與後續課程宣布 |

## Notebook 的具體核對

- Cell 11：model 與 tokenizer 都使用 bert-base-chinese；QA 分類層另行初始化。
- Cells 12–15：課程題數、兩份清單的關係、字元標籤與分開 tokenize。
- Cell 17：q≤40、文章窗150、總長193、doc_stride150；以 mid 定位訓練視窗；dev/test 的每題多視窗張量；batch size1與 squeeze(0) 的關係。
- Cell 19：變數叫 prob，實際是 raw logits；start/end 獨立 argmax、沒有合法區域與長度檢查、decode 後去除空白。
- Cell 21：1 epoch、batch16、lr1e-4、兩個位置都正確的訓練指標、linear decay TODO、完整答案字串驗證、模型保存。
- Cell 23：原題號、ID/Answer 欄名、當年逗號處理規則。

CPU 實驗用 AST 僅載入 cell17 的 QA_Dataset 與 cell19 的 evaluate 定義，保留原始 notebook，未修改其 cell 內容。經這兩個原定義實際驗證 1970 座標、空答案、PAD 與 UNK 反例。

## 原幀檢視

35 張候選均以原尺寸逐張檢視。採用 29 張，正文每張有原檔放大連結、具體 alt、圖說與影片秒數。

| 秒數 | 採用的畫面內容 |
|---|---|
| 25 | BERT 預訓練與 fine-tuning |
| 55 | QA 模型輸出起訖位置 |
| 82 | questions／paragraphs 與測試空答案欄位 |
| 101 | 1970／繁體字，單段落多問題 |
| 138 | 當年測試題數、EM、baseline、CSV |
| 221 | Model／tokenizer 載入 |
| 260 | 斷詞、編號與 UNK |
| 288 | Encode／decode 與三個特殊 token |
| 318 | 三份模型輸入 |
| 372 | 獨立 start/end argmax 的原程式 |
| 405 | 空答案與訓練位置標籤 |
| 430 | 單題訓練後答案大金 |
| 460 | 長度預算、512 與 attention 成本 |
| 532 | 訓練答案視窗 |
| 568 | 跨視窗起訖分數表 |
| 606 | Baseline 改善順序 |
| 690 | Learning rate decay |
| 789 | 起點步距與重疊 |
| 844 | 答案置中造成的位置規律 |
| 889 | 預訓練模型選擇 |
| 949 | Postprocessing 的 end < start |
| 1005 | AMP |
| 1049 | Gradient accumulation |
| 1132 | 讀資料與分別 tokenize |
| 1154 | QA_Dataset 的 40／150／193 設定 |
| 1164 | 驗證分支的多視窗建立 |
| 1190 | 訓練迴圈 |
| 1207 | 模型保存與 Testing 入口 |
| 1211 | 推論和 ID,Answer 輸出 |

其餘已看候選：189 與 221 重複；346 與318重複；713／750與690重複；819與789重複；1258為結尾聯絡資訊。未放進正文。

## 資料版本與實際掃描

課程兩個 Drive 公開下載端點皆回404：

- 1znKmX08v9Fygp-dgwo7BKiLIf2qL1FH1
- 1pOu3FdPdvzielUZyggeD7KDnVy9iW1uC

沿影片明確指出的 DRCD 原作者 GitHub 取得 v1.3 train/dev。課程 notebook 記26,935／3,523／3,492，PDF test記3,493；原作者 train/dev為26,936／3,524。講義保留這些版本差異，實驗與CSV沿原作者字串ID，未推定原作業評分端的現存索引。

程式全資料掃描主要標註：

- train/dev 全部字元答案與原文字串相符。
- d150未被完整覆蓋：418／63題；d75：1／0題。
- q超40 tokens：554／125題。
- 答案超30 tokens：67／5題；最大長度115／38。
- 完整token邊界取出的字串多出字元：37／3題，包括9→90、2→2000、128→128KB。
- d75唯一未覆蓋train題2388-5-1，答案token207–321、長115、文章322。問題本身也很長，正文要求先讀標註再選處理方式。
- dev以題為單位的模型視窗：d150有12,297，d75有22,901。另存每個唯一段落只算一次的數量，欄位明列，正文採逐題數量。
- train/dev完整段落字串交集0；小實驗8／4題段落交集0。

原作者資料為CC BY-SA 3.0。選用原文保留在selected_examples.json，附原作者repository與授權名稱。

## 可重跑實驗

程式：experiments/bert_question_answering_workshop.py  
套件：experiments/bert-question-answering-requirements.txt  
命令：.qa\torch-env\Scripts\python.exe experiments\bert_question_answering_workshop.py

Python3.12.14、torch2.15.0+cpu、transformers4.57.3；CPU／FP32／2 threads。用原始中文tokenizer、隨機初始化2層32維4heads的小BERT，699,554參數、dropout0。從train檔按順序選8個不同段落的短答案問題，dev選4個其他段落；train全部屬文章1001。120次更新、每次4題、隨機合法視窗、AdamW lr0.003線性降到0。

本次最終執行 process 65cc02c9ea47430188f371b463c2b057，exit0；已完整收取輸出。無標籤推論路徑亦已實跑。

實際結果：

- 1970原文[4,7]→文章token[4,4]→合併輸入[18,18]，與原Dataset一致。
- 原獨立argmax選[5,4]→空；合法配對選[3,4]→北京，分數18。
- PAD分數最大時原函式→[PAD]；context mask仍選北京。
- New York原decode→[UNK][UNK]；offset原文切片→New York。
- 3題loss5.327454566955566，等於兩份CE平均。
- float64、dropout0的3題全batch與2+1按題數加權累積，梯度最大差4.718447854656915e-16；錯誤平均兩批差0.21213667735996322。
- 四次更新使用lr1e-4、7.5e-5、5e-5、2.5e-5，最後更新後歸0。
- Train EM 0/8→4/8；dev0/4，保存全部錯答。
- 模型＋tokenizer保存重載，probe start logits最大差0。
- 刪掉4題dev所有答案欄位後推論，預測字串相同。
- 預測倒序後依原ID輸出；缺漏／重複ID被拒絕；一般CSV保留逗號，歷史模式明確移除ASCII逗號。

輸出：
- experiments/output/bert-question-answering-workshop/checks.json
- experiments/output/bert-question-answering-workshop/upstream_data_checks.json
- experiments/output/bert-question-answering-workshop/selected_examples.json
- experiments/output/bert-question-answering-workshop/mini_predictions.csv
- experiments/output/bert-question-answering-workshop/comma_preserved.csv
- experiments/output/bert-question-answering-workshop/comma_historical.csv
- experiments/output/bert-question-answering-workshop/tiny_bert_checkpoint/

## 內容與頁面核對

全稿23節、29原幀、12題；每個答案索引0–3各3題。歷年繳交與計分放在details。正文的版本差異、資料掃描、小模型結果分別說明其來源與設定。

本輪HTML／KaTeX／檔案參照核對：
- 48個LaTeX片段實際交給站內KaTeX renderToString，全部成功。
- 公式經HTML解析後完整保留，沒有控制字元或破損escape。
- 113個href/src參照出現位置，站內lesson IDs與本地路徑都存在。
- 29張圖皆具alt、原檔放大連結與對應秒數。
- 報告：.qa/bert-question-answering-reference-math-audit.json

正式稿已保存 content/lessons/bert-question-answering-workshop.json，status=ready；內容與受審稿相同。

- root：23節與12題全文通過；260／405／568／789／1005／1211秒六張原幀以原尺寸抽查，圖說與本文一致。
- math_lessons：指定九節、12題、11張原幀、559行helper與714行checks全文、原notebook cells17／19及完整掃描輸出通過，沒有待修項。紀錄：sources/notes/math-cross-bert-question-answering-20261110.md。

Production：sources/production/catalog-bert-question-answering.json。來源整合：sources/notes/catalog-bert-question-answering-integration.json。正式稿的48式／113個參照稽核再次通過，exit0。桌面與手機頁面由root統一驗收。
