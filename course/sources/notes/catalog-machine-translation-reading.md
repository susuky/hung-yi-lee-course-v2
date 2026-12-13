# ML2021 HW5 Machine Translation 來源閱讀與實作紀錄

日期：2026-11-10  
講義：machine-translation-workshop  
官方課表 item：ml2021-spring-t01-r008  
課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php

## 本篇使用的來源

| 來源 | 實際閱讀範圍 | 保存位置 |
| --- | --- | --- |
| 中文助教影片 htG5WpZVQPU | 50:17.409887 完整音訊；911 段 ASR 全文，片尾另做局部重讀 | sources/video/htG5WpZVQPU.mp4；sources/audio/htG5WpZVQPU.wav |
| 中文影片轉錄 | 911/911 cues；first 0.98、原最後 cue 2979.41 秒 | sources/transcripts/htG5WpZVQPU.asr.json |
| 片尾語意／語序問答 | 2880–2955 秒，22 cues 全文 | sources/transcripts/rechecks/htG5WpZVQPU-002880-002955.json |
| 最後問答／結語 | 2955–3017.409875 秒，30 cues 全文 | sources/transcripts/rechecks/htG5WpZVQPU-002955-003017.json |
| HW05 官方 PDF | 43/43 頁全文；p9 BLEU、p18 BT 原頁另開圖核對 | sources/pdf/ml2021-hw05.pdf；sources/text/ml2021-hw05.json |
| HW05_ZH.ipynb | 117/117 cells，0–116；1571/1571 行文字 | sources/code/ml2021-hw05-zh.ipynb；sources/code/ml2021-hw05-zh-source.txt |
| HW05.ipynb 英文對照 | 59 個 code cells 與中文版比對，20 個文字差異 cell 逐項讀完；差異為註解、docstring、空白 | sources/code/ml2021-hw05.ipynb；sources/code/ml2021-hw05-source.txt |
| Fairseq 原碼 | 原 notebook 指定 9a1c497 的 6 個檔案，閱讀下列實際使用函式 | sources/code/ml2021-hw05-reference/ |
| SentencePiece 官方 README | subword／unigram、空白標記、Python train／encode／decode 介面 | https://github.com/google/sentencepiece |
| SacreBLEU 官方 README 與本機實跑 | detokenized 輸入、中文／英文 tokenizer、signature、corpus BLEU、平滑 | https://github.com/mjpost/sacrebleu |

中文影片原址：https://www.youtube.com/watch?v=htG5WpZVQPU  
PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW05/HW05.pdf  
中文 Colab：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW05/HW05_ZH.ipynb  
英文 Colab：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW05/HW05.ipynb

英文影片 1pjS5_L5REI 取得了標題、片長與字幕清單；此次未下載或全文閱讀，production 保留其原進度。英文 notebook 的 markdown 也未另列為完整閱讀。

## 音訊與術語核對

主 ASR 使用 faster-whisper small／int8／CPU，單一 unbatched process、2 threads，無 initial prompt，condition_on_previous_text=False；全片 VAD 後語音範圍 2225.28 秒，來源總長 3017.409875 秒。完整執行 591.6 秒並 exit 0。所有 911 段依序讀完，程式名與術語以官方 PDF、notebook 和原幀核對，例如 SentencePiece、teacher forcing、back-translation、binarize、JudgeBoi。

主轉錄最後停在 2979.41 秒，因此重讀 2955–3017.409875 秒。重讀內容包含「decoder 下一堂課續講」、單語資料是否屬於助教提供的資料，以及休息十分鐘的結語。原轉錄尾端的「所以是不適合」依局部重讀與投影片的資料脈絡修正解讀為：助教提供的單語資料可以用於這份作業。重讀最後一段時間戳至 3017.64，解讀邊界依實際片長 3017.409875 秒截斷；原始轉錄檔保留。

另重讀 2880–2955 秒的 22 段問答：逐字對照之外，翻譯也要處理整句語意與語序；問答後回到同學提問。兩次局部重讀皆以原音、不加初始提示完成，原始 cue 與時間保留。

投影片段、JudgeBoi 操作說明、完整 notebook 走讀與最後問答都已納入閱讀。JudgeBoi 的舊截止日、額度與計分規則放在講義的可展開歷年規則區。

## 原始程式逐段閱讀

- cells 0–31：環境、seed、英中檔案、398066／393980／4000 筆數、clean_s／len_s、配對切分、SentencePiece、joined dictionary、binary split。
- cells 33–46：config、TranslationTask、iterator、來源／目標 padding、EOS=2 右移、id／ntokens／net_input／target。
- cells 51／54／57／59／61／63：RNNEncoder、AttentionLayer、RNNDecoder、Seq2Seq、初始化、Transformer 替換與設定提示。
- cells 68／70／75／78／80／85：label smoothing、Noam、梯度累積、驗證、checkpoint 與訓練入口。
- cells 87–93：最後五組 checkpoint 參數平均、載入、依 ID 還原 prediction、兩階段之間的 raise。
- cells 96–116：反向模型、單語資料清理／斷詞、mono split、產生英文、synthetic、train1、還原 en→zh 並重訓。

Fairseq 輔助檔案實際閱讀：

- dictionary.py：__init__ 的 BOS/PAD/EOS/UNK=0/1/2/3，finalize 的次數排序與 padding_factor=8。
- data_utils.py：collate_tokens 全函式，move_eos_to_beginning 與左右 padding。
- language_pair_dataset.py：collate 全函式、__init__；來源左補、目標右補、來源長度排序、target ntokens、previous 右移。
- translation.py：load_langpair_dataset、setup_task，train/train1 的 combine 與語言副檔名尋找。
- sequence_generator.py：建構參數、finalize_hypos；預設 normalize_scores、len_penalty=1，完成句長度包含生成 EOS、略過輸入起始符號。
- preprocess.py：字典建立與 joined dictionary 的 trainpref 輸入、各 split 的 binary 路徑。

六個原始檔案與 URL 列於 sources/notes/catalog-machine-translation-reference-acquisition.json。原 notebook 未改動。

## 原幀與圖說

共抽取 35 個候選原幀，全部以原尺寸逐張檢視。正文採用 30 張，各圖可放大且連回同一秒數的原片。

採用秒數：92, 159, 211, 268, 417, 515, 565, 634, 727, 797, 878, 914, 1395, 1585, 1755, 1807, 1854, 1905, 2057, 2078, 2112, 2168, 2197, 2296, 2372, 2415, 2475, 2778, 2810, 2830。

候選 1931 秒正在捲動、文字模糊，改用 1905 秒的清楚 config。316 秒的流程清單、1301 秒登入畫面、2008 秒單筆 ID 輸出、3005 秒片尾 BT 程式畫面已檢視；正文使用其他能更直接說明該步驟的原幀。所有候選列於 sources/frames/htG5WpZVQPU.json。

圖說依實際畫面撰寫：634 秒 BT 箭頭從 target 單語端向 source 合成端；2078 秒直接列 EOS=2 的 target/previous；2778 秒顯示 ids/hyps 配對排序；2830 秒顯示 synthetic 改名為 train1 的四個檔案。

## 可執行實驗

程式：experiments/machine_translation_workshop.py，529 行。  
命令：.qa\torch-env\Scripts\python.exe experiments/machine_translation_workshop.py --threads 2 --steps 300  
依賴：experiments/requirements-machine-translation.txt。  
環境：PyTorch 2.15.0+cpu、SentencePiece 0.2.0、SacreBLEU 2.6.0。  
結果：experiments/output/machine-translation-workshop/checks.json、translations.json、prediction.txt。

實驗使用 21 組自建英中句對；17 train、4 valid，固定 valid ID 2／7／15／20。SentencePiece 僅 fit train 兩種語言。資料沒有加入大型 TED 語料。模型 41248 參數、embedding32、雙向 GRU 每方向32、decoder hidden64、40個模型字典位置，CPU 2 threads、seed73、300次更新。

主要結果：

| 核對內容 | 實跑數值 |
| --- | --- |
| train loss／token | 3.851303 → 0.677394 |
| valid loss／token | 1.076037 |
| train／valid teacher-forced accuracy | 1.0／17÷19 |
| train／valid corpus BLEU | 100／92.6065666847 |
| 4 句 valid 自由生成 | 3 句完整吻合；birds are cute . → 狗很可愛。 |
| 原 RNN 加左 PAD，hidden／logits 最大差 | 0.3602415323／0.3327603042 |
| 同權重改右補＋pack，hidden／logits 最大差 | 2.980232e-8／1.788139e-7 |
| 原 attention 的 PAD 權重 | 最大值 0 |
| 原 decoder 一次完整前綴 vs incremental | logits 最大差 1.341105e-7 |
| 原 label smoothing vs PyTorch CE | 8.881784e-16 |
| 加入額外 PAD 的 loss 差 | 0 |
| 4／7 tokens microbatch vs 同批梯度 | 最大差 1.192093e-7 |
| 同權重＋同 lr，完整 Adam vs 只載權重下一步 | 1.0923020026／0.99999999999 |
| 兩步 beam 手算 | greedy A→EOS=.36，beam2 B→EOS=.38 |
| 課堂中文例子 BLEU | raw matches 4/2/1/0，totals 5/4/3/2，exp smoothing，34.9833012527 |
| corpus vs 逐句分數平均 | 77.7050425921 vs 50 |
| 推論 ID 順序 | [20,15,7,2] 還原為 [2,7,15,20]，重複 ID 被拒絕 |

來源類別只取已讀過的官方 class 定義，以小型 nn.Module 基底介面連接；不執行 notebook 的下載或整場訓練 cells。原 51/54/57/68/70 class 對應保存於 checks.json。untied projection 分支的 output_embed_dim 未定義錯誤亦由原類別實際重現。

SentencePiece 0.2.3 首次執行報找不到 nmt_nfkc_cf 的 precompiled charsmap；切換到 0.2.0 後，同一份實驗程式完整 exit 0。正文入口與依賴檔使用已成功執行的版本。

## 審閱與顯示核對

Root 已全文讀完 21 節、12 題、529 行 helper 與全部 checks 輸出，核對 BLEU、padding、梯度、Adam 與小資料結果。提出 attention 公式 row/column 混用後，已統一為 row-vector：e Wqᵀ、q Hᵀ、a H、concat(c,e) Wcᵀ；所有表格加 table-scroll。其餘全文與程式通過。

唯讀 HTML／KaTeX／引用稽核已執行：51 個公式實際由站內 KaTeX 渲染，30 張圖皆有放大連結、alt 與對應時間碼，111 個 HTML 引用與 sources 欄位內 4 個本機路徑已核對，無控制字元或 HTML 吃掉公式。seq2seq-training-decoding 已正式落地，最終稽核 pending_lesson_ids=[]、issues=[]、passed=true，保存於 .qa/machine-translation-reference-math-audit.json。

Learning 已完整讀指定 10 節資料／評估／BT、529 行 helper、原 notebook 相關 cells 與數值／4 句 valid 輸出，通過，紀錄 sources/notes/learning-cross-machine-translation-20261110.md。

Math 已完整讀 529 行 helper、509 行 checks、原 cells 51/54/57/68/70，核對 attention、padding、cache、label smoothing、token 加權、Noam、beam 與 Adam，通過，紀錄 sources/notes/math-cross-machine-translation-20261110.md。

正式講義 content/lessons/machine-translation-workshop.json 已標 ready；21 節、30 張原幀、12 題。Production 同時記錄影片 htG5WpZVQPU 與課表作業 ml2021-spring-t01-r008；catalog、routes、build 與 UI 由 root 整合。
