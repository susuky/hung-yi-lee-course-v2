# BERT 三個故事：來源閱讀與圖幀紀錄（2026-11-14）

## 作品
- draft：sources/notes/20261114-bert-three-stories.lesson.json
- 正式 ID：bert-three-stories-2022
- 來源：Pal2DbmiYpk，00:00–53:43；完整音軌 ASR 112 段讀完（0.18–3222.42秒，音訊長3222.465秒）。
- 官方課表：2022 Spring，ml2022-spring-t01-r014。
- 官方 More self-supervised (v2) PDF 49頁文字全文；原片圖表逐張閱讀，配合主論文確認計量。
- 29節、26題；39候選原幀逐張以640×360原尺寸檢視，30張選入正文。

## 覆蓋
- 00:00–06:19：多語預訓練、英文QA微調、中文測試與EM/F1。
- 06:19–13:59：詞向量平均、相似度矩陣、名次與MRR、模型及資料量。
- 13:59–22:08：語言身分、平均差向量、干預方向、α與下游詞性/句法實驗。
- 22:08–31:54：DNA/蛋白質/音樂符號映射、embedding控制、優化與1%資料泛化。
- 31:54–42:00：語音選擇題與答案區間、ASR串接、HuBERT離散代碼、文字PLM初始化、結果與WER分組。
- 42:00–53:43：反向人工預訓練、獨立取樣、成對規則、Shuffle與依賴長度，課尾研究問題。
- 官方PDF額外Fake-English：補在language-information節的details。PDF的詞級提示翻譯另是延伸研究，本篇未聲稱重做其完整實驗。

## 原幀採用
50、265、480、545、595、690、880、970、1037、1148、1310、1458、1490、1605、1875、1955、2010、2075、2138、2190、2235、2355、2395、2460、2595、2705、2810、2888、2995、3148秒。

每張原圖皆保留時間回鏈。小字表格改寫成可橫向捲動的HTML表格，圖片維持原始比例，明列width/height。未放大或重新繪製原片圖表。

## 未採用的候選
- 140：中間微調階段尚未完整展開。
- 200：QA表格，改採265秒的完整可讀畫面。
- 740：與690秒同一張圖，主要差在游標。
- 1080：位移示意中間狀態；1148含輸出與實驗表。
- 1280：中文→英文位移尚未完整展開；改採1310。
- 1698：課堂圖下方DNA/Protein標籤與論文分組對調，採1605的明確任務欄位。
- 1785：與1875同一組曲線，採較後面的泛化講解狀態。
- 2775：與2810同圖，後者補完整隨機資料解釋。
- 3085：與3148同圖，後者有依賴範圍的課堂註解。

## 原始研究
- 語言平均論文第1–5頁全文：抽取層、MDS方向、英→中conversion/BLEU-1與POS/LAS表。
- Fake-English論文第2–4頁：Unicode平移、詞表ID、雙語預訓練與評估設計。
- EMNLP2021跨領域論文第1–4頁全文：固定符號表、保留embedding、隨機分類頭、完整微調及1%資料比較。
- DUAL v3全部5頁；v2第3–4頁：課堂泛稱BERT，實際為Longformer-base；HuBERT第22層、20ms、連續重複合併、起訖loss、NMSQA、Table2/3。
- DUAL v2 Table2的K128真人FF1是56.0，該版段落為55.9；v3表格與段落一致55.9。本文使用v3。
- WER圖是依SB ASR WER分組既有dev樣本，沒有把它改寫成人工加噪實驗。人聲test與合成dev、不同ASR系統分別交代。
- 人工資料論文第1–6頁全文：RoBERTa-medium、一億token、六項GLUE、三種子、偶數次生成與Shuffle-N、分數差而非相對百分比。

## 可執行範例
content/examples/bert_three_stories_2022.py已執行exit0；輸出在experiments/output/20261114-bert-three-stories/results.json。
Notebook：notebooks/20261114-bert-three-stories.ipynb，8個code cells逐格執行並保存輸出。

重算結果：MRR0.5208333、Top1 .25；QA toy F1 .8571429；英→中(4,3)、反向(2,4)；AGAC→we she we he；run-length[3,2,5]；答案[.06,.20)秒；loss .7133499；FF1 .6、AOS .4285714；Shuffle唯一[10]／歧義[8,12]。

## 互審與呈現
tutorials_2022獨立核對DUAL與人工資料全文及主論文；獨立review檔另存。正式合併後由root做KaTeX、desktop/mobile實際頁面驗收，production在該步完成後才改complete。
