# Structured Perceptron 2016：來源閱讀與製作紀錄

日期：2026-11-14  
作者：foundations_2016  
講義草稿：sources/notes/structured-perceptron2016-20261114-draft.json  
lesson ID：structured-perceptron-2016

## 來源與課表位置

- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2016-fall.php
- 2016 課表 row：ml2016-fall-t01-r024，2016/12/09；影片 metadata upload_date=20161210。
- 影片：https://www.youtube.com/watch?v=HfPw40JPays
- 原題：Structured Learning 2: Linear Model。
- 影片檔：sources/video/HfPw40JPays.mp4；960×720，1454.776625秒。
- 官方投影片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/Structured%20Linear.pdf
- PDF：sources/pdf/ml2017-structured-linear.pdf，26頁；文字：sources/text/ml2017-structured-linear.json。
- 既有來源目錄使用 material ID ml2017-structured-linear；2017課表 row021 的文字題名 Linear Dimension Reduction 與實際這個 Structured Linear 連結不符。內容依2016課表和影片原題撰寫，保留既有檔名。
- production claim：sources/production/20261114-structured-perceptron2016.json。認領前已查所有 production 與 formal lesson，沒有同片認領。

## 閱讀範圍

影片沒有作者字幕。沿用現有 .qa/asr-env GPU 管線，faster-whisper medium、CUDA float16、batch16；原 process 22c77239b0c249e1889727a71acaafa7 完成 exit0，輸出已讀到cursor590、has_more=false。

sources/transcripts/HfPw40JPays.asr.json 全部50段逐段讀完；首段1.65秒，最後1451.38秒，完整來源1454.776625秒。ASR中phi、inner product、perceptron等有錯字，數學變數均對照原幀與官方PDF。

官方26頁全文已讀；第19–26頁另逐張讀取1080×810原尺寸。所有採用圖片均已獨立檢視，未以contact sheet代替採用幀閱讀。

## 影片內容對照

| 時段 | 已讀內容 | 原幀 |
|---|---|---|
| 0:01–1:33 | 評分、推論、訓練三個問題 | 42 |
| 1:33–3:28 | 聯合特徵、逐項加權、內積、從資料學w | 106、154、200 |
| 3:28–5:26 | 框內外顏色、面積、visual words | 255、316 |
| 5:26–7:27 | 人工特徵與CNN特徵 | 405 |
| 7:27–8:49 | 摘要特徵、長度與精簡程度 | 492、510 |
| 8:49–9:45 | 搜尋排序、相關性與多樣性 | 565 |
| 9:45–10:15 | 假設能解出最高分候選 | 601 |
| 10:15–11:49 | 每筆正解大於所有錯解的訓練目標 | 665、729 |
| 11:49–14:49 | 兩張圖的圓點/星形特徵雲，同輸入內比較 | 758、789、840 |
| 14:49–18:43 | 初始化、decode、錯誤更新與perceptron連結 | 907、981、1048 |
| 18:43–20:32 | 零權重同分、第一筆更新 | 1144、1178、1219 |
| 20:32–22:01 | 第二筆解碼與向量相加 | 1275、1310、1319 |
| 22:01–23:32 | 回看兩筆，完整一輪無更新後停止 | 1348、1388 |
| 23:32–24:15 | 切到可分假設並預告下次證明、收課 | 1435 |

## 來源邊界與數學寫法

1. Hf影片在結尾預告證明，沒有講完PDF第19–25頁推導。正文明列此部分接續官方投影片，使用頁碼連結；沒有替未講段落捏造Hf時間。
2. 1178、1219秒原幀寫「φ always 0」。零權重下是分數 F=w·φ=0，特徵點仍不同。正文與圖說直接用正確算式說明。
3. 可分假設採單位向量u、共同正數δ，對全部訓練例子和所有錯誤候選成立。R界定正解與候選差向量長度。
4. 更新編號k只數錯誤更新；前例8筆次資料、4輪、5次更新分開列清楚。
5. exact argmax提供w舊·Δ≤0；平手選錯使內積等於0。原PDF第23頁的strict <0以包含平手的≤0展開。
6. 範數推導的各項都保留平方，最後是||w_k||²≤kR²。
7. 收斂由u·w_k≥kδ、||w_k||²≤kR²與Cauchy–Schwarz推出。實際夾角可以非單調；自製算例第3→4次cos下降但仍高於上升下界。
8. 停止條件是整輪預測正確，平手選到正解可通過；本例最終每筆正解都高5分。
9. 全特徵乘2同時使R、δ乘2；實際更新路徑乘2，分數乘4、排序相同，更新上界不變。
10. 原課CNN討論依2016課程背景敘述；正文只採其固定特徵抽取角色，不把當年的產品說法寫成現在產品規格。

## 原幀與圖的採用

抽取並逐張原尺寸看完28張：
42、106、154、200、255、316、405、492、510、565、601、665、729、758、789、840、907、981、1048、1144、1178、1219、1275、1310、1319、1348、1388、1435。

正文選用19張：
42、106、200、316、405、510、565、601、665、758、789、840、1048、1178、1219、1275、1319、1348、1388。

154是內積推導中間動畫，以200的完整式採用；255只顯示第一個顏色特徵，以316完整特徵清單採用；492是摘要特徵的中間動畫，以510完整清單採用。729、1144只顯示初始局部；907/981與1048重複演算法版面。1319較1310完整呈現綠色差向量相加。1435保留來源邊界閱讀，不重複放正文。

正文另用官方PDF第19、23、24、25頁和兩張自製計算圖。原幀960×720、PDF頁1080×810、weight-path1280×620、proof-bounds1280×560。兩張計算圖均已實看；proof-bounds右圖標題改為「stays below the bound」，與長度平方可下降的數據一致。

## 實算與Notebook

- experiments/structured_perceptron_2016.py
- experiments/structured_perceptron_2016.ipynb
- experiments/output/structured-perceptron-2016/results.json
- assets/diagrams/structured-perceptron2016/weight-path.webp
- assets/diagrams/structured-perceptron2016/proof-bounds.webp

兩筆資料各兩候選、A先列、平手選A。B為正解。差向量(1,3)、(1,−2)；更新路徑(1,3)→(2,1)→(3,−1)→(4,2)→(5,0)。每輪錯誤2、1、2、0。u=(1,0)、δ1、R√10、上界10。

全部特徵乘2：5次更新，w=(10,0)，δ2、R2√10，上界10。相反標註固定5輪、9次更新、最終正確率1/2。候選同特徵的例子差向量0，3輪權重維持0。反轉兩筆順序，錯誤分布2、2、1、0，仍5次更新。

Notebook自帶標準函式庫核心定義。9個code cells在相同namespace內順序實際exec，stdout與execution_count已寫回。執行紀錄：.qa/structured-perceptron2016-20261114-notebook-execution.json，all_executed=true。獨立程式exit0，結果輸出已完整讀取。

## 內容與顯示檢查

- 24節、24題，每題有解答解釋。
- 142個KaTeX公式用專案實際KaTeX renderToString執行，0錯誤。
- 25張正文圖、28個不同local targets全部存在；圖片實際大小符合宣告，24題答案索引有效。
- 記錄：.qa/structured-perceptron2016-20261114-content-assets.json。
- 已依前批354px瀏覽器/301px正文的經驗，將長式自然分行，保留正常字級；實際UI由root整合後驗收。
- 互審已交 /root/english_rnn_continue。production維持in_progress，待內容互審與root整合/UI。
