# 任務攻略與驗證集：來源全文閱讀與圖文紀錄

日期：2026-11-10  
作者：math_lessons  
講義：training-diagnosis、generalization-validation。

## 官方課程脈絡

2021 Spring「General Guidance」的中文錄影 WeHM2xpYQpw（ml2021-spring-block-007），配合 overfit-v6.pdf（ml2021-spring-block-009）。影片先連到 HW2 音素、HW3 圖片、HW4 說話者、HW5 翻譯，接著以訓練損失分流，講 model bias、optimization、overfitting、限制模型、驗證與交叉驗證，最後用觀看數與 HW11 照片/手繪案例談 mismatch。

2022 Spring Lecture 3 的 Validation 補充錄影 xQXh3fSvD1A 與 validation.pdf，位於 ml2022-spring-t01-r004；完整推導把已訓練的候選收成 H_val，再在驗證資料上選擇。此製作紀錄只對實際閱讀的兩個 video IDs 與兩份 PDF 標記完成。

官方頁：
- https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php

## 2021 錄影與字幕

- video：WeHM2xpYQpw，實際媒體長 3082.983039 秒，960×720；sources/video/WeHM2xpYQpw.mp4。
- 作者 zh-TW 字幕：sources/transcripts/WeHM2xpYQpw.zh-TW.json 與 .vtt。
- 完整讀完 1359 段，00:20.00–51:18.60。
- 依序讀取批次：1–280（20.00–674.43）、281–560（674.43–1281.40）、561–840（1281.40–1925.53）、841–1120（1925.60–2524.94）、1121–1359（2525.07–3078.60）。
- 展開閱讀檔：.qa/math-generalization-source-cues.txt，SHA f81bb9483be3f962cbda8705b6c1009673327147f48f0352cf86cd597827bd07。

作者字幕的開頭20秒與片尾約4.4秒另外補轉聽讀：
sources/notes/author-math-generalization-boundary-asr.json，區間0–26與3070–3082.9830625。
開頭是繼續上課、介紹各作業通關攻略；末段是暫停看看有沒有問題，最後辨識語音到3082.59。0/10/19秒原畫面皆是任務攻略標題；3078/3082秒仍為General Guide。邊界內容已讀入脈絡。ASR的「作業語」「功率」依作者字幕與上下文對為「作業一」「攻略」，原始ASR檔保留。

全文閱讀涵蓋：
- 四個作業的x/答案、含參數函數、loss與尋找參數。
- model bias、更多特徵/層數、optimization、plain network 20/56層與identity延伸。
- 觀看數一至五層訓練誤差、先找到可訓練的比較模型。
- lookup記憶模型、有限訓練點之間的曲線、更多資料、翻轉/裁切增強。
- 二次曲線、參數/特徵限制、CNN共享、early stopping、regularization、dropout。
- 過度限制回到bias，complexity曲線是示意。
- public/private選擇、大量隨機候選、反覆benchmark與評估對象改變。
- train/validation切分、public回饋返回選擇、三折CV、全量重訓。
- 2月26日流量失準、學生觀看型態改變、照片到手繪的mismatch。

## 2022 補充錄影與 ASR

- video：xQXh3fSvD1A，實際媒體長535.661134秒，960×720；sources/video/xQXh3fSvD1A.mp4。
- 沒有可取得的公開字幕；全片用 faster-whisper small/int8、CPU threads=2、unbatched、無initial_prompt、condition_on_previous_text=False轉錄。
- sources/transcripts/xQXh3fSvD1A.asr.json，共191段；0.56–534.27秒全部依序讀完。處理涵蓋完整媒體。
- 展開閱讀檔：.qa/math-validation-source-cues.txt。
- 對照全部4頁PDF校正neuron/network、validation等ASR誤辨詞，正文使用繁體中文。
- 最後三段在526.57–534.27秒收束「為什麼用了validation set仍會overfitting」。
- 尾端534.27–535.661134秒另以ffmpeg volumedetect核對，最大音量−66.8dB；535秒仍是同一張結尾投影片，沒有新增教學內容。

完整內容包括H1/H2/H3各自訓練、三個固定候選的驗證loss、H_val與驗證argmin、候選數與驗證樣本數的上界，以及固定十層每層1000種寬度的組合數。

## PDF 全文

1. sources/pdf/ml2021-overfit-v6.pdf，29頁全文；文字 sources/text/ml2021-overfit-v6.json，SHA 54d5b4e2181d7f91bb6f9924219193650966493c2beefcd7ecbfb4e127840c3a。PDF第9/24/26頁另逐圖核，並以原影片關鍵幀核對講課動畫。
2. sources/pdf/ml2022-validation.pdf，4頁全文；文字 sources/text/ml2022-validation.json，SHA d4d934ed9567b5dc73dcff0de585d01ad467b48fe7a2b2d1cb35a92994ff2733。第4頁公式圖另逐圖核。

2021 PDF第24頁的文字提取順序會打亂表格列欄；實際以PDF圖與原片2765秒確認：
fold×model = [[.2,.4,.4],[.4,.5,.5],[.3,.6,.3]]，平均[.3,.5,.4]，選model1。

2021原片2819秒確認一至四層train=[.28,.18,.14,.10]k、2021驗證=[.43,.39,.38,.44]k，選三層；2928秒明列2/26三層誤差2.58k。916秒另確認第五層訓練誤差.34k。

2022原片427秒動畫過渡一瞬，上方exp顯示漏負號；489秒完整畫面已恢復−2Nε²，正文使用489與正確公式。把來源的bad-data敘述展開時，明定固定候選、獨立目標樣本、loss∈[0,1]，並自行推導選中者相對最佳候選的2ε差距。

## 關鍵幀：實際檢視範圍

使用既有 scripts/extract_keyframes.py。兩片媒體原生960×720，幀依專案預設等比儲存為1280×960；放大不增加原片細節。候選全部逐張開啟完整影像查看。

WeHM2xpYQpw共39張：
0,10,19,145,245,310,395,455,545,610,665,725,780,916,980,1095,1186,1233,1299,1356,1498,1548,1635,1712,1816,1898,1975,2048,2178,2490,2538,2725,2765,2819,2855,2928,3041,3078,3082。

xQXh3fSvD1A共12張：
45,83,136,158,196,240,311,352,427,489,528,535。

選圖按機制與動畫變化：
- 訓練與測試兩條深淺網路曲線分開保留，讓診斷依據逐步出現。
- 三點過擬合保留加入新點後的完整畫面，配明確公式實算圖。
- model restriction、資料增加、增強與mismatch各用自己的原片畫面。
- H_val先出集合，再出驗證argmin，保留兩個不同推進狀態。
- CV先看留出位置，再看完整九格分數，避免文字提取順序造成抄表錯誤。
- 重複靜態頁、僅標題與尾段作來源核對，不採入正文。

正文採用：
- training-diagnosis：19張原片幀＋1張由本文資料產生的SVG，17節，12題。
- generalization-validation：14張原片幀＋1張由本文資料產生的SVG，20節，12題。
- 兩篇合計33張不同原幀，35張圖；採用幀與章節的完整mapping見production。

兩張SVG以PyMuPDF渲染後逐張查看：
assets/diagrams/math-generalization/interpolation-family.svg；
assets/diagrams/math-generalization/selection-optimism.svg。
曲線、資料點、座標、圖例、精確期望與正文一致。

## 可重現數值與本文程式

experiments/math_generalization_examples.py完整441行，SHA 1aeb68a8481980ce7bd35fafcced444558366b27a89ef9b08df3a5869bd5e5f6。
experiments/output/math-generalization/results.json完整4181行，SHA 8868fae4220849998bd029aa62316216928f74c48313ebe5740899a498c928b3。
實跑exit0；Python3.12.14、NumPy2.5.4、float64、seed20261110。

14組：bias/optimization、identity extension、同評估條件、interpolation/new data、augmentation labels、ridge、early stopping、原片表格、分布/族群、split unit、random candidate selection、finite candidate bound、aggregation/preprocessing、nested CV/refit。
123個assertions，其中86個檢查每次fit的train/evaluation索引隔離。結果包含所有86筆fit_log。

作者全讀14組數值、全部86筆fit紀錄與檢查清單。正文4段Python片段另以HTML解析後的原碼實跑：
- checkpoint：2 / .75 / .0025。
- 學習率：.05首步(.68,.69632)，.2首步(2.72,20.11712)。
- train-only標準化與線性預測：mean1/std1/pred10。
- K候選精確期望與機率，以及N=2120。

## 交叉覆核與渲染

- root：training-diagnosis全部17節/12題；獨立查看395/916/1233/2819/2928/3041六原幀，全部通過。
- root：generalization-validation全部20節/12題通過；獨立查看WeHM2xpYQpw的2765秒、xQXh3fSvD1A的352/489秒三原幀，全部通過。採納refit段文字修訂，直接交代內層三折評估與最後全資料五折選設定的安排。
- official_catalog：完整441行程式與14組JSON，另做356項獨立精確/數值核對；全部通過。紀錄 sources/notes/catalog-cross-math-generalization-20261110.md 與 .qa/catalog-generalization-independent-review.json。
- 作者：287式實際KaTeX渲染、HTML數學文字保留、全部119個內文引用與本地檔案、4段Python、舊anchors、正解位置與控制字元檢查皆通過。
- 保留兩篇各6個原anchors；原頁沒有lab；12題正解位置各為0/1/2/3輪替。
- 各頁最後SHA與渲染報告見production、integration與各自render-check.json。
