# 2022 HW5 翻譯作業：來源閱讀與製作記錄

## 交付
- 隔離整合稿：`.qa/morning-mt2022-workshop-draft-20261111.json`。
- 目標講義：`content/lessons/machine-translation-workshop.json`。
- 保留原 21 節、12 題；新增 13 節、12 題、7 個來源，合計 34 節、24 題、15 個來源。
- 原文四處調整只處理跨年銜接：開場、2021 Noam 開頭、2021 Transformer 配置標題與開頭、2021 歷史交件標題。
- 正式 lesson、catalog、production、app.js、README、build 均交由主代理整合。

## 官方項目
- 課程：ml2022-spring；課表項目：ml2022-spring-t02-r006。
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php
- 影片：https://www.youtube.com/watch?v=f8ahfk2T0kE
- 投影片：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/HW05.pdf
- Notebook：https://colab.research.google.com/drive/1Tlyk2vCBQ8ZCuDQcCSEWTLzr1_xYF9CL
- 對應現有主題：machine-translation-workshop；原正式稿已完整處理 2021 版本，2022 的位置編碼及梯度報告未收錄。

## 已讀範圍
1. 完整來源影片 37:51.422。沒有公開人工作者字幕或自動字幕；本機 faster-whisper small/int8/CPU 4 threads、unbatched、無初始提示、condition_on_previous_text=False，產生 742 cues。本次讀完 0–741 全部文字，範圍 00:00.43–37:49.98；依原畫面核對術語、數字與操作。字幕保留原始辨識文字，閱讀結論另存此記錄。
2. PDF 共 50 頁，所有文字全文、六張頁面接觸表全看；baseline、位置編碼、梯度、評分與提交頁另外對照原片原尺寸畫面。
3. Notebook 全部 111 cells（0–110），1517 行 source 文字全文；保存各 cell 與原始輸出。重點實作追到 data、SentencePiece、RNN、Transformer helper、Noam、loss、train_one_epoch、checkpoint、排序輸出、BT 完整末段。
4. Fairseq 9a1c497：SinusoidalPositionalEmbedding 105 行、PositionalEmbedding 35 行全文；utils.make_positions、transformer.base_architecture、TransformerDecoder.__init__、extract_features_scriptable 完整函式。位置表與 make_positions 直接執行保存的官方定義。
5. PyTorch 2.15 官方 clip_grad_norm_、cosine_similarity API 的定義、參數、回傳值；以本機 2.15.0+cpu 實測。
6. 原正式講義 21 節、12 題全文，以及既有 machine_translation_workshop.py 相關資料、tokenizer、TinyTranslator、訓練與推論實作。

## 影格與實驗圖
- 46 張候選原幀全部接觸表實看；來源 `sources/frames/f8ahfk2T0kE.json`。
- 23 張以原尺寸逐張檢視：130、414、487、507、628、665、685、715、799、880、945、977、1207、1321、1628、1748、1867、1948、1987、2018、2048、2141、2250 秒。
- 正文使用其中 22 張，略去 130 秒重複工作流程圖；每張都在相關段落內，有圖說與原片時間連結。
- 四張實驗圖 learning-rate、position-similarity、position-distance、gradient-norm 均已原尺寸實看。圖直接讀取保存的實算結果，位置熱圖使用 1024 個有效位置，色條 0–1；距離曲線另放大前 64，梯度曲線另放大前 40 步。

## 實算
- `experiments/mt2022_report_examples.py --threads 2 --steps 300` 在 Windows `.qa/torch-env` 實際完成，exit 0；torch 2.15.0+cpu、2 threads，計算時間 7.207383 秒。
- 原始 get_rate=0.001，再由 NoamOpt 乘 factor 2，實際更新 learning rate=0.002。補公式後第 4000 步 0.0019764235376，第 16000 步 0.0009882117688。
- 固定 sin/cos 表 1026×256，1024 個有效位置；PAD=1，正常位置從 2 起算，左／右 padding 的有效位置向量差異為 0。
- cosine 相似度只依位置距離；距離 24 為 0.590169107163，25 為 0.590468127786，局部上升。矩陣乘法與前 64 個位置 broadcasting 最大誤差 4.17232513e-7。
- 全模型梯度 [3,4] 的 norm=5，裁剪後約 [0.6,0.8]、norm=0.9999998；分開裁剪會得到合計約 1.414213。
- 21 組自建英中句對，17 train、4 valid，詞表 40，模型參數 41248。300 步中 18 步超過 norm=1；圈選真實第 1 與 11 步，分別 3.2580401897、1.6216906309，裁剪後均約 1。
- 17 句分 7/10 兩個 microbatches，共 28+46=74 tokens；加總梯度 norm 241.09498596，除 74 得 3.25804019。累積平均與整批平均的梯度最大誤差 5.96046448e-8。
- 訓練 token 平均 loss 3.85130310→0.67741868，valid 1.07593797。資料、全部 300 步、checkpoint 與位置張量皆保存於 `experiments/output/mt2022-report/`。
- 本篇呈現的 TED 398066／393980／4000 等筆數來自官方 notebook；此批實算使用上述自建短句。

## 來源差異的處理
- 2022 PDF 第 44 頁與影片 27:08 一致：baseline 4 分、code 2 分、report 4 分；第 47 頁與影片 27:20 支持報告交 GradeScope。
- 第 45 頁的 NTU COOL 4 pts、第 46 頁滿 10 分才附報告、第 50 頁 2021 聯絡資訊為殘留舊文字；講義逐一保留頁碼，採用同年度評分表與影片一致的說明。
- 2022 JudgeBoi 未選提交時採 public 最佳一份；2021 的原段落改加年度標題，各年規則保留。

## 整合待辦
- 主代理通讀、正式整合、build 與瀏覽器檢查；production 候選稿維持 reviewed=false。
- 來源閱讀、圖像實看、計算與內文已完成。正式稿尚未由本代理更新。

## 內文程式執行
9 段程式實際執行通過，含原始 Noam wrapper 的實際 optimizer 更新、保留 gnorm 的逐步記錄、JSON 保存與結果讀回。所有引用本機檔案存在、22 張原幀連結存在、公式分隔與題目答案範圍通過。紀錄：.qa/morning-mt2022-check-20261111.json。
