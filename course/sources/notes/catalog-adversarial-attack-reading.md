# ML2021 HW10 — Adversarial Attack 完整來源閱讀

- 作者：official_catalog；日期：2026-11-10。
- 正式講義：content/lessons/adversarial-attack-workshop.json；25 節、12 題、26 張原片幀、2 張實跑圖。
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 課表 item：ml2021-spring-t01-r013；HW10 Attack，5/07–5/28；林毓宸、黃啟斌。
- 原始取得清單：sources/notes/catalog-adversarial-attack-acquisition.json。
- source/production/integration 由此份作業獨立保存；共用 catalog、index、routes 由 root 整合。

## 1. 中文助教影片：完整閱讀

- xWHpPEvkDiE：https://www.youtube.com/watch?v=xWHpPEvkDiE
- media：sources/video/xWHpPEvkDiE.mp4；1280×720；2209.843084 秒。
- audio：sources/audio/xWHpPEvkDiE.wav；16 kHz mono；2209.843125 秒。
- transcript：sources/transcripts/xWHpPEvkDiE.asr.json。
- 本片沒有可取得的公開字幕；採 faster-whisper small/int8 CPU2，unbatched，無 initial prompt，condition_on_previous_text=false，VAD、beam5。
- 原程序 f60356416dd84e469f1e68c3485021cf，exit 0，輸出讀至 cursor 1583、has_more=false；452.5 秒完成。
- 595/595 cues 全文實讀；first=0.24、last=2208.48。完整 JSON 首段輸出受 65,536-byte 限制，已沿原 process 11f47ef1271b4197a0fade4761f53c5a 補讀 65535–93353，串接 parse 成功；另以四段 cue 範圍 0–149、150–299、300–449、450–594 完整印出並閱讀。
- technical names 的 ASR 誤識以官方 Notebook、PDF 與實際畫面核對；未將原聲轉錄中的拼音或口語錯字搬入講義。
- 英文片 313TZsUDQ48 僅取得 metadata，未下載或閱讀，不計 source complete。

### 連續內容覆蓋

| 原片區間 | 實讀內容 | 講義處理 |
|---|---|---|
| 00:00–02:01 | non-targeted、targeted、L∞、代理與黑箱、panda | 以實際飛機與鳥開場，指定本文目標 |
| 02:44–05:06 | FGSM、I-FGSM、ensemble 與兩篇參考文獻 | 梯度加號、步長與固定中心、多模型目標 |
| 05:13–08:25 | ε=8/16、accuracy、200張CIFAR10、pretrained models | 三種單位、資料完整掃描、模型配置 |
| 08:34–16:10 | baseline、交件、規則 | 放入歷史 details；記錄 .350/.380 版本差異 |
| 16:15–20:14 | 安裝下載、mean/std、dataset順序、評估加權 | 完整資料與模型來源、ID/路徑配對、loss分母 |
| 20:21–24:30 | clone、backward、FGSM、gen_adv後處理 | input gradient、狀態、clip/round/PNG重讀 |
| 24:35–28:01 | create_dir、_cifar10、clean95%、FGSM59% | 原作業重現、全200張CSV與tgz |
| 28:15–29:16 | JudgeBoi上傳及public .620 | 歷史評估脈絡，未列為本次模型結果 |
| 29:21–32:34 | 補完20步I-FGSM、α=.8、clip原圖x±ε | 完整可執行迴圈與moving-center反例 |
| 33:06–34:38 | 代理I-FGSM .010、Judge .330 | 代理與評估模型分欄，原圖旁保留原值 |
| 35:00–36:49 | FGSM/I-FGSM逐圖比較、closing | 鳥圖FGSM失敗／迭代翻成狗，接本次圖網格 |

## 2. 官方 PDF 與 Notebook

- PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW10/HW10.pdf
- local：sources/pdf/ml2021-hw10.pdf，355,693 bytes，22 頁。
- text：sources/text/ml2021-hw10.json，22/22 頁全文已讀。
- 22 頁均渲染至 assets/slides/ml2021-hw10/page-001.webp … page-022.webp；實際查看 p5、p6、p11，另由影片畫面覆核主要公式與表格。
- 原片 548 秒 medium public baseline=.350；目前 PDF p11=.380。其他三值 .650/.180/.050 一致。正文歷史 details 同時保留兩版本。
- Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW10/HW10.ipynb
- local：sources/code/ml2021-hw10.ipynb；23 cells、16,847 bytes，沒有嵌入 PNG。
- text：sources/code/ml2021-hw10-source.txt；282 行全部閱讀，所有 code、markdown 與保存文字。
- 原 FGSM cell 10 由 AST 擷取實跑，未改原 Notebook。sample code 的 I-FGSM 是 TODO；原片逐步補完後提供本文實作脈絡。
- 原 gen_adv 先評估 x_adv，再 inverse normalize、clamp、round、transpose；本文分階段量值並以輸出 PNG 統一比較。
- 原 Dataset 使用 sorted(class dirs)、sorted(file paths)、shuffle=False；資料名單與 class order 已從全資料核對。

## 3. 原始資料、模型與方法文獻

### 完整 200 張資料

- 官方 Notebook 下載 id：1fHi1ko7wr80wXkXpqpqpOxuYH1mClXoX。
- sources/data/ml2021-hw10/data.zip：489,509 bytes；全部取得並解壓。
- 取得：sources/notes/catalog-adversarial-attack-data-acquisition.json。
- 全量掃描：sources/notes/catalog-adversarial-data-validation.json。
- 全部 200 PNG，10 類各 20 張，RGB、32×32；classes airplane/automobile/bird/cat/deer/dog/frog/horse/ship/truck，與模型0–9對上。
- 原名 lex 排序 1,10,11,…19,2,20,3,…9。固定20張採每類前兩名，先定名單後攻擊。
- data acquire process 9dcc1242420e4953bb0da9ebc8e72641，exit0，drained10982；全掃描 process93b7c678df584920816b7e9f47d3d160，exit0，drained2167。

### 預訓練模型

- pytorchcv0.0.74；官方 https://github.com/osmr/imgclsmob ，release v0.0.163。
- 取得：sources/notes/catalog-adversarial-model-acquisition.json。
- 模型原碼快照：sources/code/ml2021-hw10-reference/pytorchcv-resnet-cifar.py 與 pytorchcv-model-store-functions.py。
- 已讀 CIFARResNet、get_resnet_cifar、resnet110_cifar10、get_model_file、load_model、download_model。
- 原 package 的某條載入支線使用 weights_only=False；本次 helper 明設 weights_only=True 與 strict=True，三個 checkpoint 均無 missing/unexpected keys。
- ResNet110：1,730,714 參數；ResNet20：272,474；ResNet56：855,770；三個輸出均為 (1,10)。
- 取模 process ceddda8070f2455fa27c7f931a354fff，exit0，drained1676。
- 本次沒有訓練模型；110/20用作代理，56保留評估。全部參數與buffer在實跑前後逐值不變，parameter .grad 數量為0。

### 兩篇原始文獻

- Delving into Transferable Adversarial Examples and Black-box Attacks：https://arxiv.org/abs/1611.02770
  - 本次取得v3，24頁，sources/code/ml2021-hw10-reference/1611.02770v3.pdf/.json。
  - 第1–10頁全文實讀，包含第5節式(6)與leave-one-out ensemble評估。
  - 該式使用加權softmax機率、targeted負log與距離項；本篇用平均CE non-targeted＋box投影，正文逐式明列。
- Query-Free Adversarial Transfer via Undertrained Surrogates：https://arxiv.org/abs/2007.00806
  - 本次取得v2，21頁，sources/code/ml2021-hw10-reference/2007.00806v2.pdf/.json。
  - 第1–7頁全文實讀，涵蓋§3–7：攻擊設定、undertrained定義、checkpoint結果與曲率分析。
  - undertrained相對最低validation loss checkpoint而言，較早步數且validation loss較高；原文ε=.05、α=.005、20步與作業8/255、.8/255明確並列。
- 原文取得清單：sources/notes/catalog-adversarial-reference-acquisition.json。
- 成功程序2ee73df9cb3144f6a82d3b2d4e9d3c31，exit0，drained753；第一版requests import失敗發生於網路前，已改urllib且沿新明確命令成功取得。

## 4. 真實原幀與圖說

- ffmpeg程序7573f9b6686a4f25923d098c871fceb0，exit0，drained67。
- sources/frames/xWHpPEvkDiE.json：33張1280×720原幀，全部已透過native image逐張原尺寸檢視。
- 最後1826/1845/1938/1996/2068第一次五圖輸出遭訊息長度截斷，後續從已保存工具結果各1–2張重新顯示並實看；不以初次截斷視為完成。
- 33候選秒數：15, 113, 175, 230, 285, 345, 435, 492, 548, 740, 975, 1018, 1067, 1105, 1168, 1208, 1298, 1385, 1435, 1488, 1530, 1644, 1676, 1750, 1826, 1845, 1938, 1996, 2068, 2114, 2137, 2179, 2205。
- 正文26張採用：175, 230, 285, 345, 435, 548, 740, 975, 1067, 1105, 1168, 1208, 1298, 1385, 1435, 1488, 1530, 1644, 1676, 1845, 1938, 1996, 2068, 2114, 2137, 2179。
- 未採用15/113（重複前置）、492（模型概述重複）、1018（前處理概述重複）、1750（歷史榜單）、1826（尚未填完程式）、2205（重複結尾）。全部仍保留在來源資料。
- 兩張實跑圖亦原尺寸看完：transfer-matrix.png；real-image-attacks.png。
- 圖網格clean標頭為真實類別，攻擊欄標頭為ResNet110預測。delta顯示0.5+δ/16，把−8…8映到0…1；正文說明顯示尺度。
- 原片2114飛機99.33→鳥99.84；2137鳥仍bird94.26；2179 I-FGSM鳥→dog。圖說逐張對應。

## 5. 主實跑與完整結果閱讀

- code：experiments/adversarial_attack_workshop.py，466個實際splitlines（含末尾分隔計數為467）。
- command：.qa/torch-env/Scripts/python.exe experiments/adversarial_attack_workshop.py。
- process：65e87339857b4372bf21fc2d80419547；exit0；完整輸出drained至5255；29.6643644秒。
- CPU2、seed2021；torch2.15.0+cpu、pytorchcv0.0.74、numpy2.5.4、Pillow13.0.0、matplotlib3.11.2。
- requirements：experiments/requirements-adversarial-attack.txt。
- checks：experiments/output/adversarial-attack-workshop/checks.json，1538行，完整JSON解析，全部語義欄位、120個history row與180個prediction值分組印出並實讀。
- 全200FGSM：三模型clean190/189/190；PNG後118/104/117。ASR72/190、87/189、74/190，原本錯現在對0/2/1。
- ResNet110：原FGSM未clip loss2.49195002、clip2.50216476、PNG2.50216468；三階段accuracy均.59。
- 未clip像素−8.0000067…263；13,754個scalar超出合法域。重讀PNG最大整數差8、超預算圖0。
- 固定20轉移表：clean18/17/17，FGSM11/10/10，I-FGSM0/7/7，ensemble2/0/5；順序110/20/56。所有輸出先PNG再讀入；三法最大像素差均8。
- 原FGSM與PixelModel第一批8張等價比對maxdiff5.9604645e−8。
- 小型實例完整核對：三尺度ε、兩維FGSM梯度、固定中心投影、253→261→255分類回復、128.49→128量化回復、backward參數grad累積兩倍、ensemble三種目標相反方向、ASR2/3、uint8差值環繞。
- 全200 PNG、fgsm.tgz510706bytes全部entry逐張讀；names set相符。兩份CSV與attack-arrays.npz保存每張對照。
- 主實驗檔案不因審稿重跑或修改；後續只修講義的路徑片段與表格寬度。

## 6. Root交叉覆核與修訂

- root全文25節/12題、466行helper、1538行checks、兩張實跑圖已讀。
- root實看原幀1067、2114、548；直接讀兩篇論文的Eq6、undertrained定義與ε/α。
- 紀錄：sources/notes/root-adversarial-attack-peer-20261110.md。
- 唯二修訂：延伸200張片段的Path(...).resolve()，避免archive_pngs回傳relative_to(ROOT)時relative/absolute衝突；兩張寬表min-width降700。
- 一張原始airplane1.png實際跑writer與archive：process fcbcf86ee6a54bbf8de0c89954c3b1db，exit0，drained293；逐值PNG round-trip成立；path-smoke.tgz含1張、2432bytes，回傳相對路徑正常。
- 小檢查結果：.qa/adversarial-attack-output-path-check.json；沒有重新推論模型。
- root已確認最終draft三處diff，peer passed；正式稿僅status由draft改ready。

## 7. HTML、公式與參照

- .qa/adversarial-attack-katex-check.json：64式實際KaTeX全部通過，無控制字元或replacement char。
- .qa/adversarial-attack-reference-html-audit.json：HTML解析後64式逐一保留，25節id唯一，28圖均有alt，26時間碼，41個本地路徑全存在，related/prerequisite/站內href全有效。
- root修訂後用host逐式與href/src清單比對，公式與參照完全相同；表格寬度與Path.resolve改動明列在audit。
- 共用build與桌面/手機UI由root進行。

