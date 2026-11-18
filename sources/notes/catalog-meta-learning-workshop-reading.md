# HW15 Meta Learning：2021／2022 來源與實作閱讀紀錄

日期：2026-11-10  
作者：official_catalog  
講義：meta-learning-workshop  
課表項目：ml2021-spring-t01-r018、ml2022-spring-t02-r016

## 1. 官方來源與版本

- 2021 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 2021 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW15/HW15.pdf
- 2021 Colab：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW15/HW15.ipynb
- 2021 原始 Notebook：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW15/HW15.ipynb
- 2021 此課表行的英文／中文影片欄都是空 href、disabled，平台連結是 #!；本篇為這個 item 完整讀 PDF＋Notebook，沒有虛設 2021 TA 影片。
- 2022 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php
- 2022 助教完整影片：https://www.youtube.com/watch?v=QIsd7ceYhNM
- 2022 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/ML2022%20HW15%20Meta%20Learning.pdf
- 2022 Colab：https://colab.research.google.com/drive/1oKRpCYcU7P6qXHna05Kd9EkG6h1HtxdN?usp=sharingg
- 官方課程 GitHub：https://github.com/virginiakm1988/ML2022-Spring
- 2022 原始 Notebook：https://raw.githubusercontent.com/virginiakm1988/ML2022-Spring/main/HW15/HW15.ipynb
- 2021 PDF 中另連主課影片 mxqzGwP_Qys，本次未取得／未讀；保持原有主課來源狀態。
- 既有 meta-learning、meta-learning-applications 用來銜接概念；本篇持有新作業流程與實驗。

## 2. 影片、轉錄與末段

媒體 sources/video/QIsd7ceYhNM.mp4：1920×1080，1,073.504943 秒。音訊 sources/audio/QIsd7ceYhNM.wav：16 kHz mono。

- 無公開 creator／automatic 字幕；完整音訊使用 faster-whisper small/int8，CPU 2 threads，unbatched，無 initial prompt，condition_on_previous_text=false。
- sources/transcripts/QIsd7ceYhNM.asr.json：330 cues。
- sources/text/QIsd7ceYhNM-asr-reading.txt：330 行，全部逐段讀完；首段 0.00 秒，末段 1,069.20 秒。
- 原 process b064c95c49de4681a674b1def2c977af，exit 0；輸出已讀完，final cursor 1010；281.8 秒。
- 片尾 1,071 秒原幀已實看，仍為 CSV／reference 結尾畫面；末句之後未切換到新教材。
- 原始 ASR cue 保留。Meta Learning、Omniglot、MAML／ANIL、functional_forward 等專有名詞以 PDF／Notebook／原幀核對。
- 834–864 秒 functional_forward 的 ASR 有「不要算梯度」的歧義；完整程式實際保留快權重計算圖，講義依 create_graph／參數依賴與原函式核對後解說。
- source_read：00:00–17:53.505，330/330 cues，加完整兩年 PDF／Notebook 和 34 候選原幀。

### 全片內容路徑

0–38 秒：開場與 Omniglot；42–106 秒：5-way 1-shot、support/query、字母系統；108–184 秒：inner/outer 示意；184–248 秒：20 張字元資料夾與抽樣；249–317 秒：640 組官方 test；318–378 秒：fixed-five-class transfer baseline；379–429 秒：FO／MAML／ANIL TODO；429–465 秒：旋轉 task augmentation；466–555 秒：歷史 baseline 與計分；556–623 秒：task_num 指可抽字元類別池；624–686 秒：固定訓練設定後比較 inference inner steps；688–774 秒：連結／交件／聯絡；803–831 秒：環境與資料；834–871 秒：functional model／BN；872–879 秒：標籤；883–900 秒：BaseSolver；904–942 秒：inner/outer TODO；948–993 秒：超參數、split、solver 切換；994–1027 秒：輸出、test、CSV；1029–1069 秒：結尾。

## 3. PDF 與 Notebook 全文

- sources/pdf/ml2021-hw15.pdf：12 頁，253,314 bytes。sources/text/ml2021-hw15.json 的 12/12 頁文字與 assets/slides/ml2021-hw15/page-001.webp 至 012.webp 全部逐頁原尺寸閱讀。
- sources/code/ml2021-hw15.ipynb：66 cells、48,380 bytes；source.txt 727 行，全部 markdown／code cells、實質輸出全文讀完。
- 2021 cell 10 的十張 28×28 字元輸出全部實看；外連註記 MAML Algorithm 2 原圖 https://i.imgur.com/9aHlvfX.png 已保存並原尺寸檢視。
- sources/pdf/ml2022-hw15.pdf：21 頁，727,613 bytes。sources/text/ml2022-hw15.json 的 21/21 頁文字與 assets/slides/ml2022-hw15/page-001.webp 至 021.webp 全部逐頁原尺寸閱讀。
- sources/code/ml2022-hw15.ipynb：41 cells、189,528 bytes；source.txt 740 行，全部 markdown／code cells／保存輸出讀完。
- 2022 cell 35 保存的五輪 baseline：train CE 1.890／1.120／0.806／0.640／0.443；train accuracy 16.25／75／92.5／97.5／98.75%；valid 24／30／32／26／27%。正文將這組原輸出與本次實跑分開呈現。
- 2021 PDF 25 題：6 概念、11 實作、5 技巧、3 應用。2022 報告兩個實驗分別為類別池與 inference inner steps。歷史規則放在 details。

### 程式中逐項核對的事

1. Conv4：1→64→64→64→64，28→14→7→3→1；body 111,936、head 325，總參數 112,261。
2. functional BN：None running statistics、training=True；train/eval 模式不改這條路徑；normal forward 則更新或讀取 module running stats。
3. 先以類別軸切 support/query 再 reshape；repeat_interleave 與圖片順序對應。舊 iterator.next() 改 next(iterator)。
4. 2021 cells 27／32 完整 MAML、34 的 FO 與 ANIL、37／39 梯度收集、42／44 外層更新、46／47 演算法組裝／HiddenAnswer。
5. FO 的 create_graph=False 保留 p−alpha*g 裡 p 的直接路徑；整份快權重 detach 會斷開原參數。
6. ANIL 內層只改 head；outer optimizer 接所有參數，特徵層仍有梯度。
7. 2022 BaseSolver 使用固定五類、shuffle=False 的普通監督式訓練；MetaSolver cell 23 有 inner／outer TODO。
8. task_num 實際限制 character class pool；原 771／193 split 與 n_way=5、meta-batch=32 導致每 epoch 四次 outer update。縮池時固定更新數作比較。
9. 2022 test Markdown 曾寫 query 適應，但實際函式與助教 624–686 秒使用 support；正文依實作與影片校正。
10. official support image_0..4 定義類別；query 同名編號指定輸出位置。id=5*task+query，欄名 id,class。
11. 2021 Notebook 的 MAML 文字參考連結有指向 ANIL 的情況；講義使用核對過的 MAML 原論文來源。

## 4. 實際資料取得與切分

2022 release：
- https://github.com/xraychen/shiny-disco/releases/download/Latest/omniglot.tar.gz，5,718,170 bytes。
- https://github.com/xraychen/shiny-disco/releases/download/Latest/omniglot-test.tar.gz，1,838,141 bytes。
- background 實際 964 類、30 alphabets、19,280 張真實 PNG，每類 20 張，只有 .0；raw tar 有 AppleDouble 旁檔，讀圖已排除 ._ 開頭。
- official test 640 tasks 0000–0639，共 6,400 PNG，support/query 各 3,200。完整 tar 目錄已掃描，沒有 sample submission 檔。
- 真正解出並開啟的影像是 60 個 background 字元×20 張=1,200 張，以及六個 official task×10 張=60 張；全 1,260 張以 Pillow 開啟並核 L/28×28。
- Python Random(202215) 的選定類別分成 40 train／10 valid／10 heldout，三側 base character IDs 不重疊；沒有 augmentation。
- 初次解析把 ._*.png 當圖片，Pillow 失敗；修正後沿已下載 tar 重做目錄／小資料。失敗 process 6aa63b3c19374e32a5e091b6b565c398；修正版 a15098f355324092bde482a9fdb25b56 exit 0、drained 7091。

2021 原始 Drive：
- 原連結 https://drive.google.com/uc?export=download&id=1FLDrQ0k-iJ-mk8ors0WItqvwgu0w9J0U。
- 首次回傳公開下載確認 HTML；沿表單 action https://drive.usercontent.google.com/download 及原 hidden fields 取得公開檔案。
- sources/data/ml2021-hw15/Omniglot.tar.gz：26,414,668 bytes。恢復紀錄 catalog-meta-learning-workshop-2021-data-recovery.json 覆蓋初次 not_gzip 狀態。
- full manifest：background 77,120 張、3,856 類＝964 個 base characters×0/90/180/270；evaluation 13,180 張、659 類，只有 0°；全檔 90,300 張。
- 排序 manifest＋fresh torch seed 2021 的 3,200／656 資料夾切分：train base 964、valid base 514、shared base 514。原 glob 次序未指定，因此這個共享數是本次明定排序實算。
- recovery process bb98ab50a9e744869a747a52329318ad exit 0、drained 511；manifest process 5d63aed2182246d2a675238a6e5cec2f exit 0、drained 2111。
- 舊資料 tar 做完整目錄核對；主模型實跑使用上述 2022 真實小資料。

## 5. 原幀、原始圖與實算圖

34 張候選原幀全部以 1920×1080 原尺寸逐張實看：
32, 55, 71, 86, 145, 164, 205, 227, 277, 310, 335, 350, 391, 411, 450, 479, 578, 600, 648, 666, 815, 835, 850, 861, 876, 889, 908, 931, 950, 979, 1004, 1015, 1024, 1071。

正文採用 24 張：
32, 71, 145, 205, 277, 335, 391, 450, 479, 578, 648, 815, 835, 850, 861, 876, 889, 908, 931, 950, 979, 1004, 1015, 1024。

所有採用原幀有放大連結、原片秒數、貼近畫面的圖說。145 秒原圖實際為 phi0→phi1→phi2 的連續兩次 outer 更新，正文圖說已標明，再連到本篇四任務平均的 meta-batch。

其他實際檢視：33 張兩年 PDF 原頁、10 張 Notebook 字元圖、1 張 Notebook MAML 註記原圖。正文採用 1 張 MAML 原圖與下列 3 張實算圖，共 28 圖：

- experiments/output/meta-learning-workshop/real-episode.png：真實五類 support/query 異筆跡。
- experiments/output/meta-learning-workshop/methods-and-adaptation.png：valid CE、同 checkpoint 不同適應步數、純訓練 CPU 時間。
- experiments/output/meta-learning-workshop/task-pool-and-batchnorm.png：類別池固定更新預算、同 query 不同同伴的 logits。

三張實算圖均已原尺寸逐張看完；先前工具一次多圖輸出截斷後，兩張已各自重新顯示並檢視。

## 6. 原始方法論文實際閱讀頁段

| 來源 | 本機 PDF | 實際閱讀範圍 |
| --- | --- | --- |
| MAML https://proceedings.mlr.press/v70/finn17a/finn17a.pdf | sources/pdf/hw15-maml.pdf | PDF 2–4 頁全文、Algorithm 2；網頁 §5.2 架構段。作業 max-pool 與論文網路各依其原設定。 |
| ANIL https://arxiv.org/pdf/1909.09157v2 | sources/pdf/hw15-anil.pdf | PDF 5–6 頁全文、§4 ANIL；網頁 §3.2 freeze／CCA／CKA 段。 |
| First-order https://arxiv.org/pdf/1803.02999v3 | sources/pdf/hw15-first-order.pdf | PDF 2–4、8–10 頁全文，FO identity Jacobian、Reptile、transductive BN。 |
| MAML++ https://arxiv.org/pdf/1810.09502v3 | sources/pdf/hw15-maml-plus.pdf | PDF 4–6 頁全文，§3.1／§4、MSL／DA／BN／learned inner LR／outer schedule。 |

各 PDF 全檔與逐頁文字已保存；read scope 依上表。First-order 的非 transductive 參考使用 support＋一張 query；本篇單 query 實驗直接標示其輸入組成。MAML++ 的 BN affine／step 規則按原文另列，未套成作業原碼的描述。

## 7. 主實跑、結果完整閱讀與片段核對

命令：.qa\torch-env\Scripts\python.exe experiments\meta_learning_workshop.py

- helper：experiments/meta_learning_workshop.py，624 實際程式行（字串含末尾空行時為 625）。
- SHA：aad765f19fb1fec5aec7091b405431519aa71c380f98dfe22940e7a9cc0546c8。
- main process b5e057b9d6bf43468b15c0f72d4cbf28，exit 0；輸出已讀完，final cursor 2489；elapsed 37.958457 秒。
- checks.json：14,666 行；SHA d36f94643f54a53204a6d498da6c4845b599c18fd310aeffd4636b1ab53f9d3e。
- 67/67 checks 通過。全部語意群組、100 個 outer-update 訓練列、700 個逐 episode 評估紀錄、30 個 CSV 預測完整讀完。
- 35 個評估組各 20 episodes，CE／correct／count 皆獨立由逐筆資料重新加總，loss 差全部為 0。
- 三法對原 2021 HiddenAnswer：同兩個真實 episode 的 query loss 與所有外層 gradient 一致，三個 max difference 都 0。
- scalar：一步 full/FO −0.96/−1.6；兩步 −0.4896/−1.36；ANIL feature/head outer gradient 3.04/1.71。
- BN：同 query 單張／四個零同伴相對原五張的 max difference 0.1820628643／1.8427350521；同組重排 0；混兩 task 0.0855648518；functional train/eval 0、buffers 0。
- 三法各同 20 updates×4 tasks、同初始化同計畫；最低 valid CE 選中 MAML20、FO20、ANIL15，valid 正確 49/49/52，選後 heldout 42/47/59，分母皆 100。
- ANIL update5 accuracy 59% 但 CE較高，正文依預設CE規則報 update15 的52%；各法不同步數比較使用 valid，同一 selected checkpoint。
- FO 類別池5/10/40各80episodes、20updates，valid選中40/42/49%，CE1.39766/1.30267/1.40570；原始每epoch次數未沿用到受控比較。
- 固定下一批、model＋Adam＋RNG重載後下一步 max parameter difference 0；fresh Adam 差 0.0017946395。next loss 同為 1.2846012115。
- 官方六個 task30query，採選中 FO與3步support適應；無 query labels；CSV id0–29與class逐筆核對，分布0:16、1:1、2:3、3:3、4:7。
- 12 段串接的展示程式已實際執行；一段 BN 函式引數摘錄由完整 functional model 路徑核對。process 7b7def09625e48bebeaf141fe3fc1e81 exit0、drained2941，包含固定下一步與30列CSV，沒有重跑五組主訓練。
- 片段報告 .qa/meta-learning-workshop-snippet-check.json 測試 draft ecbe3e228e17d7acdf3ee15bbcdfd8fee33de2e9c8e46ccf413c7db07e6d8349；之後僅 related ID、兩處正文措辭、12題選項位置與479秒alt精確化，程式片段未變。

## 8. 成稿與交叉覆核

正式稿 content/lessons/meta-learning-workshop.json：32 節、12 題、28 圖，SHA 3819137f25451e9954e61e57092632870d56923c7aa9a19e14e6aeec20e83973。相對 draft 587bf9997fd1b4217a5784efcb191db1d36b026cabaebed012b128f875116e81 只有 status=draft→ready。12 題正解位置固定為 2,0,3,1,3,2,0,2,1,3,1,0；各位置三題，正解文字、解析與選項集合經重排前後逐題比對相同。
- 正式作者 KaTeX 已過73式，HTML保留58式，28圖／24原片秒數／43本機引用，所有related ID存在。正式gate process 95880f0df1804be39b201b0d88062386／08cc56aeb53a440fabe55729b6651de9 皆exit0且輸出讀完；status-only差異與答案位置通過。
- root 已完整讀完32節與12題，所有正文修訂與三張實算圖通過；toy import、PowerShell命令語言、145秒圖順序、五組主要訓練計數、CE選模句與答案位置均已合入。另實看8原幀145/450/479/850/861/876/1004/1024、Notebook Algorithm2、MAML2–4／FO2–4與8–10／ANIL5–6全文；root 最終紀錄 sources/notes/root-meta-learning-workshop-peer-20261110.md，SHA44fe44cc5a27afd1b706f1beb056cef95433168f9da000cc8c2874f3a89efaf7，作者已全文讀73行。
- math scoped peer PASS：sources/notes/math-cross-meta-learning-workshop-20261110.md，SHA511338a997885f606e02c5e0fbc8ecc5803b956a6751cfbc4962e304cd928325。624行helper＋10指定節全文，238項獨立計算含35組700筆評估紀錄全部通過；另以保存Adam state獨立算下一批梯度與closed-form更新，fresh/keep差0.001794639680857555，與原float32實跑差1.72e-10，無optimizer.step／無重訓。作者已讀完整74行peer及最後修訂收訖段，最終共78行。
- 最終正式 SHA、root/math peer 路徑與 gate 已寫入 sources/production/catalog-meta-learning-workshop.json 與 sources/notes/catalog-meta-learning-workshop-integration.json。

