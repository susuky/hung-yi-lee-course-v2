# ML2021 HW11：Domain Adaptation 作業來源閱讀

- 日期：2026-11-10
- 作者：official_catalog
- 課程：ML2021 Spring；課表 item：ml2021-spring-t01-r014。
- 講義：domain-adaptation-workshop。
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 課表名稱 HW11 Adaptation，5/21–6/11，Arvin Liu、陳子晴。
- 既有 domain-adaptation 是概念講義，原來源 Mnk_oUrgppM；本篇獨立補上 HW11 的資料、原碼、三網路交替更新與作業輸出，未修改原概念篇。

## 1. 實際完整閱讀範圍

### 中文 TA 影片

- https://www.youtube.com/watch?v=eyDB-gSk7u8
- 片長 3114.771156 秒（51:54.771），1920×1080。
- sources/video/eyDB-gSk7u8.mp4；sources/audio/eyDB-gSk7u8.wav。
- 中文片沒有取得公開作者或自動字幕，使用 faster-whisper small/int8、CPU、threads=2、unbatched、initial_prompt=null、condition_on_previous_text=false。
- 原程序 4e0918cccd4c4432ae9adead6ce9b3a4；exit 0，輸出讀至 cursor 3219、has_more=false，919.2 秒完成。
- sources/transcripts/eyDB-gSk7u8.asr.json：1,250 cues。
- sources/transcripts/eyDB-gSk7u8.read.txt：1,250 行，每行含時間與文字。
- 實際逐段讀完 1–320、321–640、641–960、961–1250，沒有省略中間區段。第一段 0.53 秒，最後段到 3111.67 秒；片尾「謝謝大家」與 3099／3112 秒原圖均核對。
- 英文影片 3B64TxGhZ54 只取得公開 metadata（1715 秒），未下載、未全文閱讀；此片維持未完成。

主要內容對照：
- 0–76 秒：綱要與歷史截止日。
- 78–415 秒：GTA 模擬場景、來源變化、中間特徵落差。
- 419–624 秒：特徵對齊、照片→塗鴉任務、十類與資料數量；588–598 秒明說下方 target 圖片不對齊上方類別。
- 627–824 秒：資料夾、ImageFolder／DataLoader、CSV 與 baseline。
- 826–1167 秒：λ、訓練輪數、類別平衡、CNN／ensemble／其他適應方法、10%→20% self-training。
- 1168–1317 秒：Strong reference 曲線及交件。
- 1318–1868 秒：F/C/D、source=1 target=0、交替更新與 GRL。
- 1884–2167 秒：Notebook 的 Transfer Learning 分類與 DANN 圖。
- 2168–2558 秒：資料範例、Canny、source/target transforms、三個 class、CE/BCE 與三個 Adam。
- 2560–2888 秒：mixed batch、domain labels、detach、D 先更新、F/C 目標、清梯度、200 epochs、推論。
- 2889–3112 秒：參數量、參考曲線、2019 作業報告與結束。

ASR 核對：
- Domain Adaptation、Kaggle、Canny、GRL、lambda 等英文專有名詞以 Notebook／投影片文字訂正於講義。
- target 檔名口述「0」的連續重複，依 650 秒資料夾原圖與 PDF 第 8 頁讀為 00000.bmp…99999.bmp。
- 中文繁簡轉換的 ASR 片段保留原始輸出；正文統一繁體中文。
- 數字以原始 code／PDF／畫面為準，例如 Strong public baseline=0.71874。

### 官方 PDF

- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW11/HW11.pdf
- sources/pdf/ml2021-hw11.pdf，21 頁。
- sources/text/ml2021-hw11.json，第 1–21 頁文字全部讀完。
- 全部 21 頁渲染至 assets/slides/ml2021-hw11/page-001.webp…page-021.webp。
- 第 7、14、15、21 頁實際原尺寸檢視；其餘重點內容與中文原片相同投影片逐張核對。

### 兩份官方 Notebook

- ZH：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW11/HW11_ZH.ipynb
- EN：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW11/HW11_EN.ipynb
- 本機 sources/code/ml2021-hw11-zh.ipynb（21 cells）；sources/code/ml2021-hw11-en.ipynb（22 cells）。
- 全部 markdown／code cells 與實質輸出完整讀完。中文與英文各 200 個已保存 epoch 輸出逐行讀完。
- compact reading：sources/code/ml2021-hw11-zh-reading.txt（681 行）；sources/code/ml2021-hw11-en-reading.txt（673 行）。
- raw text：sources/code/ml2021-hw11-zh-source.txt（5682 行）；sources/code/ml2021-hw11-en-source.txt（5673 行）。
- 原 Notebook 本身的 unzip stdout 已標示只保留最後約 5,000 行；中文共 5001 行（含警告，5000 個檔案項，起於 106.bmp），英文共 5000 行（含警告，4999 個檔案項，起於 107.bmp）。這段輸出另以 parser 全部讀入核對；沒有把其尾段當成完整壓縮包名單。
- 對照記錄：sources/notes/catalog-domain-adaptation-notebook-output-review.json。
- 中文保存的 epoch 0：D=.7365、F=1.9445、source acc=.2564；epoch199：D=.3842、F=.0135、acc=.9846。
- 英文 epoch0：D=.6985、F=1.9766、acc=.2498；epoch199：D=.3559、F=.0100、acc=.9862。
- ZH 與 EN 各三張嵌入圖片全部實際檢視：cell4 source、cell5 target、cell7 Canny。
- Notebook 外連的五張圖皆取得並原尺寸檢視：iMVIxCH、IL0PxCY、vrOE5a6、vIujQyo、4W1otXG。圖檔 assets/slides/ml2021-hw11/notebook-linked-*.png；清單 sources/notes/catalog-domain-adaptation-notebook-linked-images.json。
- 模型來源是 ZH cell11；訓練是 cell15。附檔直接 AST 讀出三個 class，僅 F.forward 改為 flatten(1)，原始 Notebook 保留。

### 版本差異

- 原影片 2835 秒畫面呼叫 lamb=0；已取得的 GitHub ZH 與 EN 都是 lamb=0.1、range(200)。早段口述也曾提不同訓練輪數。正文採實際 GitHub 版本並在圖說保留差異。
- 助教 Strong reference 曲線使用另調整過的 loss 寫法，λ 逐步到 2，橫軸到 2000；正文將其列作助教參考實驗，與本篇 20 updates 的實跑分開。
- 投影片 1576 秒的交替示意標 Step1/Step2 與原碼執行順序不同；本篇跟隨實際原碼 D → F/C。未把該圖當成可直接照寫的流程。
- 現有概念篇的 domain 編號與 HW11 相反。本作業固定 source=1、target=0，十類物品標籤另為 0–9。

## 2. 真實資料來源與取樣

- 2021 code cell3 的 Drive 1P4fGNb9JhJj8W0DA_Qrp7mbrRHfF5U_f，以及 markdown cell2 的 12-07DSquGdzN3JBHBChN4nMo3i8BqTiL，兩者回傳 404。
- probe：sources/notes/catalog-domain-adaptation-data-probe.json。
- 沿後續官方作業找下載來源：
  1. 2023 PDF https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/HW11.pdf
  2. 該 PDF 連結 Colab https://colab.research.google.com/drive/1mzs--uJmW3fE2Dy-FIU_EKe2MIPBzz8I
  3. 下載原 Notebook sources/code/ml2023-hw11-drive-data-recovery.ipynb；完整讀 cells2、3，兩者明列 GitHub release。
  4. https://github.com/redxouls/ml2020spring-hw11-dataset/releases/download/v1.0.0/real_or_drawing.zip
- 另外保存 2022/2023 recovery PDF、舊 2021 Drive Notebook；它們只讀資料連結相關內容。來源記錄 sources/notes/catalog-domain-adaptation-data-recovery.json，沒有將它們標示全份課程閱讀完成。
- Mirror probe：sources/notes/catalog-domain-adaptation-mirror-probe.json。
- ZIP 大小 107,293,358 bytes。HTTP Range 讀中央目錄，完整檔案名單 105,014 entries／105,000 files：source 5,000、每類 500；target 100,000，單一資料夾 0，ID 全集合精確等於 0…99999。
- 中央目錄保存 sources/data/hw11-real-or-drawing-2023-mirror/original-central-directory.bin。
- 固定 Random(2021) 先取每類 20 source、64 target，實取 264 張圖片；13,706,579 bytes 接收，235 組取樣區間請求另加中央目錄。
- 檔案、ID、domain、source label、實際 shape／mode 列於 sources/data/hw11-real-or-drawing-2023-mirror/manifest.json。
- 使用 2021 作業模型搭配後續官方引用的鏡像做小實跑。未宣稱這個鏡像與 2021 Kaggle 像素／ID 配對已逐張驗證。
- target 資料夾 0 全視為佔位標籤，未用作物品分類答案。

原程序紀錄（皆 exit0，輸出已讀完）：
- acquisition 48892d5c20be4746872ee1a05db54a27，cursor3404。
- compact Notebook reading b6bf3d69753d49e5b0bbd23b3c8b40d6，cursor174。
- linked images c81e5081d47144cda6b546fd4e161d77，cursor910。
- old data probe 2793b36511094b3791fd336e4405a51e，cursor478。
- recovery e435fa4dd0344f70ad5f1e6b298d618d，cursor7221。
- mirror probe 7559ec5547eb40efb32499de10eccb17，cursor2564。
- image sampling 1629828f646a4b46b2215a275807f94f，cursor1971。

## 3. 關鍵幀與實算圖

- extraction .qa/extract-domain-adaptation-frames.py，原程序 d09eb325fddf4f8fa83da8aab291ef6b，exit0，cursor68 已讀完。
- 43 張候選全部 1920×1080、保留原畫面；逐張原尺寸實際檢視。
- manifest：sources/frames/eyDB-gSk7u8.json。
- 所有候選秒數：80,190,320,460,550,585,650,708,738,808,945,1035,1102,1188,1250,1358,1474,1538,1576,1668,1707,1778,1835,1900,2144,2188,2243,2325,2368,2428,2479,2508,2540,2628,2677,2748,2818,2835,2899,2957,3008,3099,3112。
- 正文採用27張：320,460,550,585,650,708,738,808,945,1102,1538,1778,1835,2243,2368,2428,2479,2508,2540,2628,2677,2748,2818,2835,2899,2957,3008。
- 未採用者包含近似投影片、動畫尚未完整展開的中間畫面、尾段舊報告；不拿相似畫面增加正文篇幅。
- 2748 秒有橫向捲動，圖說只指明負號反白部分，完整程式另提供文字。
- 2479 秒只顯示 F 前幾層；圖說按可見內容敘述，完整五層形狀列於表。
- 585 秒 target 例圖不與上方類別位置對應；實算圖第三列同樣明示為獨立未標註 target ID。
- 實算圖兩張均實際原尺寸檢視：
  - assets/experiments/domain-adaptation-workshop/real-data-preprocessing.png
  - assets/experiments/domain-adaptation-workshop/mini-training-curves.png

## 4. 第一手文件的指定段落

- OpenCV Canny：https://docs.opencv.org/4.13.0/da/d22/tutorial_py_canny.html
  - 梯度／hysteresis threshold 相關全文；實算黑白階梯圖。
- PyTorch autograd：https://docs.pytorch.org/docs/2.15/notes/autograd.html
  - requires_grad、gradient modes、no_grad 與 eval 段落全文，約505–555行的工具顯示範圍。
- PyTorch BatchNorm1d：https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html
  - shape、train/eval、momentum、running variance 估計相關段落，約560–605行的工具顯示範圍。
- 本篇未將 DANN 原論文列為本輪已全文讀過；概念延伸連回既有 domain-adaptation。

## 5. 實跑與結果閱讀

- experiments/domain_adaptation_workshop.py，572 實際行。
- 執行命令：.qa/torch-env/Scripts/python.exe experiments/domain_adaptation_workshop.py
- 原程序 e84f56d983eb4a12b27dc135a6f187a2，exit0，cursor547、has_more=false，完整讀完輸出。
- CPU2，PyTorch2.15.0+cpu／OpenCV5.0.0／NumPy2.5.4，25.471649900020566秒。
- results：experiments/output/domain-adaptation-workshop/checks.json，1954行，全19組實際全文讀完（1–700、701–1400、1401–1954），包括三模式60個step。
- 真實 source 200 張每類20，再固定分16train/4valid，合計160/40；target64無物品標籤。
- 三條件共用初始參數、source batch次序；兩個mixed條件共用target配對與BN組成。4epochs×5updates，無augmentation。target重新打散循環以配足160 source/epoch。
- 原架構計數 F2142336、C530442、D1055233；F僅修flatten(1)，B1推論已跑。
- 原交替程式 vs 暫凍結 D 參數：F/C/D 參數最大差皆0；F BN+1、D BN+2。五種小網路模式的梯度與BN狀態皆檢查。
- GRL h2/w2/label0：loss4.01814985，普通兩梯度1.9640275；λ.1後h梯度−.196402758、w保持1.9640275。
- 尾批8source/32target，平均BCE1.075994952，兩domain各半.720094849；source loss平均157個batchmeans=.50955414，平均5000張=.5024。
- 三組以 source valid CE 選出的 checkpoint：source_only epoch0，mixedλ0 epoch1，DANNλ.1 epoch1；都4/40。source_only最終epoch4為6/40而CE3.4245567，正文已分開寫。
- DANN的target entropy從2.302376降到1.558824，最終64張全class9；正文逐輪配上predicted_counts。沒有target物品答案，結果不提供target accuracy。
- 選中DANN的domain eval：source accuracy0、target1、balanced .5、balanced BCE1.0794743，正文分開說明。
- checkpoint精確重播為固定下一批、無dropout、預算好張量與batchplan；恢復模型及三Adam後差0，重建Adam各最大差約.0018–.0019。
- 程式保存torch RNG但此固定下一批比較未載入RNG；正文明寫範圍。延伸隨機augmentation需恢復Python／NumPy／torch／CUDA RNG、sampler次序與batch進度。
- CSV 64列、id/label；反轉輸入配對後還原expected IDs，拒絕重複，labels皆9。classify使用batch7，實際最後一張，eval/no_grad與模式恢復均核對。

## 6. 交叉審閱與渲染

- root 已全文讀572行helper、1954行checks全部19組與60個step，並原尺寸看兩張實算圖；數值／資料／狀態邏輯通過。
- root 已全文讀完27節與12題，並實看2835／2748秒原幀對圖說，內容交叉審閱通過。其後僅補明確的OriginalFeatureExtractor import與status；六段顯示程式另外依序實接通過。
- 初稿27節、12題、27原幀＋2實算圖；題目正解位置輪替0/1/2/3。
- KaTeX 34式全部通過，HTML解析保留34式，29張圖與27個時間碼連結、39條本機路徑及站內lesson IDs全部存在。
- reports：.qa/domain-adaptation-workshop-katex-check.json、.qa/domain-adaptation-workshop-reference-html-audit.json。

- 文中程式核對：11段Python可解析；六節顯示片段依序實接，一個adaptation step、checkpoint恢復、B1形狀與64列CSV均通過。原程序791682d4584b4b34952c2651efcc1ca2 exit0，cursor929已讀完；只將CSV輸出改至QA路徑。
- 正式稿已ready；KaTeX／HTML引用報告已對正式檔重跑並通過。
