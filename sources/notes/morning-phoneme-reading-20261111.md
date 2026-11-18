# ML2022 HW2 音素分類：來源閱讀與實驗

2026-11-11。對應課表項目：ml2022-spring-t02-r003；整併主題：phoneme-classification-workshop。

## 來源讀到哪裡

- 官方課表 https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php 的 Classification 作業列；核對影片、PDF、Colab 與 Kaggle。
- 原片 https://www.youtube.com/watch?v=FxuPF4vjga4，20:03。完整影片在 sources/video/FxuPF4vjga4.mp4。
- 原音訊以 faster-whisper small、CPU int8、unbatched、無初始提示、condition_on_previous_text=False 轉錄。sources/transcripts/FxuPF4vjga4.asr-unbatched.json 共 456 段，0–455 全文讀完；音訊長 1202.933 秒，第一段從 2.61 秒開始，最後一句到 1200.33 秒。
- ASR 的 phoning／foaming 依投影片與 notebook 修為 phoneme，concrete／concave 修為 concat，Legally Speech 修為 LibriSpeech，R&M 修為 RNN。39 維、41 類、函式名稱、baseline 與期限均以 PDF／程式及原幀核對。
- sources/pdf/ml2022-hw02.pdf 全部 25 頁文字讀完；assets/slides/ml2022-hw02 的25頁也以三張接觸表實看。重點頁：4–8任務、MFCC、上下文；10–12資料；14–19評分與code／Kaggle繳交；20–23報告；24–25當年規則與聯絡。
- sources/code/ml2022-hw02.ipynb 全部 29 個 cells、398 行 source-only 全文讀完。cell7：shift、concat_feat、preprocess_data；cell9：Dataset；cell11：BasicBlock、Classifier；cell13超參數；cell15載入與DataLoader；cell18 AdamW與cross entropy；cell20訓練／驗證／checkpoint；後續cell測試與CSV。此保存版本的cells沒有既存執行輸出。
- 官方 Colab： https://colab.research.google.com/drive/1hmTFJ8hdcnqRz_0oJSXjTGhZLVU-bS1a?usp=sharing
- 課程 GitHub 保存版本： https://github.com/virginiakm1988/ML2022-Spring/blob/10c0c4d781cd739654c1c8b4a1582431d26b1884/HW02/HW02.ipynb
- 既有2021主題講義18節、12題全部讀完。保留音素／MFCC／11音框、資料型別、訓練與CSV、官方checkpoint，以及Hessian的梯度統計、Gauss–Newton區塊、近零特徵值與反例。

## 原幀怎麼使用

39 張候選影格在 sources/frames/FxuPF4vjga4.json；原片最高可取得畫面為854×480。抽圖沿用既有 extract_keyframes.py，輸出1280寬WebP。全部候選經接觸表或個別圖檢視；下面19張採用圖另以單張圖實看。程式字樣另從完整notebook轉成可讀的正文程式區塊。

| 秒數 | 放入段落 | 讀者從圖中追的內容 |
|---:|---|---|
|235|ml2022-start|25 ms視窗、10 ms位移、T×39|
|410|ml2022-context|前後音框、中央標籤、11×39=429|
|455|ml2022-start|LibriSpeech子集、41類、資料數量|
|510|ml2022-files|三份metadata與每句.pt的關係|
|548|ml2022-files|T列、39欄的實際tensor|
|610|ml2022-sequence|四個baseline與RNN方向|
|638|ml2022-csv|Id,Class格式與2022提交時間|
|670|ml2022-submission|每日5次、選2份private提交|
|690|ml2022-submission|程式zip命名、23:59截止|
|725|ml2022-depth-width|兩題報告的比較對象|
|800|ml2022-submission|Gradescope直接作答、24:00截止|
|957|ml2022-submission|報告模型A／B的欄位|
|1030|ml2022-reproduce|下載資料後應有的目錄|
|1054|ml2022-memory|3M列預配置、逐句concat|
|1110|ml2022-memory|X[:idx]切片與回傳|
|1128|ml2022-context|shift／concat_feat原程式|
|1143|ml2022-classifier|第一個BasicBlock在迴圈外|
|1149|ml2022-split|train3428句、val858句的實際輸出|
|1158|ml2022-training|n、batch、epochs、learning rate與模型寬度|

四張新圖在 assets/diagrams/phoneme2022：
- context-window.png：實際 toy n=3 的索引與中央label。
- learning-curves.png：實跑20／40／60／80步的驗證accuracy及train loss。
- dropout-comparison.png：同架構、相同步數的四個p。
- sequence-padding.png：兩句936／653格與283個padding位置。

四張圖均已實看，數字由實驗結果帶入；圖表產生程式為 .qa/morning-phoneme-plots-20261111.py。

## 讀原檔後需要修正的兩個細節

投影片第10頁寫4,268句訓練語音，實際train_split有4,286句。seed1337、ratio0.8切出3,428句訓練與858句驗證；完整label各有2,116,368與527,790格，加總2,644,158。原片19:09的Colab輸出與這些數字相同。講義在圖旁直接說明差異。

Code與Kaggle投影片截止是2022/3/18 23:59；報告頁是2022/3/18 24:00，口頭也說晚一分鐘。講義保留兩個時間，並把24:00換寫成2022/3/19 00:00供閱讀。

## 用官方真實資料跑的例子

資料下載自官方notebook cell4：
https://github.com/xraychen/shiny-robot/releases/download/v1.0/libriphone.zip

完整壓縮檔在 .qa/morning-phoneme-libriphone.zip。讀完整train/test清單、train_labels；依官方seed1337先切完整資料，再取train前20句、validation前4句、test原順序前4句。選取明細：sources/notes/morning-phoneme-data-20261111.json。已取出的.pt：sources/data/ml2022-hw02-mini。

執行：
.qa\torch-env\Scripts\python.exe experiments/phoneme2022_context_examples.py

PyTorch 2.15.0+cpu，CPU兩個運算執行緒，退出碼0。程式直接執行官方cell7的shift／concat_feat、cell11的模型。模型各固定seed20261111，80次更新，batch256，AdamW、lr0.001、預設weight_decay0.01，使用同一組預先抽出的batch索引。

| 模型 | n | 參數 | train accuracy | validation accuracy |
|---|---:|---:|---:|---:|
|single-frame|1|21,971|38.2457%|37.1962%|
|context-shallow|11|55,511|47.7503%|40.2344%|
|context-deep|11|55,145|30.2663%|27.9948%|
|dropout-025|11|55,511|42.0290%|38.6719%|
|dropout-050|11|55,511|33.1817%|30.5556%|
|dropout-075|11|55,511|25.5056%|22.3090%|

所有表內正確率都在eval模式測量；train11,868格、validation2,304格。每20步的accuracy／loss保留在 experiments/output/phoneme2022-context/results.json。

其他實跑結果：
- 官方concat與索引版：28句×4種n，共112組逐元素相同。
- n=3的toy結果：[[0,0,1],[0,1,2],[1,2,3],[2,3,3]]。
- 跨句先串接會讓A尾巴看到B開頭；逐句concat後接起來會各自重複邊界格。
- 10×39 float32切成4列：可見624 bytes，底層storage1560 bytes。
- n=11的3M列預配置：5,148,000,000 bytes，4.794448614 GiB。
- 保存並重新載入context-shallow後，同8個驗證音框的logits最大差0。
- mini test四句2272列，邊界0／818／1475／1695／2272；prediction-mini.csv已產出。
- 逐個讀取完整1078句test .pt，總音框646268。
- 雙向GRU39→每方向16→41；長度936與653，輸入(2,936,39)、logits(2,936,41)，有效1589格、padding283格。
- GRU loss=3.7450971603，ignore_index與手動valid mask相同；weight_ih_l0梯度norm=0.2401333898；同句單獨輸入和batch的logits最大差1.788139e-7。
- Dropout全1輸入2000個，p=.25/.5/.75歸零498／992／1499個，留下的值1.333333／2／4；eval全部輸出1。

PyTorch原始文件已閱讀對應條目：
https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html
https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.rnn.pack_padded_sequence.html
https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html

## 合併方式

完整稿：.qa/morning-phoneme-workshop-draft-20261111.json。

新增15節插在2021 historical-submission後、hessian-task前，新增15題附在原12題後。全部原18節保留；第一節加跨年閱讀順序並把39類明確標成2021，hessian-task標題加回2021，4個原問題補2021年份。其他原段落與題解保留。

正式content、catalog、production與build由主代理整合。整合manifest在 sources/notes/morning-phoneme-integration-20261111.json；production候選在 .qa/morning-phoneme-production-20261111.json。主代理接著校閱與檢查網站的公式、圖表、手機寬度及新題解析。

## 講義程式段落與基準

從正文抽出資料讀取、切分、上下文、句界、storage、GRU、CSV共7段程式，依前後順序實際執行，退出碼0；GRU loss仍3.7450971603，CSV2272列。執行紀錄 .qa/morning-phoneme-snippet-check-20261111.json。

另外直接讀選定的train_labels並計數：20句train最多的類別是0，2147／11868格；同一類在4句validation有351／2304格。固定猜0的正確率為18.090664%與15.234375%。記錄在sources/notes/morning-phoneme-baseline-20261111.json，已放入學習曲線段落。
