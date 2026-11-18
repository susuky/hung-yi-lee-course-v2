# ML2021 HW13 網路壓縮作業：來源閱讀與產製紀錄

日期：2026-11-10  
作者：official_catalog  
講義：network-compression-workshop  
官方課表項目：ml2021-spring-t01-r016  
官方頁面：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php

## 來源與完整閱讀

- 中文助教影片：https://www.youtube.com/watch?v=-RZ6Lyqg1_c，實際 2031.792472 秒，1920×1080。
- 影片／音訊：sources/video/-RZ6Lyqg1_c.mp4；sources/audio/-RZ6Lyqg1_c.wav。
- 無公開字幕。完整音訊以 faster-whisper small/int8、CPU 2 threads、unbatched、無 initial prompt、condition_on_previous_text=False 轉錄。
- ASR process dcdf6d26637a45abb45be948d931c2a7：exit 0、輸出讀至 cursor 2156、elapsed 567.6 秒。
- sources/transcripts/-RZ6Lyqg1_c.asr.json：816 cues。作者依序讀完所有 816 段，首段 3.31 秒、末段結束 2030.13 秒；對照全片 2031.792472 秒、PDF、Notebook 與候選原幀。
- 閱讀文字 sources/transcripts/-RZ6Lyqg1_c.reading.txt：816 行，依 1–240、241–450、451–660、661–816 四批全文閱讀。
- 原 ASR 字句保留。KD、Tensor、參數數字等依原碼／投影片解讀；1973–1977 秒近似「4907」的辨識，以 1967 秒畫面的 NTUCool 另一個模型 49,907 為準。原 starter 實際為 87,907。片尾計分細節使用完整 PDF 的文字與原圖。
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW13/HW13.pdf。
- sources/pdf/ml2021-hw13.pdf；sources/text/ml2021-hw13.json：18／18 頁文字完整讀完，assets/slides/ml2021-hw13/page-001.webp 至 page-018.webp 全部原尺寸逐張看過。
- 官方 Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW13/HW13.ipynb。
- 原始 JSON：sources/code/ml2021-hw13.ipynb，28 cells、1,637,768 bytes。
- sources/code/ml2021-hw13-source.txt 共 1,984 行；閱讀版 sources/code/ml2021-hw13-reading.txt 共 1,496 行。作者完整讀完所有 28 cells 的 markdown、code 與實質輸出。
- cell 20 的 80 輪／160 筆 train-valid 保存輸出逐輪閱讀、解析並重畫；162 個重複進度 widget 以數量紀錄。詳細 cell 清單：sources/notes/catalog-network-compression-notebook-output-review.json。
- Notebook 四張外連原圖全部實際取得並原尺寸看過：normal-depthwise-group、group-convolution、distillation-loss、learning-curve。原 distillation-loss URL 尾端 malformed '=100x' 移除後取得原圖，記在 acquisition。
- 英文影片 VnAAMj-xlAY 只取得 metadata，維持未讀。

## 原始程式核對點

- cell 7：Resize142、隨機水平翻轉／15度旋轉／RandomCrop128；valid/test 中央裁切；RGB數值除255，原碼未套ImageNet mean/std。
- cell 8：batch64；valid shuffle=True；原圖用PIL開啟，本篇Dataset明確轉RGB。
- cell 9：dwpw_conv 的 kernels 未定義，實跑重現 NameError；原示意 depthwise 的 positional/keyword 排列也以可執行片段替換。保留原 Notebook 原文。
- cell 10／12：原 StudentNet 17層 shape／87,907參數；附檔與原class固定輸入forward差0。
- cell 14：soft_loss=0 是原 TODO，原函式只剩 (1-alpha)CE。交換teacher輸出，原stub loss不變；本篇補 KL＋T²，另核解析梯度。
- cell 16：原預訓練老師載入與eval；主連結加8備援共9個Google Drive連結均404。
- cell 18：do_semi=True；teacher no_grad、argmax全6,786張、不設門檻；按shuffle=False順序寫samples。原unlabeled Dataset沿隨機train transform。
- 合併後9,866張，batch64且drop_last=True每輪用9,856張、略過10張。cell19沿用的舊TODO與cell18已有實作分開解讀。
- cell 20：Adam .0003、weight_decay1e-5、80輪、clip10；valid accuracy逐張計算；valid loss平均batch means，尾批20張權重需調整；原碼未保存best checkpoint。
- cell 22／23：測試eval/no_grad、Id/Category、enumerate從0。完整官方ZIP測試檔名0000–3346；本篇取樣保留原檔名ID。
- cell 24：原baseline門檻與strong-baseline外連曲線；該圖與cell20的80輪是不同紀錄。
- 1967秒NTUCool填答示例49,907為另模型；正文列明原starter87,907、本篇compact62,219。
- 歷史日期／計分／交件收進details，來源PDF與原片維持可回看連結。

## 老師復原與資料取得

- 九個原始teacher網址的HTTP404結果：sources/notes/catalog-network-compression-teacher-acquisition.json。
- 公開封存URL：https://raw.githubusercontent.com/vincent0628/NTU-ML2021Spring/master/HW13/teacher_net.ckpt。
- 取得日期2026-11-10；原檔44,818,553 bytes；SHA 569c2bba8b33a51e23784a87178b7417bbe2676f8414e13bc59ee8af75d1bc71。
- 名稱統一「復原版 ResNet18」。封存參考Notebook只讀下載／來源cells5、17、18、30；該cell18使用相同原官方teacher ID。
- 官方architecture：https://raw.githubusercontent.com/pytorch/vision/v0.9.0/torchvision/models/resnet.py。
- sources/code/torchvision-v0.9.0-resnet.py：389行中的1–280行全文閱讀，涵蓋conv helpers、BasicBlock、Bottleneck、ResNet與resnet18工廠；主實驗抽取必要官方定義。
- weights_only=True配合已核對官方類別讀取原module，抽出純tensor state_dict，再由新模型strict載入。
- 11,182,155參數、122 state keys；完整architecture／key／shape／dtype保存在sources/notes/catalog-network-compression-teacher-validation.json。
- 純state：sources/data/ml2021-hw13/teacher_resnet18_recovered_state_dict.pt；44,810,123 bytes；SHA dfc02ed23e6529741124b9f400d46b960694153b7b17f74c051ee9b41d0c0e2a。
- 重建固定輸入logits差0；復原版老師在本次33張固定valid切片33／33、CE約1.35168e-5。封存未附完整訓練資料清單，正文依此切片敘述；助教原85.5%屬另一份原始紀錄。
- 官方Food11 ZIP：Google Drive 1awF7pZ9Dz7X1jn1_QAiKN-_v56veCEKy，完整962,849,330 bytes、13,873張jpg。
- 沿完整中央目錄，seed202113分層取樣：train66、valid33、unlabeled11、test11，共121張；HTTP Range讀9,903,956 bytes，每張以ZIP CRC32核對。
- sources/notes/catalog-network-compression-data-acquisition.json保存完整樣本member、label、尺寸與實際路徑；原完整目錄在sources/notes/ml2021-hw3-archive-manifest.json。
- 原類別資料夾00–10；測試0000.jpg至3346.jpg完整連續。目錄未列sample submission；CSV依原程式與原檔名建立ID。

## 第一手技術來源閱讀範圍

- Hinton等，https://arxiv.org/pdf/1503.02531，§1–2.1全文：soft target、同溫度、T²、hard/soft混合與高溫去平均logit近似。
- MobileNets，https://arxiv.org/pdf/1704.04861，§3.1–3.2全文：DW/PW、BN/ReLU、參數與MAC公式。
- PyTorch 2.15 KLDivLoss：https://docs.pytorch.org/docs/2.15/generated/torch.nn.KLDivLoss.html，input/target、log probability、batchmean／mean與示例。
- PyTorch 2.15 Conv2d：https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html，groups整除、depthwise multiplier、bias、weight/output shape。
- 進階TAKD／DML／RelationalKD只沿助教列出的方向作銜接，本文沒有擴寫其未讀方法細節。

## 實跑與結果閱讀

- 主命令：.qa/torch-env/Scripts/python.exe experiments/network_compression_workshop.py。
- 主程式688實際行全文；初次實跑SHA 0286cd21fca50225940cc846383dfe4cec3b726f75d061dea78d816116760da4。
- 當前SHA 9aff1c6efc23d93156316f50c0612ccefa7181ec22a2fd7758617a7f2244cbc9，唯一差異是mini-training圖y軸上限33→35。
- 主process104107014f0242888cef8cae0b91c9f8：exit0、輸出讀至6136、54／54 checks通過。
- checks.json：experiments/output/network-compression-workshop/checks.json，4,635行，SHA e2cc40e53febd3595a371aa39ca62c51640d67f5a671f423cdf68f5e4a359af8。
- 作者解析完整JSON並依語意群組全讀：toy/data/teacher/pseudo/original_notebook/training/training_comparison/costs/latency/validation/checkpoint/parameter_budget/checks；含3×4輪紀錄、160行原輸出、106層成本、全部54 checks與全部CSV配對。
- toy核對：KD解析梯度最大誤差2.22e-16；11類KL mean相對batchmean差11倍；高溫T²KL趨近centered-logit近似；老師錯誤偏好可讓target logit梯度為正。
- DW/PW線性合成最大差3.33e-16、各input kernel切片rank1；18432對2336參數；group12→6,g3為216；錯誤groups整除實際報錯。
- requires_grad=False＋no_grad的train BN仍更新counter與running mean；eval之後停止變動。教師完整state前後逐項相同，grad皆None。
- 三臂固定train66/valid33、中央crop、無augmentation；starter hard/KD同初始權重、全三臂同批次順序；每臂4epochs×6batches=24updates。
- 所有checkpoint按最低sample-weighted validation CE選epoch1，三臂都3／33；CE依序2.4015362913、2.4015888734、2.3982954748。
- main training不使用11張pseudo；pseudo threshold0與.8皆保留11張，最低confidence.9991642237。
- 單張float32 CPU2，3warmup/12repeats；teacher/starter/compact medianms=21.0464/12.06875/1.8566。
- MAC範圍只Conv2d與Linear；teacher592188928、starter266936780、compact10750016；參數11182155/87907/62219。
- 原starter第二Conv141705216 MAC，占53.0857%。參數下降與MAC/latency分別敘述。
- valid batch11／10均3／33，CE差2.889922e-8。原660張尾批平均示例1.272727與1.818182實算。
- compact checkpoint model reload logits差0；保存model/optimizer/config/RNG，但本次沒有另做完整續訓比較。
- CSV11個原ID：40,348,416,458,464,1132,1341,2399,2662,3186,3252；全部Category4。writer逆序輸入後還原；重複、缺漏、class11皆拒收。
- teacher evaluate未提供teacher_logits時teacher_agreement/soft_T4欄的0為未計算預設；正文沒有將它們列為教師評分。
- 原80輪：最高valid accuracy epoch76=.66061；最低原valid loss epoch69=.52712；最後epoch80valid=.61667/loss.57082。
- plot-only process e73ad2219d2848ca88b968b128ceaed0：exit0、drained52。讀現有JSON重畫，沒有重跑模型或改results。
- 三張最終實算圖全尺寸看過：mini-training.png、model-costs.png、official-saved-history.png。

## 原幀選擇

全53候選均以原生view_image逐張原尺寸看過；最終採24張。候選／取捨／使用章節完整列在sources/frames/-RZ6Lyqg1_c.json。

| 秒數 | 採用 | 閱讀紀錄 |
|---:|:---:|---|
| 34 | 是 | 清楚：任務定義，小模型模擬大模型，Food11分類。 |
| 62 | 否 | 重複34且原畫面文字部分缺損；不採用。 |
| 73 | 是 | 清楚Food11雙圖；與HW3共用資料。 |
| 104 | 否 | 清楚兩條路徑KD與Architecture；正文開頭已用34秒任務圖銜接，未重複採用。 |
| 147 | 否 | 與104相同Intro；不重複採用。 |
| 249 | 是 | 清楚教師/學生、soft/hard標籤圖與原老師85.5%。 |
| 289 | 否 | 清楚的蒸餾圖；與249秒同頁，候選重複。 |
| 350 | 是 | 清楚的標準卷積、depthwise與pointwise圖及參數公式。 |
| 386 | 否 | 原影片文字破損，排除。 |
| 449 | 否 | 卷積比較圖清楚；與350秒同頁。 |
| 496 | 是 | 參數上限≤100000與test推論規定全頁清楚。 |
| 531 | 否 | 同496頁清楚；候選重複。 |
| 639 | 是 | 非可訓練參數與ensemble總數規則清楚。 |
| 663 | 否 | 與639同頁清楚，候選重複。 |
| 697 | 是 | simple/medium/strong歷史baseline與建議清楚。 |
| 737 | 否 | 與697相同畫面，候選重複。 |
| 824 | 是 | Boss baseline進階蒸餾TAKD/DML/Relational及pruning建議清楚。 |
| 847 | 否 | 原影片文字破損，排除。 |
| 880 | 否 | 原影片文字破損，排除。 |
| 967 | 是 | strong baseline的learning curve清楚，圖中step60 train.7774/test.7305/valid.6909。 |
| 1018 | 是 | train transform142 resize/flip/15°rotation/128crop清楚，採用。 |
| 1028 | 是 | 五種連接圖與藍/綠完整圖例清楚，取代1232。 |
| 1035 | 否 | 同1028圖，取代候選重複。 |
| 1069 | 是 | 12輸入6輸出，標準對groups3的示意圖清楚。 |
| 1098 | 否 | 與1069同圖且少量字形破損，排除。 |
| 1158 | 否 | 連接圖上半被頁面工具列裁掉；最終採1028秒完整畫面。 |
| 1232 | 否 | 連接圖完整：藍色跨通道，綠色spatial receptive field；最終採1028秒含完整五行與圖例的畫面，1232為重複候選。 |
| 1279 | 是 | 示意程式與groups=in_chs反白清楚；原depthwise行含示意keyword語法，正文給可執行版本。 |
| 1319 | 否 | DW/PW程式清楚，dwpw函式底部被畫面裁掉。 |
| 1328 | 是 | dwpw_conv完整函式清楚，kernels typo可直接辨識。 |
| 1357 | 否 | 與1279同一示意程式，無新增內容。 |
| 1368 | 否 | StudentNet開頭，只顯示首層，完整shape改用1439。 |
| 1379 | 是 | GAP→Linear(100,11)與forward clear，適合GAP章。 |
| 1439 | 是 | torchsummary原版17層shape與87907總參數全部清楚。 |
| 1493 | 是 | soft label圖、相似類別與loss示意清楚。 |
| 1564 | 否 | 與1493同頁，字形破損；排除。 |
| 1619 | 否 | KD公式＋soft_loss=0清楚，與1649同一程式不同捲動位置。 |
| 1649 | 是 | KD TODO的完整6行函式與teacher設定清楚，採用。 |
| 1686 | 否 | teacher下載／eval／輸入transform提醒清楚。 |
| 1712 | 是 | 原載入teacher的ResNet主體與BasicBlock清楚，採用。 |
| 1763 | 否 | pseudo-label章開頭與test使用規定，已有496來源，候選重複。 |
| 1838 | 是 | get_pseudo_labels 原實作no_grad、argmax與shuffle=False清楚。 |
| 1843 | 是 | samples重新配對、ConcatDataset及drop_last=True皆清楚，採用。 |
| 1847 | 是 | 原Training段optimizer與80epochs清楚；markdown仍沿HW3舊TODO，正文依已存在實作說明。 |
| 1855 | 否 | 跳回KD函式與loss公式，同1649，排除重複。 |
| 1866 | 否 | Training段舊說明，與1847重複且程式被裁。 |
| 1873 | 否 | 同1866，排除重複。 |
| 1879 | 否 | Testing文字與shuffle=False說明清楚，測試程式尚未入鏡。 |
| 1882 | 是 | CSV enumerate0與Id,Category格式清楚，採用。 |
| 1884 | 否 | 同1882CSV程式，候選重複。 |
| 1898 | 否 | 與967相同strong baseline曲線，在Colab頁面，排除重複。 |
| 1967 | 是 | NTU COOL示例總參數49,907；這是另一份示例，不是原starter的87,907。ASR 4907依原畫面更正解讀。 |
| 1995 | 否 | NTU COOL模型報告示例後半，與1967同組49,907模型。 |

## 文字、公式與可執行片段

- 完整草稿29節、12題；24原幀＋3實算圖。
- .qa/network-compression-workshop-katex-check.json：113式全部實際KaTeX render成功，無控制字元。
- .qa/network-compression-workshop-reference-html-audit.json：正文96式經HTML parser完整保留；27圖、24時間碼、33本地引用、全部lesson ids通過。
- .qa/network-compression-workshop-snippet-check.json：16 Python blocks parse；13節實際片段連接執行。
- 片段process c354ce08e00f4f03b212d59d94ae5024：exit0、輸出讀至3446。
- 片段另建新CompactStudent，使用已存在2張圖做1次更新，接33張streaming validation；教師state/grad不動、學生模式恢復。
- 顯示的checkpoint與CSV片段讀回既有epoch1模型，11列CSV逐列與主結果相同；folder adapter在已取得樣本資料上驗得66/33與(3,128,128)。
- 原主訓練與checkpoint保持原版本；片段新增的1次更新只核介面串接。
- root全文peer通過：29節／12題、688行helper、全部語意結果群組／54 checks／3×4輪／160原輸出／106層成本／完整teacher architecture與122 state schema；6張原幀350/1069/1439/1649/1838/1967及3實算圖均實際看過。
- root紀錄：sources/notes/root-network-compression-workshop-peer-20261110.md，SHA f6adcb39de8d68c70acf56c7a4c07bfa762bfb929001ea1f41328e206f08bd44。
- 正式稿content/lessons/network-compression-workshop.json，SHA 9dbc2a045b9d7361affc024490f6125dc4aa618ccf253be5ca39267176dc1c0e；與已測已審草稿只差status=ready。
- 正式KaTeX與HTML引用稽核重新對正式檔執行；片段的已執行程式內容與正式版本相同，原snippet紀錄保留原SHA與讀稿路徑。
