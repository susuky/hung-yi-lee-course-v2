# ML2021 HW14 持續學習作業：來源與實作閱讀紀錄

日期：2026-11-10  
作者：official_catalog  
講義：continual-learning-workshop  
官方課表項目：ml2021-spring-t01-r017

## 1. 官方來源與本篇範圍

- 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 中文助教影片：https://www.youtube.com/watch?v=VwiwRr1k8n8
- 官方 PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW14/HW14.pdf
- 官方 Colab：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW14/HW14.ipynb
- 原始 Notebook：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW14/HW14.ipynb
- 目錄中的英文影片 ITmtJoy2PfA：本次讀取 metadata，source_read 維持未讀。
- 既有 continual-learning-mechanisms 的 11 節／6 題已全文閱讀；新篇處理 Permuted MNIST 作業的資料、原始程式、可執行反例與實跑。既有 finetuning-forgetting 僅核對 metadata／節名。

## 2. 中文影片、ASR 與尾段

來源媒體 sources/video/VwiwRr1k8n8.mp4，1920×1080，實際片長 1668.516281 秒；音訊 sources/audio/VwiwRr1k8n8.wav，16 kHz mono。

- 全片轉錄：sources/transcripts/VwiwRr1k8n8.asr.json。
- 逐段閱讀版：sources/text/VwiwRr1k8n8-asr-reading.txt，431 行，431／431 cues 全文讀完，首句 0.56 秒，末句 1661.10 秒。
- faster-whisper small / int8 / CPU 2 threads，unbatched、無 initial_prompt、condition_on_previous_text=false、VAD=true。
- 原 process ab561c5c609d4bec9f7813780d2da0fe：exit 0，輸出已讀完，final cursor 1203。
- ASR 原始 cue 文字保留。Lifelong Learning、NTUCool、EWC/MAS/SI/RWalk/SCP 與公式記號以原 PDF／Notebook／實際畫面核對。
- 片尾 1661.10–1668.516 秒的音訊 RMS 2759.762、max_abs 32768；原幀 1667 秒是停止錄製視窗。
- 對 1649 秒到結尾另作無 VAD 轉錄，sources/transcripts/VwiwRr1k8n8-tail-recheck.json；4／4 cues 全文讀完。1649–1652.34 秒 TA email、1654.12–1654.62 秒連接語、1654.88–1659.74 秒「作業14投影片說明到這裡」、1660–1661.04 秒「謝謝大家」。後續無新講解句。
- 尾段 process d05c05005b644d058acf0b2b01d8e667：exit 0，輸出 drained 798。
- source_read 覆蓋 00:00–27:48.516，含整段 ASR、片尾局部轉錄與候選原幀核對。

## 3. PDF、原始 Notebook 與保存輸出

- sources/pdf/ml2021-hw14.pdf：34 頁，2,038,466 bytes。
- sources/text/ml2021-hw14.json：34／34 頁抽文全部閱讀。
- assets/slides/ml2021-hw14/page-001.webp 至 page-034.webp：34 張原頁全部實際逐張檢視。
- sources/code/ml2021-hw14.ipynb：42 cells。
- sources/code/ml2021-hw14-source.txt：2251 行，42／42 markdown／code cells 與實質輸出全部讀完。
- 原 Notebook cell 16 的排列影像、cell 0 taxonomy 外連圖、cell 38 SCP Algorithm 1 外連圖，三張均以原尺寸實際檢視。
- 六方法原保存 history 各 50 值，共 300 值均讀完；原始最終平均正確率 baseline 83.720%、EWC 91.094%、MAS 95.094%、SI 90.428%、RWalk 93.986%、SCP 92.624%。
- 原 λ 分別為 0、100、0.1、1、100、100。原 Notebook 只有 NumPy seed，方法各自新建模型；重要性估計使用已見任務的 test loaders。正文原保存結果以這組來源條件解讀。
- 原歷年交件為 NTUCool 25 題、多選全對才得分、每題 0.4、採最後送出、2021-07-02 23:59；正文置於歷年規則 details。

### 原始程式核對要點

1. cell 4 的 permutation 回傳路徑呼叫 view 後未接回傳值，實際 shape 是 (784,1)；cell 8 的 MLP forward 再 flatten，使原模型仍可運作。
2. cell 6 預設 5 tasks、每 task 10 epochs、batch 128、test batch 8192、lr 1e-4、NumPy seed 0。
3. cell 8：784→1024→512→256→10，共 1,462,538 參數，float32 5.5791397 MiB。
4. cell 10：每輪 task loss 加 penalty；lll_object.update 在 zero_grad／backward／optimizer.step 前呼叫。SI/RWalk 因此讀到前一次留下的梯度與位移，最後一步未被收入。
5. cell 12：evaluate 留下 eval 模式且梯度仍啟用；參考函式以 no_grad 並在結束恢復呼叫前模式。
6. EWC cells 23/25：先算 batch mean NLL 的梯度再平方，以 batch 數平均。原重要性對全部舊 test loaders 在當前參數重新估計，anchor 只存最近參數。
7. MAS cells 27/29：每 batch 平方輸出 norm 的平均，再對其參數梯度取 abs。與每例梯度先 abs 再平均的順序不同。
8. SI cells 31/33：epsilon 0.1；只在已有 grad 時建立 W buffer；舊 grad 含當時 total loss 的 penalty。
9. RWalk cells 35/37：F 初始化 0、每個 loader 作 0.6 衰減，加入 0.4×gradient²／總 batch 數；順序影響不同 loader 的權重。Omega 更新含 0.5 F Δ² + 0.1 分母及前後平均；同樣有原 SI 的 update 時序。
10. SCP cells 39/41：每個輸出先對資料取 mean，100 個 normalized projection 再平均後 backward 一次、取 abs。原 Algorithm 1 的每個方向 gradient outer product 平均，在 diagonal 上為梯度先平方後平均。

## 4. 原幀與實算圖逐張檢視

36 張候選原幀全部原尺寸實際查看，seconds：
45, 75, 105, 137, 162, 225, 275, 294, 321, 342, 408, 451, 488, 507, 581, 678, 735, 792, 829, 865, 899, 925, 1000, 1065, 1135, 1208, 1258, 1310, 1362, 1402, 1440, 1482, 1542, 1608, 1645, 1667。

正文採用 26 張：
75, 105, 162, 225, 275, 294, 342, 408, 451, 488, 507, 581, 735, 829, 865, 899, 925, 1000, 1065, 1135, 1258, 1310, 1402, 1482, 1542, 1608。

manifest：sources/frames/VwiwRr1k8n8.json。每張採用原幀均有原影片秒數連結與貼近畫面的圖說。
正文另採用 Notebook 的 SCP Algorithm 1 圖，以及四張實跑圖，共 31 圖。

四張實跑圖均已原尺寸檢視：
- assets/experiments/continual-learning-workshop/validation-matrices.png
- assets/experiments/continual-learning-workshop/training-and-retention.png
- assets/experiments/continual-learning-workshop/importance-order.png
- assets/experiments/continual-learning-workshop/source-saved-histories.png

## 5. 原始方法論文閱讀範圍

以下列出實際閱讀頁段；完整 PDF 與抽文保存在 sources/pdf、sources/text。

| 方法 | 第一手來源 | 實際閱讀範圍 |
| --- | --- | --- |
| EWC | https://arxiv.org/pdf/1612.00796v2 | PDF 1、2、3、8、9、10 頁文字；第 3 頁原圖。核 Eq.3、逐任務 anchor、Fisher 估計與實驗條件。 |
| MAS | https://arxiv.org/pdf/1711.09601v4 | PDF 3–7 頁，§3、§4.1–4.3；第 6 頁原圖。核輸出敏感度、逐例 gradient norm 與平方輸出 norm 變體。 |
| SI | https://arxiv.org/pdf/1703.04200v3 | PDF 1–5、10 頁；第 3、4 頁原圖。核路徑積分、W/(Δ²+ξ)、任務邊界重設與 Fisher 附錄。 |
| RWalk | https://arxiv.org/pdf/1801.10112v3 | PDF 3–9 頁，§3、§4.1–4.2；第 7、8 頁原圖。核每步 EMA、區間 score、負值裁切、歸一化與新舊平均。 |
| SCP | https://hdl.handle.net/2134/12021216.v1 | accepted manuscript PDF 1–9 頁（含封面）；PDF 8、9 頁原圖與 Notebook Algorithm 1 原圖。核資料平均、projection gradient outer product 及 diagonal。 |
| iCaRL | https://arxiv.org/html/1611.07725v2 | Introduction、§2.1–2.2、Algorithms 1/2，核 exemplar memory、nearest mean 與 distillation。PDF 另存 hw14-icarl-quiz-reference.pdf。 |
| LwF | https://arxiv.org/pdf/1606.09282v3 | Introduction、§3（PDF 4–5 頁）、Figures 2/3，核新輸入上的舊模型 targets 與新任務 label loss。 |
| GEM | https://papers.nips.cc/paper/7225-gradient-episodic-memory-for-continual-learning.pdf | §2–3、Algorithm 1（PDF 2–5 頁），核 ACC/BWT、episodic memory 與梯度內積限制。 |
| DGR | https://papers.nips.cc/paper/6892-continual-learning-with-deep-generative-replay.pdf | Introduction、§3/3.1、Figure 1（PDF 3–4 頁），核 generator＋舊 solver responses 與新資料混合。 |

SCP 原 OpenReview PDF 回應 403，改取作者大學保存的 accepted manuscript。Notebook 的 SCP 外連圖第一次 503，原網址重試成功。取得過程依時間保留在 extra-acquisition 與 frames-acquisition，成功來源另列，不覆蓋原失敗回應。

SCP 本地路徑：
- sources/pdf/hw14-scp-author-manuscript.pdf
- sources/text/hw14-scp-author-manuscript.json
- assets/slides/hw14-scp-author-manuscript/page-008.webp
- assets/slides/hw14-scp-author-manuscript/page-009.webp（原文第 8 頁／Algorithm 1）
- assets/slides/ml2021-hw14/notebook-cell-038-scp.png

## 6. 可重現反例與主程式

程式 experiments/continual_learning_workshop.py，611 行，全文讀完。
SHA：221c3049af81375429fc00a285b6cf2eaf05ae512aa740a390f3d34195575840。

來源中的 Model／原方法 class 由 AST 抽取後執行；原始 Notebook 保持原樣。參考實作另給逐例 Fisher、逐例 MAS、after-step SI 與逐 projection SCP。

### 重要反例數值

- 原 permutation shape (784,1)，反排列逐元素相同。
- 參數逐層 803840、524800、131328、2570，合計 1462538；每份 float32 5,850,152 bytes。
- 二次 penalty：theta=[1,3]、anchor=[0,1]、importance=[2,.5]、lambda=4；penalty=16、gradient=[16,8]。
- EWC 相反 label 的兩例：batch size 2 的原估計為 0；batch size 1 與逐例平方參考均為每個權重 0.25。
- EWC 3 例尾批：原 batch 平均估計 45/32=1.40625；逐例參考 7/6。
- MAS 兩例輸出梯度 +2/−2：abs(mean gradient)=0；mean(abs gradient)=2。
- SCP 相反方向：先平均方向再 backward 得 0；逐方向平方平均得 [[1],[0]]。資料平均保留在每個方向的輸出內。
- SI L=.5(w−2)^2、SGD .1：w=0→.2→.38；原 W=.4；after-step W=.724。分母 .38²+.1=.2444，importance 分別 1.6366612 與 2.9623568。
- 相同步驟的實際 loss 降幅 .6878，first-order 累加 .724；差 .0362 來自二次曲率項，正文列出完整手算。
- 原 SI 只有一 batch 時，下一任務 constructor 讀取不存在的 weight_W，實際 exception 已保存在結果。
- RWalk 兩個單例 loader 對調：F=.480000019 與 .320000023，對上每 loader 的 .6 衰減。
- 原 evaluate 留 eval 模式、仍 grad enabled；參考 evaluate 保持 sample weighting、no_grad 與 mode restore。
- toy accuracy matrix：A=.7833333、BWT=−.1、F=.125，forgetting 採每個舊任務歷史最好值減最終值。

29 個 counterexample 區塊及主實跑 211 checks 全部讀完。results.json 的實際檔名為 checks.json，另存 counterexamples.json。

## 7. 真實 MNIST 小訓練

四個原 MNIST gzip 取自 https://ossci-datasets.s3.amazonaws.com/mnist/，放在 sources/data/mnist/。原 train 60000、test 10000。

- train：每類 100，共 1000；valid：每類 20，共 200；原 train IDs 不重疊，seed 2021。
- held-out test：每類 50，共 500，選自原 test，seed 2022。
- importance calibration：train 內每類 10，共 100。
- 五個固定 permutation：identity＋NumPy RandomState(0) 的四次排列。
- 三組共享同一初始化、同一 data split／permutation／batch order。
- 每 task 10 epochs、batch 128（尾批 104）、每輪 8 updates；每組 400 updates／50000 sample presentations。
- 共三組、合計 1200 updates。Adam 1e−4，依原作業每個 task 重設。
- baseline lambda 0；per-task empirical Fisher EWC lambda 100；after-step SI lambda 1、epsilon .1。
- 固定 task 第 10 輪狀態，valid 用於記錄；五任務訓練結束後讀 held-out test。
- SI path 用 unregularized task gradient 與實際 optimizer delta；consolidation 把負 W 裁成 0，此選擇已在正文標明。本次五個邊界實際負 W 數皆 0。
- EWC 各 task 保留各自的 importance／anchor；4 個 bank 的兩類 float32 張量約 44.633 MiB。

| 組別 | 最終 seen-task valid mean | BWT | 平均 forgetting | 五任務 held-out test mean |
| --- | ---: | ---: | ---: | ---: |
| baseline | .829 | −.04375 | .04375 | .7948 |
| per-task EWC | .842 | −.02375 | .02625 | .8004 |
| after-step SI | .829 | −.045 | .045 | .7944 |

最終五任務 valid rows：
- baseline [.765,.805,.835,.875,.865]
- EWC [.825,.840,.835,.855,.855]
- SI [.765,.805,.835,.875,.865]

held-out correct counts（各分母 500）：
- baseline [367,375,403,419,423]
- EWC [397,388,397,402,417]
- SI [366,375,402,420,423]

最後一輪平均 task CE／total：
- baseline .2482198853／.2482198853
- EWC .3188886890／.5689835148，weighted penalty 約 .2500948257
- SI .2482411952／.2486015441，weighted penalty 約 .00036034894

所有三組共 150 epoch logs、每輪 seen-task metrics、全部 matrices／held-out per-task metrics／importance summaries 已從完整 JSON 解析後閱讀。完整 split/permutation/batch seed plan 保存在 split-permutations.json。

Checkpoint：保存模型、Adam、SI anchor/importance/path、Torch RNG 與 split/settings；重載後用預先固定的兩個 64 例 batch 接續，loss [.09358720481395721,.10543663054704666] 完全相等，模型與 path 最大差皆 0。這兩個驗證 update 獨立於三組各 400 updates，資料次序固定、模型無 dropout。

## 8. 執行與檢查紀錄

主命令：.qa/torch-env/Scripts/python.exe experiments/continual_learning_workshop.py

- process f441a02445744ddeba6e375f092496f5，exit 0，stdout 已讀到 drained，final cursor 2810，35.0908855 秒。
- checks：experiments/output/continual-learning-workshop/checks.json，6343 行，SHA 27f78cfca1e764ea1a167fef17a278ad7627908939a94b25004a9e3d363ab6c5。
- 全部 211 checks passed。
- 結果讀取 process 2123f596bef740b38ddfec2147e5be6d，exit 0，輸出 drained 84495；解析全檔後讀取所有語意群組和完整 150 epoch logs。
- 四張結果圖已逐張原尺寸實看。
- 顯示程式第一次串接，固定排列的小例 x 覆蓋了 minibatch x；已將小例改名 pixels。
- 修正後顯示片段 process 620a5cbccdd147bdaa537c7d6242ddb7，exit 0、drained 2372。
- 9 段 Python AST parse；8 段依初始化、permutation、reshape helper、evaluate、EWC、SI、SCP、checkpoint 實接。
- 顯示片段的額外訓練為新建模型的一次 8 圖 SI update；consolidate 後 path 清空，importance sum 1.2168045365。
- SCP 顯示段與附檔 helper 最大差 0；checkpoint 重載模型最大差 0；evaluate 處理 200 例並恢復 train 模式。
- .qa/continual-learning-workshop-snippet-check.json 保存執行區塊、驗證量與實際 draft SHA。
- KaTeX 158 式全部成功；HTML parser 後 134 個正文公式完整保留；31 圖、26 時間碼、42 個本地路徑、related／prerequisite ids 均通過。12 題答案位置為 0,1,2,3 依序輪替。
- .qa/continual-learning-workshop-katex-check.json
- .qa/continual-learning-workshop-reference-html-audit.json

## 9. 內容覆核與整合

32 節、12 題、31 圖，正文包含原始來源條件、自建手算與三組固定條件的真實小訓練。Root 已獨立全文覆核通過：32 節／12 題、611 行 helper、6343 行結果的所有語意群組／211 checks／150 epochs／300 個舊保存值、6 原幀、1 Notebook 原圖、4 實算圖及 SCP primary。最後兩處修訂為 Algorithm 1 圖說改第 3–7 行、SCP 顯示片段直接加入 seed／device／dtype／方向初始化與 model.eval()。

- root peer：sources/notes/root-continual-learning-workshop-peer-20261110.md
- peer SHA：b1afaf2edd89c5477792eaa2d4434ab7c5d372ec760ce054df9156b0b4ede43e
- peer 通過 draft SHA：c1afa977d93ca1e25c36024ae123fea7d5cf6ae803c3d78cfe245cc4afd572bc
- 正式檔 content/lessons/continual-learning-workshop.json，SHA f208268921f2a9e748b6b7bc2c01726dad46ee3ff3dc25852bc9fa38350ff2f2；與 peer draft 僅 status: draft→ready 差異。
- SCP 最後修訂的 scoped snippet：.qa/continual-learning-workshop-scp-snippet-check.json；process 8fe8f6c021a9485c8c7e7389f102c005，exit 0、drained 623。執行頁面初始化與 SCP 片段，0 次訓練更新，100×10 方向，norm 約 .99999988–1.00000012，device CPU／float32、model.training=false；與 helper 重要性最大差 0。
- 正式檔 KaTeX process 240ebf88b7064a1b98f01d35116494a6、HTML process 1c5eecf4318c454291ba94d505e997d2 均 exit 0 並 drained；158 式、134 正文式、31 圖、42 路徑與 26 秒數連結通過。

作者只寫本篇 content、experiments、source acquisition／reading／production／integration 與 scoped QA。共用 catalog、index、routes、app、build 與桌機／手機 UI 由 root 整合。
