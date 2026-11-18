# Network Compression：2026-11-10 閱讀與製作紀錄

## 成品與主來源

- content/lessons/compression.json：由既有 6 節擴寫為 19 節，16 張原片幀、3 張保留官方 PDF 圖、6 題附解析；原有成本、剪枝、蒸餾、量化、低秩與動態計算的正確內容保留並展開。
- 本輪正文 SHA-256：ff9cca513352a5392dacacd8918e1ffdb60e114e6d0d6ea0ff04ce161c8c0aa1。
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php 。Network Compression 的中文第二段連到 xrlbLPaq_Og。
- 本次完整原片：https://www.youtube.com/watch?v=xrlbLPaq_Og ，標題「【機器學習2021】神經網路壓縮（二）－從各種不同的面向來壓縮神經網路」，片長 3406 秒（56:46）。
- Creator zh-TW 字幕 1548 段，起訖 1.37–3401.14 秒。按索引 0–219、220–439、440–659、660–879、880–1099、1100–1319、1320–1547 七批完整閱讀；各批 output 11721、11084、11628、11929、12995、12863、13683 bytes，全部未截斷、has_more=false。
- 第一段剪枝原片與其他年度助教片沒有在本輪列入逐片完成。本輪 production 只更新 xrlbLPaq_Og。
- 官方 PDF tiny_v7.pdf 全 37 頁文字已讀；沿用 sources/pdf/ml2021-tiny-v7.pdf。原文網址：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/tiny_v7.pdf。
- 保存素材：sources/video/xrlbLPaq_Og.mp4；sources/transcripts/xrlbLPaq_Og.zh-TW.json 與 .vtt。
- 下載及字幕 metadata：sources/notes/compression-acquisition-20261110.json。Creator 與 automatic 均列 zh-TW，本輪使用 creator，不用 ASR。
- 已驗證下載腳本 .qa/acquire-compression.py，沿用 domain acquisition 的參數；process 0e452d1be67d4e78bf0bed586f7c4a11，exit_code=0。

## 全片內容與正文對照

| 秒數 | 原課內容 | 正文 |
|---|---|---|
| 0–383 | 師生軟分布、類別相似、未看過某數字的例子 | distill、teacher-signals |
| 384–676 | Ensemble、temperature、100/10/1 logits | teacher-signals、temperature、temperature-gradient |
| 677–1051 | 問答：logit／中間層配對、助教模型、高溫、集成；也談 lifelong replay | teacher-signals、temperature-gradient；replay 連既有 finetuning-forgetting |
| 1052–1425 | 少 bits、分群、Huffman、BinaryConnect 與表格 | quantization、codebook、binary-training、binary-results |
| 1429–1750 | 問答：EWC 重要性儲存、群聚訓練與群中心、壓縮誤差；噪音問題未展開 | codebook、quantization；EWC 詳述於既有 continual-learning-mechanisms |
| 1754–2297 | 標準卷積、depthwise、pointwise、參數比例 | depthwise、conv-cost |
| 2298–2694 | 低秩、瓶頸維度、把卷積看成兩段線性映射 | low-rank、rank-quality、factorized-kernels |
| 2695–2753 | 架構參考與作業提示 | 連結官方來源；正文採明確成本式 |
| 2754–3059 | 裝置預算、dynamic depth、多出口共同損失 | cost、dynamic-depth |
| 3060–3169 | 共享權重的多種寬度、Slimmable | dynamic-width |
| 3171–3288 | 依輸入難度退出、貓／捲餅示意 | dynamic |
| 3289–3348 | 課程成績與選作業的閒談 | 不列為模型操作步驟 |
| 3350–3401.14 | 壓縮方法可以組合、收束 | run-and-evaluate |

自製數值例子以「假設」「教學算例」給定輸入。MAC 是公式計數；早退的 2M/6M 與延遲的 6ms+4ms 為給定情境。原研究表格另標明來源與設定。

## 原片與 PDF 圖片

抽幀命令：
.venv/Scripts/python.exe scripts/extract_keyframes.py xrlbLPaq_Og 116 328 486 667 1128 1248 1285 1333 1408 1850 1980 2124 2295 2495 2681 2705 2855 3022 3148 3248 3378

Process 26c7241755a84cb2b920a621554b48d8，exit_code=0。21 候選、3 張 contact sheets 已完整檢視。
Manifest：sources/frames/xrlbLPaq_Og.json。
Contact sheets：.qa/contact-sheets/xrlbLPaq_Og-1.jpg、-2.jpg、-3.jpg。

採用並逐張以 1280×960 原尺寸檢視的 16 幀：
328、486、667、1285、1333、1408、1850、1980、2124、2295、2495、2681、2855、3022、3148、3248。

- 116 只有教師分布，學生目標尚未完整；改用 328 完整師生圖。
- 1128 只有減少 bits 的一行文字，實際機制用量化公式與四值表展開。
- 1248 與 1285 同頁，採 1285 保留完整字典與 Huffman 條列。
- 2705 是架構文獻清單；正文用原課算例展開 MobileNet 的分離卷積。
- 3378 是五種方法清單；正文收尾直接給可操作的組合流程。
- 保留官方 PDF 第 6、7、9 頁剪枝圖，三張皆重新以原尺寸檢視。
- 所有圖 a.href 指向本機圖片以供放大；原片圖的 figcaption 末端另有 MM:SS 原片連結。PDF 圖保留頁碼。

## 原教材需補出的條件與精確處理

1. 標準 KD 的 teacher target 固定。先算 p−q，再推同溫度下 (pT−qT)/T；乘 T² 後梯度為 T(pT−qT)。
2. 高溫梯度近似 1/T² 的條件，是溫度大於中心化 logits 幅度。T² 縮放後接近中心化 logits 配對；文中給梯度與 KL 值的極限，避免把課堂未縮放的高溫問答套到所有損失設計。
3. 論文未見數字實驗實際移除 digit 3，教師仍見過它。133/1010 錯誤與加 bias 3.5 後 14/1010 的結果分列，後者的 bias 是依測試集挑選；課堂以 7 作直覺比喻。
4. 分群圖 2 bits 指索引。16 個索引加 4 個 FP32 中心共 160 bits=20 bytes，原 FP32 為 64 bytes；有檔案標頭時另外加。
5. 原圖固定配色的中心平均為 -0.4166667、0.4、2.8666667、-4.2；圖中文字採一位小數。1.3 在原圖綠群，若續做最近中心重新分配會移到藍群；不是把這組配色寫成已收斂 k-means 解。
6. 固定原圖四中心還原的 SSE=7.24、MSE=.4525。群組頻數6/5/3/2的 Huffman 索引31bits，加字典後整byte打包20bytes；大樣本1/2、1/4、1/8、1/8另給272→240bytes的payload例子，碼表資訊另計。
7. BinaryConnect 實數 shadow 權重累積更新，傳播使用二值權重；sign 梯度採代理路徑。原圖表中 deterministic 測試用二值，stochastic 表中結果測試用實數，依原論文2.6節分清。
8. Depthwise 採每輸入通道一個filter；18+8=26。字幕2116秒一處把18寫成8，原圖2124秒顯示18，正文採正確計數。
9. 1/O+1/k²是相同輸出尺寸、忽略bias的直接運算比例。只有O很大才近似1/k²；k=1時額外depthwise會增加這個式子的成本。
10. Low-rank省權重的精確條件K<MN/(M+N)。原圖只寫K<M,N，正文補1024²的門檻512，以及K768反而為150%的例子。
11. 線性depthwise+pointwise的合成kernel W[o,i,u,v]=P[o,i]D[i,u,v]；固定i的out×spatial切片rank≤1。層間有ReLU時按非線性block分析。
12. SVD的尾和是矩陣Frobenius誤差，任務輸入方向另用e1/e2展示；選秩後接任務資料與微調。
13. Slimmable使用已共同訓練的寬度；每個寬度有各自BN統計及affine參數，同批各寬度梯度累積後更新。
14. Early-exit的C_l是累積成本，6M已包含前段與早期頭。10筆教學資料完整列出，以門檻掃描品質/平均量/最大量。
15. MAC、純權重、activation與延遲分別定義；6ms部分快2倍加4ms固定部分，整體10→7ms、1.43倍。

## 補查第一手來源與實際閱讀範圍

- Distillation 2015：https://www.cs.toronto.edu/~hinton/absps/distillation.pdf ，摘要、第1–2節與第3節MNIST相關段落；Eq1–4及移除digit 3。
- BinaryConnect：https://papers.nips.cc/paper/5647-binaryconnect-training-deep-neural-networks-with-binary-weights-during-propagations.pdf ，摘要、第2.1–2.6節、Algorithm1、第3節及Table2；確定測試格式。
- MobileNet：https://arxiv.org/html/1704.04861v1 ，摘要、第3.1–3.4節與資源表；卷積分解、BN/ReLU、width與resolution縮放。
- Slimmable：https://arxiv.org/pdf/1812.08928 ，摘要、第1節、第3.1–3.3節及Algorithm1；共同訓練與S-BN。
- Lottery Ticket：https://arxiv.org/html/1803.03635v5 ，摘要、第1節；原始初始化、mask、重設與隨機重設比較。
- 未把上述補充論文標記成全文閱讀；沒有新增本機PDF。

## 可執行驗證與結果

python experiments/compression_examples.py
- Process 27d5ab857d4c475db13c73e0daf7108c，exit_code=0。
- 完整輸入與結果：experiments/output/compression/verified-examples.json。
- T=1、2、10、100的T²KL梯度皆與有限差分比較；T=2最大誤差4.15e-11。
- 混合真實標籤/軟目標梯度、Huffman最優長度、兩段卷積與合成dense卷積、三門檻選樣本皆有實際計算及斷言。
- 指定數字由 math_lessons 獨立手算通過，完整紀錄 sources/notes/math-cross-compression-20261110.md。

python .qa/validate-compression.py
- 最後修訂後重跑 process f4597701289e41bdb5509d1017836980，exit_code=0。
- .qa/compression-validation-20261110.json：19節、6題、19圖，199個公式片段在HTML解析後完整保留；無控制字元/raw<，圖片放大、本機檔與站內路由皆有效。

python .qa/validate-compression-render.py
- 最後修訂後 process 141c6b8a19ce44aaade09ab09fa31d63，exit_code=0。
- .qa/compression-final-render-check-20261110.json：以 vendored KaTeX 實際渲染 199 式，19 圖、62 個本機引用，HTML 公式完整保留，issues=[]。
- 最後正文 SHA 為 ff9cca513352a5392dacacd8918e1ffdb60e114e6d0d6ea0ff04ce161c8c0aa1。

## 交叉覆核

- math_lessons 全文 19 節、6 題所有選項與解析、178 行實驗、16 張採用原幀與 3 張 PDF 圖逐張原尺寸核對通過。紀錄 sources/notes/math-cross-compression-20261110.md，SHA bba66240c74eb7f3c69ae8ccc5d8b8e125494b99ae67400064bf19dc429bc18f。
- math 提議把高溫「損失極限」明確寫為蒸餾項 lim(T→∞) T² KL(q^(T)∥p^(T))，並標明 z/t 為學生／教師 logits，避免與上方含 hard-label CE 及 α 的混合目標混讀。已修改並由 math 重讀；其他數值、圖說與題目維持原版。
- official_catalog 的 .qa/hw2-compression-reference-math-audit.json 對初稿 199 式實際 KaTeX、HTML 與引用稽核全通過。最後 KL 修訂另以 .qa/compression-final-render-check-20261110.json 重新實際渲染通過。
- root 已完整閱讀 19 節初稿，並在最後版實際頁面確認 199 式、19 圖、400 CSS px 手機版，無溢出及 KaTeX 錯誤。
- sources/production/author-compression-20261110.json 將 xrlbLPaq_Og 收為 complete、reviewed=true、remaining=[]；來源完整閱讀、採用圖、數值與交叉覆核均完成。
