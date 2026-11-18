# Domain Adaptation：2026-11-10 閱讀與製作紀錄

## 主來源與範圍

- Lesson：content/lessons/domain-adaptation.json。延伸原有6節為15節，保留source/target、資料可用性、對抗梯度、邊界及generalization的正確內容，換入16張真正原片幀，補6題附解析。
- 官方2021課程頁：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php 。課表中的中文概述影片 Mnk_oUrgppM；English 8AKqH6V9kjE、2020助教兩段 gvfLq4sPW4k / -DQBMAULXX8、HW11說明影片不列入本次逐片完成。
- Mnk_oUrgppM，片長2072秒（34:32）；creator zh-TW字幕913段，1.86–2070.69秒。完整讀過0–309、310–619、620–912三批，三批輸出皆未截斷，分別約18,912、18,474、17,826 bytes。
- 字幕來源是作者繁中字幕。下載metadata亦列automatic zh-TW可用，本次未使用automatic字幕或ASR。
- 原媒體：sources/video/Mnk_oUrgppM.mp4。
- 字幕：sources/transcripts/Mnk_oUrgppM.zh-TW.json 與 .vtt。
- Acquisition：sources/notes/domain-adaptation-acquisition-20261110.json。
- 官方PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/da_v6.pdf 。沿用 sources/pdf/ml2021-da-v6.pdf；sources/text/ml2021-da-v6.json 的16頁全文已讀。沒有新增PDF。

## 全片內容與正文對照

| 原片範圍（秒） | 內容 | 正文 |
|---|---|---|
| 0–245 | 開場、黑白99.5%與彩色57.5%、domain shift | shift |
| 246–343 | 輸入外觀、類別比例、條件標記規則 | shift |
| 344–506 | target少量標籤、微調、參數或函數限制 | available |
| 507–656 | 大量無標籤target、共享F留下形狀資訊 | available、features |
| 657–837 | F/C分割、feature map、紅藍來源分布 | features |
| 838–1012 | domain分類、對抗、常數零表示的問題 | signals、collapse |
| 1013–1138 | 三組參數各自的loss與更新 | objective |
| 1139–1232 | 把domain答案全部弄反的課堂問題 | flipped-domain、measurement |
| 1233–1357 | 四組benchmark；domain classifier與k-means的問答 | lecture-results、signals |
| 1358–1616 | 決策邊界、群集、entropy、DIRT-T/MCD | boundary、semantic-correspondence |
| 1617–1718 | closed/partial/open/universal集合關係 | label-sets |
| 1719–1870 | CNN攤平、表示、λ取捨的課堂問答 | features、collapse |
| 1871–1926 | little unlabeled與test-time training | test-time |
| 1927–2053 | multi-/single-source generalization | generalization |
| 2054–2070.69 | target資訊軸收束 | run-and-evaluate |

正文補充的自製算例均以「假設」「例如」「教學算例」明確給定輸入。未把這些數字寫成原研究實驗結果。

## 原片幀

抽幀程式：scripts/extract_keyframes.py（沿用既有流程），原始20候選：
125, 280, 335, 446, 533, 646, 823, 873, 1006, 1130, 1209, 1298, 1430, 1525, 1580, 1698, 1918, 2000, 2044, 2060。

- 20候選在3張contact sheets完整檢視。
- 正文16幀另以1280×960原尺寸逐張檢視：
125, 335, 446, 533, 646, 823, 873, 1006, 1130, 1298, 1525, 1580, 1698, 1918, 2044, 2060。
- 280只顯示部分shift；335保留三種完整差異。
- 1209與1130是同一組三分支公式，正文採公式完整且清楚的1130。
- 1430邊界示意由1525完整左右比較取代。
- 2000只有multi-source，2044保留multi/single-source上下對照。
- 抽幀process f539ce04b4594146ab8dbb7e90a8c77a，觀察exit_code=0，輸出frames=20。
- Manifest：sources/frames/Mnk_oUrgppM.json。
- Contact sheets：.qa/contact-sheets/Mnk_oUrgppM-1.jpg、-2.jpg、-3.jpg。
- 每張圖的a.href指向本機原圖便於放大，figcaption另附原片MM:SS連結；所有alt、caption逐一對原幀核對。

## 原教材與補充推導的精確處理

1. 第三組benchmark的百分比：
   原片21:38列source-only=.5919、proposed=.7107、train-on-target=.9951，括號印29.3%。
   依同表的「補回參考差距」公式：
   (.7107-.5919)/(.9951-.5919)=.2946428571428572，即29.4642857%。
   正文採約29.5%，圖說保留原圖29.3%並直接指出重算值。
   第一組(.8149-.5749)/(.9891-.5749)=57.9430%；absolute gain為24.00個百分點。
   講義採影片表中四組原始accuracy；現行PMLR2015 PDF與JMLR2016 PDF對應影像表格的數字版本不同，沒有把兩者混用。
2. 「提高domain loss」：
   區分當下固定的D與重新訓練後的D。用σ(4z)→特徵對調→σ(−4z)手算loss與accuracy，完整回答課堂提問。
3. 「全部變成zero」：
   給定十類等量source與兩域等量，最優常數預測的分類CE為log10、domain CE為log2。正文保留分類loss對塌縮施壓與λ的觀察方式，沒有把成功訓練當成無條件保證。
4. CNN flatten：
   說明攤平只重新排列數值，空間使用方式由模型結構與後續運算決定；沒有把flatten本身寫成丟掉資訊。
5. Entropy與邊界：
   機率的集中與幾何距離分別定義。自製σ(wx)例子w=1→4，entropy降低但x=1到x=0邊界距離維持1。群集假設在正文先給出適用條件。
6. 類別對應：
   source/target同樣的±1點雲，target標籤相同或互換，來源辨識與預測熵完全相同；任務準確率卻是100%或0%。真實target標籤只在教學評測欄出現。
7. Label prior：
   source A/B=8/2、target=2/8時，表示保留完美類別仍可讓domain accuracy=80%。說明按類別條件與權重處理的必要性。
8. Open-set圖：
   原片把Busto2017與Saito2018兩種集合關係並列。正文保留兩種具體關係，沒有把所有open-set都寫成source是target子集。
9. TTT：
   旋轉任務、預先joint training、測試時固定heads更新共享F、standard每筆reset、online沿用上一筆，均補查原論文第2節。
10. 評估：
    無標籤target的來源標籤可用於probe；target類別答案留作最終評測。若用target標籤挑超參數，正文要求記錄此設定。Train on target是有標籤對照，沒有稱作所有方法的數學上限。

## 補查第一手文獻

- Ganin & Lempitsky 2015：https://proceedings.mlr.press/v37/ganin15.html 、PDF /ganin15.pdf。
  已讀摘要、第3節與第4節影像實驗相關段落（PDF pages0–7顯示範圍）；使用第3節的三分支與GRL核對。
- Ganin et al. 2016：https://jmlr.org/papers/v17/15-239.html 、PDF https://jmlr.org/papers/volume17/15-239/15-239.pdf。
  已讀摘要、第3.1–3.3、第4.1及影像表格相關段落；proxy A-distance依第3.2節，probe train/held-out依正文說明。未標記整篇35頁讀完。
- MCD：https://arxiv.org/abs/1712.02560 ，HTML v4第3.1–3.3節與摘要。正文只補兩個分類器的差異與三段更新目標。
- DIRT-T：https://arxiv.org/abs/1802.08735 ，摘要已讀。正文只補VADA初始化、群集假設與DIRT-T接續關係。
- Universal DA：https://openaccess.thecvf.com/content_CVPR_2019/html/You_Universal_Domain_Adaptation_CVPR_2019_paper.html ，官方搜尋取得摘要、作者頁 https://caozhangjie.github.io/publications/UDA19 摘要；PDF直接開啟403。集合圖在原片1698秒逐圖讀取，沒有聲稱論文全文已讀。
- TTT：https://arxiv.org/abs/1909.13231 ，HTML https://arxiv.org/html/1909.13231v3 的摘要、第1–2節及第3節相關設定已讀，重點是2節Eq2/3與standard/online。

## 已實跑的數值

命令：
python experiments/domain_adaptation_examples.py

Process：27ada581e10942268bbd8da7c87b283b，exit_code=0。
輸出：experiments/output/domain-adaptation/verified-examples.json。

- 三個真實scalar network梯度與獨立有限差分誤差小於1e-8。
- 特徵合成gradient教學例 .4，參數1→.96。
- 固定D特徵對調CE4.0181499，重新配合D後CE.0181499。
- 頻數8/2對2/8：probe accuracy.8、CE.5004024235、PAD1.2。
- 兩域同分布：probe accuracy.5、PAD0。
- 同樣點雲換標籤：target accuracy1/0，entropy同為.05600153435。
- Balanced十類塌縮CE2.30258509，balanced域CE.69314718。
- 原片四組accuracy增益及分母完整保存。
- σ(wx)尺度例：w1/4，entropy.582203/.090095，幾何距離均為1。

## 覆核狀態

- 自審完成：全文、數字、16原幀、6題解析、圖點擊放大、站內路由、公式跳脫。
- math_lessons 全文、913 段字幕、16 頁 PDF、16 張原幀與 6 題解析交叉覆核通過；報告 sources/notes/math-cross-domain-adaptation-20261110.md。
- 獨立數值覆算與有限差分：sources/notes/math-cross-domain-numerics-20261110.json；feature gradient −0.2193749441、四組 BCE、PAD、熵與原表百分比皆一致。
- Python HTML/檔案驗證已實跑，process e9f50c1082744c818607caf54ad7ec9c、exit_code=0；報告 .qa/domain-adaptation-validation-20261110.json。15 節、16 原幀、6 題、136 式 HTML 解析後完整保留，無 raw < 或控制字元，圖點擊與所有本機連結存在。
- official_catalog 使用 vendored KaTeX 實際渲染 136 式，全部通過；跨篇引用、公式與來源報告 .qa/batch3-reference-math-audit.json。
- 依 peer review 精簡 collapse、measurement、semantic-correspondence、run-and-evaluate 四處文字；公式、來源、16 張原圖未變。
- 最終正文 SHA-256：455d001852399f1de8c8813d2a21ee5dc633e976b2ebfb3aaa2818f38f77bb38。
- sources/production/author-domain-adaptation-20261110.json：Mnk_oUrgppM status=complete、source_read.complete=true、reviewed=true、remaining=[]。
