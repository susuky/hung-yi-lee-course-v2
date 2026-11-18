# 英文 Self-attention 兩講：來源閱讀與增補紀錄

作者：english_deep_learning  
本輪前綴：20261114  
目標講義：attention-basics、attention-applications  
交付：sources/notes/20261114-attention-english2021-additions.json

## 已讀來源

| 來源 | 原片長度 | 作者字幕 | 已讀範圍 |
| --- | --- | --- | --- |
| [Lecture 10: Self-attention (1/2)](https://www.youtube.com/watch?v=0djMUi2-uV4) | 1805.792653 秒，約 30:06 | 746 段 en-US，第一段從 0 秒開始，末段到 1805.8 秒 | 全部 746 段 |
| [Lecture 11: Self-attention (2/2)](https://www.youtube.com/watch?v=zeCDPYZli0k) | 2635.186213 秒，約 43:55 | 1167 段 en-US，第一段從 0 秒開始，末段到 2635.28 秒 | 全部 1167 段 |
| [官方 self_v7.pdf](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/self_v7.pdf) | 43 頁 | sources/text/ml2021-self-v7.json | 全部 43 頁文字 |

原片與字幕保存在 sources/video/、sources/transcripts/，未改動原片。字幕末段時間超出容器長度約 0.007 秒與 0.094 秒；全片內容由作者字幕覆蓋。作者字幕完整，不需要另啟 STT。

本輪完整讀過現有 attention-basics 的 37 節與 42 題；attention-applications 的 28 節正文也已讀完。英文兩片使用同一份 2021 課堂投影片，既有講義已把大部分主題用中文原片與數值訓練講完整。本輪補充 6 節、14 題，把英文講到的變長輸入、替換權重函數、讀取方向接成可手算例子。

## 第一講完整內容對照

時間是原片秒數；邊界依字幕語意切分，前後銜接處可能相差一兩秒。

| 時間 | 內容 | 講義對照 |
| --- | --- | --- |
| 0–107 | 單一向量改成長度可變的向量集合 | basics/input-units、新增 length-parameters-en2021 |
| 108–213 | One-hot、word embedding；相同維度的詞向量 | basics/input-units |
| 214–328 | 25 ms 視窗、10 ms 間隔、聲音特徵 | applications/speech-frames、audio-example |
| 329–443 | 社群與分子：每個節點是一個向量 | applications/vectors、graph |
| 444–814 | 每位置標籤、整段標籤、模型決定長度三種輸出 | applications/output-shapes、新增 pooling-counts-en2021 |
| 815–1062 | 固定視窗的全連接層；作業2前後各5幀、共11幀 | basics/context、whole-operation、新增 length-parameters-en2021 |
| 1063–1193 | Attention 交換資訊、逐位置 FC 處理、交替堆疊 | basics/whole-operation、stack-block |
| 1194–1255 | Transformer 與 self-attention 的課程入口 | basics/stack-block，既有 Transformer 篇 |
| 1256–1385 | 每個輸出考慮全部輸入，分數由資料與參數形成 | basics/qkv、scores |
| 1386–1483 | Dot-product 與 additive 打分 | basics/score-functions |
| 1484–1643 | 第一個 Query 與所有 Key 配對，包含自己的 Key | basics/qkv、新增 directed-read-en2021 |
| 1644–1723 | Softmax；老師提及也能改用 ReLU 等函數 | 新增 weighting-alternatives-en2021、normalization-probes-en2021 |
| 1724–1805.79 | Value 投影與加權和，形成第一個輸出 | basics/values、numbers、新增 directed-read-en2021 |

### 第一講文字與圖的核對

- Additive 段字幕用到 concatenate 的口語說法；投影片實際畫的是兩個投影相加，經 tanh，再經線性權重。既有 score-functions 已明確寫出 Ux + Vx 的公式。本輪沿用圖與公式，不把字幕措辭擴張成另一個不明算法。
- 課堂提到用 ReLU 替換 Softmax。本輪以固定分數與 Value 展示數值差異；第三種「ReLU 後除以總和」是本輪加上的對照運算。
- 10 ms 的間隔對應約每秒100個位置。現有音訊例子以不補邊界的一秒訊號算98個完整視窗，保留該精確條件。

## 第二講完整內容對照

| 時間 | 內容 | 講義對照 |
| --- | --- | --- |
| 0–160 | 換第二個 Query，讀同一組 Key／Value；各輸出可平行算 | basics/parallel-positions、新增 directed-read-en2021 |
| 162–340 | 以輸入矩陣 I 產生 Q、K、V | basics/projection-matrix、新增 length-parameters-en2021 |
| 342–590 | KᵀQ、每欄 Softmax、A′ | basics/matrix-axes |
| 591–830 | O＝VA′；Wq/Wk/Wv 是可學參數 | basics/matrix-output、新增 length-parameters-en2021 |
| 830–1075 | 兩個 head，同 head 內配對，串接後乘 Wo | basics/heads、head-numbers |
| 1076–1407 | 位置向量；手製、可學、RNN、FLOATER 的課堂比較 | basics/same-words、permutation，既有 position-encoding 篇 |
| 1409–1590 | NLP／BERT；長語音的 L² 成本、局部範圍 | applications/local-attention、local-code、新增 length-parameters-en2021 |
| 1591–1676 | 5×10 RGB 圖片當50個3維向量、SAGAN與DETR | applications/pixels、vision-models |
| 1677–1851 | CNN感受範圍；用多頭與相對位置構造卷積 | applications/convolution、convolution-boundaries |
| 1851–2003 | ViT資料量圖與結構偏好 | applications/vit-data |
| 2003–2023 | 提及 Conformer 與作業4結合卷積／attention | applications/vision-models、convolution 的組合概念；作業細節沿官方課程頁 |
| 2024–2186 | RNN狀態、單向記憶與各位置輸出 | applications/recurrent |
| 2186–2248 | 雙向RNN與遠端資訊路徑 | applications/recurrent |
| 2249–2311 | RNN狀態依賴與已知完整輸入的attention平行計算 | applications/recurrent |
| 2312–2355 | Transformers are RNNs、舊課RNN影片延伸 | 來源索引保留；正文沿既有 recurrent 進一步連到生成篇 |
| 2357–2535 | 圖的邊作為可見關係；一類graph attention；助教GNN延伸 | applications/graph、graph-two-hops、graph-learning，新 directed-graph-en2021 |
| 2537–2635.19 | Long Range Arena、Efficient Transformers Survey與速度／任務分數 | applications/efficiency |

### 第二講文字與圖的核對

- 572–590 秒左右作者口述更正 A 的符號，指向 A′。本輪使用 A′ 表示原片正規化後的矩陣。
- 原片每個 token 佔一欄，分數是 KᵀQ，每欄對應一個 Query；本篇程式每個 token 佔一列，分數是 QKᵀ，每列對應一個 Query。新增圖說明確標出兩種排法。
- 圖的「0」按原課意義是不可見來源的最終權重。現有正文以 Softmax 前的負無限大遮罩實作；本輪沿用可見格子的定義。
- CNN關係論文的構造條件與ViT比較圖的資料、評估設定已在既有正文寫明。本輪不重複新增一份相同的實驗解讀。
- 英文片的影片說明連到中文 TNO3gmU2I3o；本輪保留原始 metadata 的該網址。既有講義的中文下集來源是 gmsMY5kc-zw，沒有修改任何既有來源 ID。

## 原片關鍵幀：29張均逐張看過原尺寸

所有候選都是 ffmpeg 直接擷取原片，960×720，WebP；沒有上採樣或重畫。以內容狀態選時間，沒有等距取樣。頁面採用8張，其他清楚的幀保留作來源對照。未採用的4張是過場、圖仍在逐步出現，或相同圖的重複畫面。

### 0djMUi2-uV4：13張

檔名規則：assets/frames/0djMUi2-uV4/frame-SSSSSS.webp。

| 秒數 | 實看內容 | 用途 |
| --- | --- | --- |
| 65 | 單一向量與可變個數的向量集合 | 新增 length-parameters-en2021 正文 |
| 90 | 只有「this is a cat」與標題，向量內容未出現 | 不採用 |
| 180 | One-hot與embedding完整圖 | 對照 input-units |
| 310 | 25 ms窗、10 ms步幅、16 kHz的400點 | 對照 speech-frames |
| 430 | 分子節點與原子one-hot | 對照 vectors／graph |
| 650 | 每位置與整段標籤兩種輸出 | 保留中間狀態；完整三種形式採800秒 |
| 800 | 三種輸出形式完整，框選逐位置任務 | 新增 pooling-counts-en2021 正文 |
| 970 | 固定視窗FC與兩個saw | 對照 context／whole-operation |
| 1165 | Attention與逐位置FC交替兩層 | 對照 stack-block |
| 1468 | Dot product與additive相加/tanh/線性 | 對照 score-functions |
| 1610 | q1先和k2、k3、k4配對 | 推導中間狀態；含自身Key的完整圖採1690／1785秒 |
| 1690 | 四個分數經Softmax，含q1與k1 | 新增 weighting-alternatives-en2021 正文 |
| 1785 | 四組Value加權形成b1 | 新增 directed-read-en2021 正文 |

### zeCDPYZli0k：16張

檔名規則：assets/frames/zeCDPYZli0k/frame-SSSSSS.webp。

| 秒數 | 實看內容 | 用途 |
| --- | --- | --- |
| 130 | q2讀同組Keys/Values形成b2 | 新增 directed-read-en2021 正文 |
| 315 | Q、K、V三組投影的矩陣排列 | 對照 projection-matrix |
| 540 | KᵀQ矩陣及Softmax後A′ | 對照 matrix-axes |
| 745 | 僅Q、K、V已出現，下半推導尚空白 | 不採用，改用810秒 |
| 810 | 完整QKV、A、A′、O與可學參數紅框 | 新增 length-parameters-en2021 正文 |
| 1040 | 正在畫第二head，串接尚未出現 | 不採用，改用1070秒 |
| 1070 | 兩個head輸出串接並乘Wo | 對照 heads／head-numbers |
| 1305 | 位置向量加輸入與波形矩陣 | 對照 same-words／position-encoding |
| 1540 | L×L成本及truncated attention | 新增 length-parameters-en2021 正文 |
| 1650 | 5×10×3 RGB與每像素向量 | 對照 pixels |
| 1815 | 多頭與卷積構造圖 | 對照 convolution |
| 1975 | ViT與BiT在JFT資料量下的5-shot圖 | 對照 vit-data |
| 2009 | 與1975秒同一比較圖，僅雷射筆位置不同 | 不採用 |
| 2285 | RNN遠端狀態路徑與attention平行圖 | 對照 recurrent |
| 2446 | 無向邊映射到注意力表，1與5/6/8 | 新增 directed-graph-en2021 正文 |
| 2605 | LRA速度／分數圖與efficient transformer分類 | 對照 efficiency |

## 新增例子的條件與實跑結果

程式：experiments/20261114-attention-english-examples.py  
結果：experiments/output/20261114-attention-english/results.json  
指令：python experiments/20261114-attention-english-examples.py  
執行成功，exit code 0；Python標準函式庫。

- n＝4／8，d＝4、dk＝2、dv＝3、dout＝4，無bias。投影參數皆40；分數16／64格；四個計算步驟240／640次。
- 定向讀取：q1=(1,0)、q2=(0,1)、k1=(0,√2)、k2=(2√2,0)，縮放後S=[[0,2],[1,0]]。權重約[[0.119203,0.880797],[0.731059,0.268941]]；Value 10、20的輸出18.807971、12.689414。
- 對稱分數[[1,0],[0,2]]逐列Softmax後，A12≈0.268941、A21≈0.119203。分母依Query而變。
- s=(2,0,−1)、v=(2,8,−4)，Softmax／ReLU／正規化ReLU輸出2.433111／4／2。
- 全部分數加3：2.433111／26／2.6；整組複製：2.433111／8／2。
- 全負分數的ReLU總和為0，正規化公式的商未定義，結果以null保留；程式沒有加入其他運算。
- 所有元素為3，Q=K=V=X，一維、全域、沒有位置向量。n＝2／4／8，各位置與平均皆3，加總6／12／24。
- 一維X=(1,3)平均2.878324，全部複製平均相同，只多加一個3後平均2.956097。
- 有向邊j→i定義為資訊從j流入i。1→2→3且保留自己，零可見logit、V=(2,4,8)，輸出(2,3,6)。反向邊重新逐列正規化，輸出(3,6,8)。

這些是為本輪解說設計的確定性例子。新段落的數字均出自同一份實跑結果。

## 寫作與呈現

已套用 video-to-illustrated-lesson、im-human、direct-answer-no-preemptive-defense。modern-web-guidance搜尋並完整讀取 html、accessibility、responsive-table 三份指南；本輪新增HTML使用：

- figure／figcaption，圖可點開原尺寸；8張圖都有960×720、lazy loading與描述內容的alt。
- 表格以table-scroll容器包住，容器有tabindex與region名稱；欄標題scope=col，列標題scope=row。
- 程式碼為pre/code，可用鍵盤聚焦與捲動。
- 公式使用現有KaTeX分隔符，沿用全篇的一列一個Query約定。
- 新段落從具體輸入開始，附手算與自測解答。

## 交付狀態

6個新增section、14題與3個來源條目已寫成獨立additions；8張原片圖已嵌入新增段落，29張候選均實看。正式講義、manifest、build與UI未修改。production維持in_progress，接續互審與父代理整合後的頁面檢查。
