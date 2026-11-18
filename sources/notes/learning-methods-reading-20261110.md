# 半監督與終身學習：閱讀、製作與驗證紀錄

日期：2026-11-10
作者：learning_methods

## 完整閱讀來源

| 來源 | 保存位置 | 實際閱讀範圍 |
|---|---|---|
| ML Lecture 12: Semi-supervised，2016 | sources/transcripts/fX_guE7JNnY.zh-TW.json；同名.vtt | 1,255段全部；00:02.98–59:59.20。分0–419、420–839、840–1254讀完。 |
| Semi-supervised原始投影片 | sources/pdf/ml2020-semi-v3.pdf；sources/text/ml2020-semi-v3.json | 31頁全文。 |
| 機器學習2021，終身學習（二） | sources/transcripts/Y9Jay_vxOsM.zh-TW.json；同名.vtt | 987段全部；00:03.81–36:38.24。分0–339、340–679、680–986讀完。 |
| Life Long Learning原始投影片 | sources/pdf/ml2021-life-v2.pdf；sources/text/ml2021-life-v2.json | 34頁全文；評測矩陣在15–16頁。 |
| Three scenarios for continual learning，2019 | https://arxiv.org/html/1904.07734v1 | 摘要及第2、2.1、2.2、2.3節；使用第2節三種設定與2.2節測試條件例子。 |

原影片：
- https://www.youtube.com/watch?v=fX_guE7JNnY
- https://www.youtube.com/watch?v=Y9Jay_vxOsM

原PDF：
- https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/semi%20(v3).pdf
- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/life_v2.pdf

兩支影片皆有完整作者繁中字幕，本批未使用ASR。字幕、影片與PDF來源取得資訊另見learning-methods-acquisition.json。

## 成品範圍

| 講義 | 節數 | 原幀 | 題數 |
|---|---:|---:|---:|
| semi-supervised | 9 | 8 | 5 |
| pseudo-labeling | 8 | 7 | 5 |
| graph-label-propagation | 10 | 13 | 6 |
| continual-learning-mechanisms | 11 | 12 | 6 |

fX_guE7JNnY用三篇涵蓋影片全部機制與例子。Y9Jay_vxOsM用一篇涵蓋影片全部機制與例子。life_v2.pdf前16頁的介紹與評測有獨立來源標示；本批未把另一支終身學習（一）影片rWF9sg5w6Zk列為完整閱讀。

## 原圖檢視

使用現有scripts/extract_keyframes.py，依公式展開、圖狀態改變與機制切換取45張候選原幀；候選清單存sources/frames/。先檢視完整接觸表，再逐張以原1280×960影像檢視正文引用的40張。保留的每張圖都有直接對應的教學用途，未生成替代投影片或虛構結果圖。

- fX_guE7JNnY候選：98,224,375,523,589,700,800,1026,1092,1128,1207,1411,1519,1755,1797,1955,2147,2247,2419,2479,2609,2718,2795,2893,2957,2985,3195,3355,3437,3507,3583秒。
- fX_guE7JNnY正文：98,375,523,589,700,800,1026,1128,1207,1411,1519,1755,1797,1955,2147,2247,2419,2479,2609,2718,2795,2893,2957,2985,3195,3355,3507,3583秒。
- Y9Jay_vxOsM候選：205,285,325,530,665,820,911,1148,1452,1658,1783,1925,2055,2177秒。
- Y9Jay_vxOsM正文：205,285,530,665,911,1148,1452,1658,1783,1925,2055,2177秒。

圖片主連結指向本機原圖，供放大閱讀；圖說另附原片時間碼。候選但未用的影格只有接觸表檢視紀錄。

## 核對後採用的數學與條件

1. EM均值：原片800秒、原PDF第9頁把「有標註平均」與「未標註加權平均」直接相加。正文改為合併分子，除以有標註數量加責任值總和；圖旁明示差異並附算例。
2. 圖平滑能量：原片3195秒以每條無向邊只計一次又乘1/2得到0.5；下一頁對稱W的yᵀLy對應1。正文統一S=1/2Σ_i,j w_ij(y_i−y_j)²=Σ_i<j w_ij(y_i−y_j)²=yᵀLy，兩組標籤能量為1及6；圖旁保留原教材0.5、3的計數約定。
3. Soft target的零梯度：限於同一模型、同一輸入、相同參數，且把目前輸出固定為target的設定；cross entropy對logit梯度p−q=0。另一模型、過去快照、不同輸入擾動的目標可與目前輸出不同。回歸取自己當前固定預測作target也以相同條件解釋。
4. 熵正規化使用集中程度作訓練訊號。各類選入數量、人工驗證集與類別覆蓋用來判斷偽標籤品質；未把高信心直接寫成真實正確率。
5. 平滑性與高密度路徑明列為資料假設。建圖跨類強邊與沒有任何已標註點的連通分量各有具體判斷方式。
6. RBF採相似度w_ij=exp(−γ||x_i−x_j||²)，距離愈遠權重愈低。原圖d標記與講者口語RBM已按實際Gaussian RBF機制處理。
7. Self-training原片1207秒末行寫加入unlabelled dataset；正文與圖說寫帶偽標籤的資料加入下一輪訓練集。
8. EM目標為最大化觀測對數似然。精確E/M step單調不下降；寫局部解，不沿用口語local minimum。
9. GEM沿用原圖「負梯度」符號：g=-∇L_new、gᵇ=-∇L_old，步進θ+ηg′；一階舊損失變化約−ηgᵇ·g′，故要求內積非負。實際步長效果可用更新後舊損失判斷。
10. b_i=0表示不加位移限制；舊能力是否下降取決於更新後落在哪個舊損失區。b_i很大時，新任務需要的位移會被壓縮。兩種極端均以具體地形與數字解釋。
11. b_i由舊知識估計並固定；若把非負b_i自由放進同一個新任務目標一起最小化，對b_i偏導非負，會把保護力降至零。
12. 共用變異數M-step沿用舊responsibilities、用新均值計算加權平方差，再除以總資料筆數N。四點首輪貢獻0.591271、0.591271、1.377719、1.377719，合計3.937979，除4得0.984495。
13. 固定q的交叉熵與entropy在p=q=(0.7,0.3)時數值都為0.610864，但前者只對預測分布微分、梯度0；entropy的p權重與log(p)一起微分，logit梯度為約(-0.177933,0.177933)。程式加入兩者有限差分核對。
14. 任務順序的90%→80%、乾淨97%、雜訊62%→90%保留為該影片的數字資料實驗；正文提供換資料時的兩種順序比較方式。
15. BWT/FWT以同一測試集與明確R_i,j索引計算；百分率差寫成百分點。

## 可重算範例

執行：`python experiments/learning_methods_examples.py`
輸出：experiments/output/learning-methods/verified-examples.json

實際執行exit_code=0：
- EM：初始觀測log likelihood=-8.844408202261807，第一輪-6.914257585418756；程式檢查後續不下降。第一輪均值0.76894142137、3.23105857863，變異數0.98449477598。
- 固定soft target梯度[0,0]；hard target梯度[-0.3,0.3]。
- 二分類熵：p=0.5為0.693147，p=0.7為0.610864，p=0.99為0.056002。
- 圖：D=(5,3,5,1)，能量1與6；固定端點後解y2=13/14、y3=11/14，最小能量11/14。逐邊、雙重加總、yᵀLy三種計算相符。
- 選擇性保護b=(0.1,10)：θ=(1.8181818,0.1818182)，old loss=0.661157、new loss=3.338843。
- GEM：g=(-2,1)、gᵇ=(1,0)投影為(0,1)；步長0.1下，原方向old loss由0.5增為0.72，投影方向保持0.5。
- 三任務例：final accuracy=81.6667%，BWT=-9.5個百分點，FWT=15個百分點。

結構驗證：`python .qa/validate-learning-methods.py`。檢查4份JSON、40張圖實際存在、題目答案索引、站內lesson IDs、公式delimiters、控制字元、HTML解析後公式完整保留與圖片放大/原片連結分工。初次驗證全部通過，後續結果保存.qa/learning-methods-validation-20261110.json。

## 跨作者校閱

root已覆核四篇全文。graph的邊權重、Laplacian、兩種能量、線性方程與harmonic解一致；continual的參數保護表、GEM負梯度、投影、8 GB估算、三種設定與BWT/FWT一致；semi已補共用變異數更新與代入；pseudo已補固定target交叉熵和entropy梯度銜接。原圖放大連結、LaTeX跳脫及keywords已修正。兩支影片在本批production記為complete、reviewed=true、remaining=[]。

本作者交叉審查root的model-editing、model-merging，以及math_lessons的pca、matrix-factorization、svd-low-rank。SVD完成9節全文、6題與13張採用原幀核對；AAᵀ左右方向對照已由作者補齊並複查。完整發現與修正追蹤保存.qa/learning-methods-peer-review-20261110.json；未修改其他作者正文。

## 整合後修正

圖能量式在HTML中的小於號已改成 `\\sum_{i&lt;j}`；四篇數學區塊已逐一掃描，無其他裸 `<`。結構驗證新增HTML解析前後公式片段對照，避免公式被當成標籤吞掉。
