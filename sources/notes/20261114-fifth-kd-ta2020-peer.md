# 2020 知識蒸餾助教課：獨立互審

- 日期：2026-11-14
- 審閱：`final_links_images`
- 作者：`fifth_kd_resume`
- 結論：**通過，可由 root 整合正式講義。**
- 草稿：`sources/notes/20261114-fifth-kd-ta2020.lesson.json`
- 範圍：45 節正文、48 題、29 張原片幀、7 張實算圖、原始來源、18 格 Notebook 與實驗程式。

## 本次完成的獨立核對

全文讀過 134 段完整 medium ASR（2.29–4071.66 秒）與 2848–2885 秒的 19 段重核字幕，對照完整 67:52.55 原片的課程順序。官方 `ta2020-model-compression.json` 中第 1–46 號的全部 KD 非空頁，以及 `ta2020-kd-mutual.json` 全部 41 個非空頁均已讀取。

另全文核對下列原始論文頁面，頁碼依本地 PDF：

| 原論文 | 已讀頁面 | 本篇核對點 |
| --- | --- | --- |
| Label Refinery | 3–5 | crop-level 目標、C0 原標籤、後續固定前代 KL |
| Deep Mutual Learning | 3–4、7–8 | KL 方向、交替更新、cohort、Gaussian 擾動與 entropy |
| Born-Again Neural Networks | 2–4 | Step 0 標籤訓練、新種子、逐代傳遞與 ensemble |
| Teacher Assistant KD | 1、3 | 固定兩層學生、4/6/8/10 層教師與中間 TA |
| FitNets | 3–4 | hint/guided、regressor、兩階段訓練 |
| Attention Transfer | 3–5 | activation map、通道彙整、L2 正規化與原式 norm |
| Relational KD | 3–4 | 各自平均距離、Huber、三點 cosine、target layer |
| Similarity-Preserving KD | 3–4 | Gram 後逐列 L2 正規化、1/B² Frobenius loss |

## 數學與題解

以獨立 NumPy／解析式重算 72 項數值，全部通過，最大絕對差 `1.5543122344752192e-15`。執行程序 `1441329e294e407185be88f8f7063c05`，exit 0。

核對範圍含 T=1/2/4 的 softmax、KL 與縮放梯度；裁切後 hard/soft target 梯度；DML 兩步交替更新；反向 KL 的不同梯度；cohort 平均目標；通道交換、FitNet adapter；AT、RKD 與 SP。重點結果如下：

| 算例 | 獨立結果 |
| --- | --- |
| DML 第一個模型更新後 | `[0.6011903769, 0.2976042163, 0.1012054068]` |
| 用新第一個模型更新第二個模型 | `[0.2308319624, 0.4770503907, 0.2921176469]` |
| 平均 individual KL 與 KL of mean 的常數差 | `0.22937004335157285` |
| AT L2 距離／平方距離 | `0.5679046806827257`／`0.3225157263413486` |
| SP 平移後的 MSE | `0.0913311848889461` |
| 32 個樣本的無向 pair／指定頂點 angle | `496`／`14880` |

正文以固定 peer 機率為條件，正確說明平均 KL 與平均目標對學生的梯度相同；沒有把論文對 ensemble entropy 的敘述當成這個固定目標算式的推論。DML 第 2 次更新使用重新算過的第 1 個模型，且 peer target detached。投影片標反的 1.7099／0.2602 依原論文 p.8 校正。

BAN 的第一代由原標籤訓練，後續新初始化模型學前代 soft target；TAKD 與 FitNet 的額外訓練成本有明列。AT 使用 activation，原論文 norm 與平方版分開標示。RKD 各方各自以 batch 距離平均正規化；完整三邊決定內角的說明正確。SP 的 Gram-row normalization 與課堂 cosine 例子各有自己的算式和數字。

48 題的選項、答案與解釋全部核對。包括 6 筆正確樣本差、FitNet 與 Direct KD 的 CE／accuracy 排序、半監督 DML 省略未標記樣本 CE，均與正文及實驗一致。

## Notebook 與真實訓練

讀完整 `experiments/knowledge_distillation_ta_2020.py`，並將既有 CELLS 的第 1–17 格在獨立記憶體狀態重新執行；圖輸出函式改成關閉圖、跳過第 18 格落檔，保存的作者產物維持原內容。

- 程序：`1c5ad5e093994badaebf0c6df274efb3`，exit 0。
- 與 `experiments/output/knowledge-distillation-ta-2020/results.json` 比對 **866 個數值**，最大絕對差 **0**。
- Notebook 18 格程式與目前作者 CELLS 逐格相符。
- execution_count 為 1–18，error outputs 為 0。
- Teacher 90.50%、Labels only 91.1667%、Direct KD 92.1667%、Assistant 92.3333%、TAKD 91.3333%、BAN 91.3333%、DML1 91.1667%、DML2 90.8333%、FitNet 92.00%，均重現。
- 教師 747、助教 75、預設學生 39 個參數；FitNet adapter 168 個參數、先 80 步 hint 再 120 步分類；BAN ensemble 78 個部署參數，皆與程式一致。

## 本輪發現與已完成修正

原稿最後邀請把學生寬度從 6 改成 3，但多處模型與 adapter 尺寸、圖題仍寫死。作者依互審意見完成修正：

1. 第 12 格以 `STUDENT_WIDTH` 統一 Labels、Direct、TAKD、BAN、DML、FitNet。
2. adapter 改由 `STUDENT_WIDTH` 與 `teacher.head.in_features` 建立，metadata 與參數圖題從實值產生。
3. 右圖標題與結果表 caption 改成固定資料、不同訓練路徑，準確反映 BAN／DML2 的不同種子。
4. 預設完整 18 格重跑通過；另 width=3 的第 12–17 格實跑成功，各學生 21 個參數、adapter 3→24 為 96 個參數。已讀 `sources/notes/20261114-fifth-kd-ta2020-peer-followup.json`，fresh-read 程式確認設定連動，並原尺寸檢視變參圖。

## 圖面與公式

以下 29 張原幀已逐張原尺寸檢視（秒）：

`230, 390, 690, 750, 940, 1050, 1158, 1380, 1460, 1530, 1620, 1770, 1900, 2080, 2250, 2410, 2475, 2540, 2988, 3020, 3100, 3270, 3380, 3530, 3670, 3770, 3870, 3980, 4040`。

7 張正式實算圖及 width=3 的隔離圖也已原尺寸檢視，圖面清楚、數值與內容相符。圖說已處理原片 690 秒蒸餾箭頭、BAN 初代、AT 用字與 SP cosine 示意的差異。

既有 KaTeX helper 核對 30 個公式，0 errors（程序 `5d800075fb9347b58903700822bffc8a`）。正式整合及桌機／手機呈現由 root 接續。
