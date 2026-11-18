# Text Style Transfer 2020：獨立互審

狀態：通過。83 節正文、83 題與題解、47 格 Notebook 已逐項讀完，來源與圖文可以對上，最後提出的修正已讀回驗收。正式整合可接續進行。

## 閱讀與圖文範圍

- 原片 WROBoprE0js：201 段完整 medium ASR，涵蓋 0.18–5663.18 秒；全片長 5664.014 秒。以轉錄、課件、原片畫面與論文交叉核讀。
- 官方 UnsupervisedNLP(v2)：63 頁 PDF 全文、PPTX 依 slide relationship 對應的 23 頁非空 notes。
- 13 篇不同論文共 137 頁全文，另讀 ScratchGAN 擴充版本第 13–21 頁附錄，共 146 頁。Dai 2019 的 11 頁沿用本批 HW5 已完成的全文閱讀。
- 83 節正文與全部來源連結、83 題的題幹／四個選項／正解／解釋。
- 全部 62 張採用原片關鍵幀與 11 張實算圖，逐張以原尺寸檢視。圖 08、09、10 補色階後再次以原尺寸驗收。
- Notebook 47 格全文、24 個程式格及其保存文字輸出；execution_count 1–24，0 個 error，11 張嵌入圖。

## 獨立數值

8,536 項檢查通過，涵蓋 2,743,043 個數值與 8,272 項精確文字／離散比對，沒有失敗。最大數值差 6.3709937379030634e−6。

另寫 NumPy float64 計算，從八份保存的 state_dict 重建雙向 GRU encoder、GRUCell decoder、dot attention 與輸出投影。沒有 import 作者的模型或重新訓練。完整對照 2,592 筆預測、每階段雙向 144 筆測試句、六份偽資料、保存注意力與 logits。

參數分組重算為 embedding 688、encoder 9,600、decoder 28,032、初始投影 4,160、輸出投影 5,547，合計 48,027。432 個語意的三個集合各 144 個，A-only、B-only 與測試集合相互分開。共同去噪 800 次加兩條分支各 1,200 次，總共 3,200 次實際更新；每條最終模型路徑累積 2,000 次。

另外完成：

- 128×16 詞向量的矩陣平方根、排序關係初始化、CSLS 與 12 輪雙向 Procrustes；四種 noise 共 48 輪歷史逐項核算。
- Gumbel-softmax 與 straight-through 的明列 Jacobian、固定亂數批次梯度；三詞離散期望、解析梯度與有限差分。
- 八種三步二元序列的機率、reward、七個 policy logit 的梯度、baseline、prefix Q 與批次變動。
- 錯字典的可逆排列、ROUGE multiset 計數與 LCS、PER 動態規劃。
- 六框完整音素機率、抽中框 1／4 的 critic 梯度與段內平滑梯度。
- 八框三個非空段的 21 條合法路徑、最佳邊界 [0,2,5,8]、Viterbi 路徑與 log score。

完整數值與方法位於同前綴 peer-numerics.json；獨立程式為 .qa/20261114-twelfth-text-style-transfer-2020-peer-numerics.py。

## 主要來源與實驗條件

Gumbel 的固定 noise／正溫度 argmax 性質、有限溫度連續目標與 straight-through 更新路徑均有明確區分。ScratchGAN 的 FED 使用 Universal Sentence Encoder，逐步 reward 為 2D−1；相鄰 prefix 差值另列為不同目標。

多屬性改寫的 52.75% 是共同 D 的訓練準確率，86.1% 是凍結表示後新分類器的測試準確率。Style Transformer 的 conditional／multi-class 介面、self／cycle／style 三條路，以及原論文消融的 accuracy／BLEU 欄位都正確。

摘要部分保留 Gigaword Lead-8「詞」與 CNN/Daily Mail Lead-3「句」的設定。本篇 ROUGE 手算明定單句、空白斷詞與 F1。VecMap 使用矩陣平方根，教學 CSLS k=5 與原論文 k=10 分開說明。

Lample 2018 的原實作共用 encoder／decoder；課堂四盒圖按功能路徑解釋。原 WMT 比較使用每語言約 15M 單語句，課堂 10M 概述另註。固定語意切分的小實驗保留 B→A 三輪 125→137→122 的退步，以及高 noise 字典 14→21／128 的結果。

無配對 ASR 保留課堂 4620／3620+1000 概念配置與 Chen 2019 的 4000 訓練、620 驗證、3000 語音+1000 文字配置。第二版抽的是一個音框的整個音素分布，GAN 偽轉寫、HMM 訓練與強制對齊更新邊界的順序正確。Criticizing LM 的 100 小時配對語音、額外 360／860 小時集合只取文字、WER／PER 單位與同時搭配 LM 的條件均保留。

## 已完成的修正

1. word-clouds 補入 55:19–58:48 的語音 CycleGAN／翻譯 Q&A，保留 2020 年當時的研究條件與原片定位。
2. 圖 08 兩張 attention 熱圖加入共用 0–1 色階，兩 panel 等寬。
3. 圖 09 左側機率加入 0–1 色階，右側兩張梯度圖共用以零為中心的對稱色階；三 panel 等寬。
4. 圖 10 的 emission 熱圖加入 0–1 色階。
5. 圖函式與 Notebook 嵌圖同步，沒有重訓。三張新版已原尺寸重看。
6. Notebook 與正文跟做明指 geometry() 的 if level==.04 選取條件，改成 .15／.45 時保留四種 noise 迴圈，重新載入模組後由頭執行。
7. three-loss-ablation 的站內 HW5 連結改為同頁導航。

## 格式

51 個 KaTeX 公式全部通過，另比對 HTML 解析前後的公式內容，沒有遭標籤解析吃掉的式子。73 張圖的實際尺寸與 alt、90 個唯一站內檔案路徑、41 個 PDF 頁碼定位、13 個有 caption／鍵盤捲動容器的表格、1 個可鍵盤捲動的 pre 全部通過。

最終格式結果：sources/notes/20261114-twelfth-text-style-transfer-2020-peer-format.json。

沒有待修項目。Root 可接正式整合與桌機／手機頁面檢查。

