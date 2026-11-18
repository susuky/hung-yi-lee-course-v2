# HMM2 完整互審

狀態：**通過**。審閱者：fifth_vocoder_resume。日期：2026-11-14。

## 閱讀與圖文

已完整讀完 234 段 ASR 文字、48 節正文、48 題與題解、642 行實驗程式，以及 Notebook 全部 33 格。34 張採用原幀和 8 張實算圖均逐張以原尺寸核對。原課從 Baum–Welch、mixture 責任、向量量化、LBG，走到 segmental 初始化與片尾聲學單位的範圍都有交代；李琳山 2016 OCW 與 DLHLP2020 指定自修的歸屬清楚。

原文比對包含 Rabiner PDF 第 1–11、16–17、23–24 頁及兩頁 errata 的原尺寸閱讀，以及所列 OCR 範圍。LBG 1980 全 12 頁文字已讀，另核第 2、4、6 頁原圖。T／T−1、多段資料 pooled expected counts、new-mean covariance、LBG 平方失真與 additive splitting、segmental 流程均與來源及教材實作相符。

## 獨立數值

2,624 項檢查、151,508 個數值全部通過，最大絕對差 1.6370904631912708e−11。報告為同前綴的 peer-numerics.json。

- 以 Fraction 直接列舉離散路徑，重算 likelihood、gamma、xi、單步 EM、Q 增量與 KL，以及多段 pooled counts。
- 獨立重算 weighted full covariance、四種 Q、VQ 最近中心、失真與 LBG 分裂結果。
- 另寫 scaled-probability forward/backward 與 direct-product Viterbi，重載三階段參數，核對全部 144 段、共 432 次序列評估。
- 重算一次 soft M-step，核對第一步結果與完整 24 輪 trace 的責任守恆、前後 likelihood 及最終更新關係。
- 核對兩個展示樣本的選取規則、索引 11／6、逐框路徑與第 7 框後驗，以及 29 個自由參數。

## Notebook 與格式

Notebook 保存了 18 個程式格的 execution_count 1–18，0 errors；五次 hard update 與 24 次 soft update 的輸出均已讀。程式註解與正文選例規則一致。獨立格式檢查為 96 條 KaTeX、42 張圖的尺寸／alt、57 個本地路徑、13 張表的 caption／鍵盤捲動、2 個 pre 的 tabindex，全部通過。

## 已修正並 fresh-read 驗收

1. 首節準確交代每輪保存 likelihood／對齊評估，參數另存三個階段。
2. 正文、表格與題 43／45 統一測試索引 11／6 從 0 起算。
3. 380、470、830、1550、1820、1910、2450 秒原幀的 alt 已對齊實際畫面。
4. 圖 05 下左明寫相對 soft 起點的訓練累積增量。
5. 實驗與 Notebook 註解的選例規則統一為最大 state errors。

沒有待修項。可交主根整合。

檔案：

- sources/notes/20261114-tenth-ocw-hmm2-peer-numerics.json
- sources/notes/20261114-tenth-ocw-hmm2-peer-format.json
- sources/notes/20261114-tenth-ocw-hmm2-peer-reading.json
