# Q-learning Basic 獨立互審

日期：2026-11-14  
互審：completion_docs  
作者：completion_records  
結論：**通過，可進入正式整合與 UI 驗收。**

## 覆核版本

- 講義：`sources/notes/20261114-fourth-qlearning-basic.lesson.json`
- 作者交接：`sources/notes/20261114-fourth-qlearning-basic-handoff.json`
- Notebook：`notebooks/20261114-qlearning-basic.ipynb`
- 實驗：`experiments/qlearning_basic_2018.py`
- 數值結果：`experiments/output/qlearning-basic-2018/results.json`
- 結果執行時間：2026-11-13T22:15:30Z

作者交接後已重新讀取最終稿、來源紀錄與結果時間。40 節、44 題、36 張原片關鍵幀、3 張官方 PDF 圖、5 張實算圖與交接一致。最佳 Q 參考由實際 policy iteration 結果取得；成功率、獎勵、折扣、batch、target copy 與 ε 下限已集中成常數。

## 來源與原尺寸畫面

已完整閱讀 o_g9JUMw1Oc 的 825 段 creator 字幕，以及 10 段缺口的 89 段補聽結果；官方 QLearning (v2) PDF 共 43 頁全文，Basic 主線第 3–18 頁。另按 PPTX slide relationship 讀取第 1–18 張備註，並閱讀 DQN 原論文第 1、6、7、9 頁，核對四幀輸入、線性 Q 輸出、Bellman optimality、replay、target copy、終止分支與 Pong 圖說。

本次互審逐張原尺寸看過：

- 原片 640×480：566、785、1048、1176、1623、1782、1973、2350、2625、2977 秒，共 10 張，涵蓋 TD、八局例子、Q 定義、Pong、改善證明、固定目標、探索、replay 與完整演算法。
- 官方 PDF 第 13、14、18 頁，1440×1080，共 3 張。
- 五張實算圖全部原尺寸看過。Q 表的橘框對應當輪策略；MC 圖標明 all-a1 policy；訓練圖分開精確策略價值與網路估值；target 階梯、訪問次數與文字說明相符。

## 數學與敘述

Bellman 式統一 r_t 為當步動作後收到的獎勵，保留 γ，並以條件期望處理隨機轉移。Qπ 的第一步指定動作與後續策略交代清楚；隨機策略的 Vπ 以動作機率加權。固定策略 evaluation 與最優 Bellman 的 max 分別推導，再接到實際 DQN 目標。

Policy improvement 使用精確 Q 的條件，結論為所有狀態 Vπ′≥Vπ；逐步替換與有界折扣尾項的處理正確。估計誤差造成動作排序反轉的例子，以及 2η 的分數間距條件，都與推導一致。

八局例子明寫 TD 的 0.75 是反覆擬合資料的固定點。MC／TD 變異數採具體條件計算，並將一般多步獎勵的共變異數與 Var(kX) 分開說明。終止 mask、半 MSE 導數、一般 MSE 的係數 2、stop-gradient 與跨步固定 target、同參數而不同輸入的殘差，均正確。

Replay 的 off-policy 說明建立在完整狀態與固定環境的 p(r,s′|s,a)，同時保留行為資料覆蓋的角色。ε-greedy 的隨機分支包含最佳動作；Boltzmann 的常數位移與溫度縮放也已核對。

## 獨立數值核對

紀錄：`sources/notes/20261114-fourth-qlearning-basic-peer-numeric.json`

共 **45 項，全部通過**。使用 Fraction 有理數與明列路徑的回報計算，另外枚舉全部八種確定策略；未呼叫作者的線性方程 policy evaluator 作為答案來源。

| 核對內容 | 結果 |
|---|---|
| 三輪策略 | [0,0,0] → [0,1,1] → [1,1,1] |
| 最佳 V(S),V(B),V(C) | 2.025、2.25、2.5 |
| MC 單局平均／變異數 | 2.025／4.428675 |
| 精確／偏低 TD 目標 | 2.025／0.45 |
| 三筆 minibatch 目標 | 1.8、2.7、2 |
| 半 MSE | 0.795 |
| 選中格子的梯度 | −7/15、−8/15、−1/6 |
| SGD 後選中值 | 0.54、1.26、1.55 |
| 每組互動／更新／target copy | 12,000／11,937／238 |
| 每組 replay 樣本位置 | 763,968；平均每筆 63.664 次 |
| 探索組策略／純貪婪組策略 | [1,1,1]／[0,0,0] |
| 評估 10,000 局平均／標準誤 | 2.014308／0.02110684 |

已直接檢查保存的 visits、sample_uses、episodes、target_trace。目標變動出現在複製後的下一筆 trace；第 50／51 與第 100／101 筆相位對應正文。評估另用獨立向量化隨機抽樣重現 7,478 次成功，平均、樣本標準差與標準誤相同。

三個延伸環境也以八種策略枚舉重算：

| 變更 | 最佳策略 | V(S),V(B),V(C) |
|---|---|---|
| C 成功率 0.6 | [1,1,0] | 1.62、1.8、2 |
| γ=0.5 | [0,1,1] | 1、1.25、2.5 |
| C 兩種獎勵都為 2.5 | [1,1,1] | 2.025、2.25、2.5 |

上述變更核對的是精確參考值；作者完整 DQN 實跑為預設環境的探索／純貪婪兩組。

## 檔案與閱讀介面

紀錄：`sources/notes/20261114-fourth-qlearning-basic-peer-structure.json`、`sources/notes/20261114-fourth-qlearning-basic-peer-math.json`。

- 125 個 KaTeX 公式全部解析成功。
- 44 張圖片尺寸與本地連結均存在，首圖 eager；圖片具替代文字。
- 10 個表格具 caption、thead、tbody、scope 與可鍵盤聚焦的捲動區。
- 2 個 pre 均有 tabindex=0。
- Notebook 的 13 個 code cells 有連續 execution_count 1–13、零 error outputs、5 個 display outputs。
- 長式已採 aligned 中間步驟；350px 實際閱讀寬度交由 root 的手機 UI 驗收。

## 本次修正

互審提出 ε 延伸題的文字需對齊程式：改 EPSILON_MIN 也會改變線性衰減斜率。作者已將「前期排程保持原設定」改為「衰減期間維持 4,000 次互動」，最終稿已重新確認。

本次互審沒有修改作者正文、正式 content、catalog 或 app。沒有待處理的內容與數值問題。
