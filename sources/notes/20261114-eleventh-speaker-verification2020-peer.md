# Speaker Verification 全篇互審

**通過。** 48 節、48 題、37 格 Notebook（19 個程式格）已完整核讀；26 張採用原幀與 9 張實驗圖均已原尺寸檢視。所有提出的文字與圖說修正已讀回確認。

## 來源與教學內容

讀完原片 77 段 ASR、兩段區間的 10 段補轉、官方 31 頁 PDF、31 張 PPTX 對應文字與 14 則有教學內容的 notes。另全文讀完 10 篇論文共 56 頁，以及 GE2E 作者更正頁與兩張更正式原圖。閱讀範圍、原尺寸圖片路徑與方法記在 [peer-reading.json](20261114-eleventh-speaker-verification2020-peer-reading.json)。

逐項核對 EER 同分處理、曲線內插與實際門檻、i-vector soft counts/posterior、逐框 L2 與平均順序、x-vector affine segment6、attention/NetVLAD/GhostVLAD、tuple BCE、GE2E 留一中心、關鍵字對抗訓練及原論文實驗條件。原投影片 FP=34、TN=67 的一列在正文按 100 個負例改為 TN=66，原圖保留。

GE2E softmax 共用 bias 在代數上消去；小例的約 −8.3×10⁻¹⁷ 梯度與訓練 bias 的微小漂移，正文均以浮點與 Adam 計算解釋。Heigold tuple BCE 的 bias 則改變機率與門檻，兩處敘述與程式一致。

## 獨立數值

Root 的 [peer-numerics.json](20261114-eleventh-speaker-verification2020-peer-numerics.json) 已通過 **1,069 項、2,649,993 個數值**，0 failures。它從保存權重以 NumPy 重建四個 checkpoint 的全部 3,920 段 embedding，最大誤差約 2.98×10⁻⁷；五種表示、K=1/3/5 的配對、EER、固定門檻和 64,000 列 CSV 均吻合。小例另獨立核算 GE2E 留一中心與梯度、tuple BCE、i-vector、GhostVLAD、GRL。

我完整讀取主實驗 367 行與機制／繪圖程式 261 行，核對固定 800＋400＋400 次更新、訓練／校準／測試說話者切分、padding mask、訓練音框正規化、共享起點與兩分支相同批次、註冊中心、同分門檻及最高分假冒案例的選取規則。數值 peer 沿保存的輸出重算；本次沒有重新訓練模型。

## Notebook 與題解

Notebook 37 格全文、程式與文字輸出已讀完。19 個程式格 execution_count 依序 1–19，0 errors；保存結果含實際 1,600 次更新。REBUILD_DATA=False / TRAIN_MODELS=False 的讀檔路徑、K=1/3/5、最後四段聲音重新 forward 的步驟都與正文對上。最後單筆分數與合批保存結果的差約 5.96×10⁻⁸。

48 題全部核對題意、選項、正確索引和解釋；GE2E 中心句數、梯度符號、兩種 accuracy 分母、固定門檻的 FP/FN、中心正規化幾何與重新執行開關都能從前文或 Notebook 重算。

## 圖片與修正

26 張原幀的內容、方向與時間點均與圖說一致。9 張實驗圖已逐張查看，提出並完成以下修正：

- 圖04 左邊是 CE、右邊是 GE2E，各圖都有 loss 實線與 batch accuracy 灰虛線。
- 圖05 呈現最終 CE 與 GE2E 兩種表示。
- 圖07 是 query、第一句本人註冊、第一句假冒註冊三張 Mel，右下比較兩個三句中心的 cosine；案例索引標為全資料、從 0 起算。
- Yun 的 TK 改為註冊時使用的關鍵字，EER 引用改 PDF4 Table2；Heigold 目標式改 PDF3；GhostVLAD 定義改 Xie §2。

所有修正已在作者 draft 與 helper 同步，最後重新讀取通過。

## 格式

獨立 [peer-format.json](20261114-eleventh-speaker-verification2020-peer-format.json)：96 個 KaTeX 公式 0 errors，HTML 解析前後數學內容一致，35 張圖的實際尺寸與宣告相符，63 個本機引用、4 個站內講義連結、18 張表的 caption／鍵盤容器、4 個 pre 的 tabindex 均通過。首圖 eager、其餘圖片按需載入。

狀態：passed。沒有待修項；正式整合與桌機／手機頁面檢查交 root。
