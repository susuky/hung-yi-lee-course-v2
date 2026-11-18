# ASR3：CTC、RNN-T 與 MoChA 獨立互審

**結果：通過，可整合。** 最後一版 44 節正文、44 題、37 格 Notebook 與採用圖像均已讀完；下列修正已重新讀取驗收。

- 作者稿：`sources/notes/20261114-eighth-asr3-2020-lesson.json`
- 講義 ID：`asr-ctc-transducers-2020`
- 互審者：`/root/fifth_vocoder_resume`
- 數值紀錄：`sources/notes/20261114-eighth-asr3-ctc2020-peer-numerics.json`
- 來源與原尺寸圖像紀錄：`sources/notes/20261114-eighth-asr3-ctc2020-peer-source-reading.json`
- 格式與連結紀錄：`sources/notes/20261114-eighth-asr3-ctc2020-peer-format.json`

## 來源與圖文

完整核讀影片 CGuLuBaLIeI 的 87 段 medium ASR 文字，對照官方 `dlhlp2020-asr-v12` 第 51–79 頁。本輪另核對第 53、56、58、59、60 頁 speaker notes；共用教材先前已讀完 79 頁 PDF 與 27 頁非空 notes。

五篇原論文全部讀完，共 46 頁：CTC 8 頁、RNN-T 8 頁、RNA 5 頁、Neural Transducer 9 頁、MoChA 16 頁。MoChA 包含附錄 C 的 MAtChA。

36 張採用原片關鍵幀均以 960×720 原尺寸檢視，7 張實算圖亦逐張檢視。圖 04 在作者調整上下時間軸寬度後，再次檢視最後版本。逐張對照 alt 與圖說，包括未完成動畫的 315、345、375 秒，以及 MoChA 的 2300、2345、2375、2410 秒。

來源差異已正確寫入正文：

- CTC 第 55 頁右下的「好棒φ棒」會得到「好棒棒」，正文另列有效的「好棒」路徑。
- 官方 PDF 第 63 頁四個輸入配六個 blank；影片 1595、1620 秒是四個 blank。講義採影片修正版。
- RNA 原文移除 blank，連續相同 token 保留。其狀態依賴對齊路徑，原文採近似合流；RNN-T 的 predictor 依非 blank 前綴，可在固定目標下精確合併同一 (t,u) 的機率。
- 原始 RNN-T 實驗使用雙向 encoder；正文將即時處理的 encoder 條件寫清楚。
- Neural Transducer LSTM-attention 接收未正規化 energies；訓練 alignment 使用近似搜尋。
- MoChA 主文使用固定寬度 w 與動態右端，MAtChA 則使用前次停點至本次停點。課堂概念動畫與原論文定義已分別說明。
- WSJ 的八次 MoChA 比較保留最佳值、平均值、標準差與未外加 LM 條件。

## 獨立數值重算

共 **142 組檢查通過**，包含 **28,348 個數值**及 **1,034 個文字／結構項**，總計 **29,382 個比較值**。

重算方法包含 Fraction 精確列舉路徑、獨立 CTC 狀態邊遞推、有限差分、從保存權重自行寫出的 NumPy float64 GRU gates，以及三組資料全部 320 句的 greedy／beam 5。沒有重訓模型或改寫作者實驗輸出。

| 檢查內容 | 結果 |
| --- | --- |
| 四幀 CTC、81 條路徑 | AB 有 15 條，精確總和 3659/10000 |
| 五狀態 forward | 末兩格 .2275＋.1384＝.3659 |
| CTC 後驗責任與梯度 | p−γ、PyTorch 與有限差分相符 |
| 固定 logits 更新一次 | P(AB) .3659 → .3991095942 |
| Greedy 反例 | 空字串 .16；A 的總機率 .4025 |
| 模型參數 | GRU 576＋線性層 39＝615 |
| 保存權重獨立 forward | 三組資料逐幀機率最大差低於 2.8×10⁻⁷，路徑與文字相同 |
| 訓練／驗證／較長測試 | 168/168、56/56、96/96；錯誤數 0 |
| 三幀 state carry | 重現 float32 logits 最大差 9.5367431640625×10⁻⁷ |
| RNN-T 三條路徑 | .2592＋.1134＋.0882＝.4608 |
| RNA 純量狀態 | 兩條路徑終值 .3159655313、.4711510199 |
| RNN-T 同前綴 predictor | 兩條路徑皆 .6043677771 |
| MoChA w＝2 | α、β、兩次 context 與六個 logit 梯度均相符 |
| MoChA 一次更新 | loss .9218913081 → .8233036879 |

## 正文與 44 題

44 節完整讀完後，再讀最後產出的 JSON 全文。44 題題幹、四個選項與解析逐題核對；最後 shuffle 後的答案內容亦逐題比對，44 題全數一致。

作者已完成並驗收的修正：

1. AABB 圖說明確寫為「測試索引 6（從 0 起算）」。
2. MoChA 列出完整 exp(u) 正權重兩列 [1,2,4,1] 與 [2,1,3,2]，足以手算全部 β；題目同樣註明 exp(u)。
3. 固定 logits 例子與第 10 題明示直接更新 logits 的條件。
4. GRU 題解使用重設門、更新門與候選狀態三組參數的準確說法。
5. MoChA 的歷史結果補入未外加 LM 條件。
6. 五個站內講義連結移除開新分頁。
7. 兩處原始小於號改成 LaTeX `\lt`。重新用 HTML parser 讀取後，CTC 歷史符號與 RNA 條件機率後半段均完整保留。

## Notebook

`notebooks/20261114-asr-ctc-transducers2020.ipynb` 的 **37 格全部讀完，18 個程式格 execution counts 為 1–18，0 errors**。文字、程式與所有文字輸出均已核對，含固定 700 次 Adam 更新的實際訓練結果。

跟做結果亦符合手算：

- w＝1：β＝α，context＝[3.4, 5.6088]。
- 目標 AA：5 條有效路徑，P(AA)＝.0538。
- AABB：測試索引 6、26 幀，greedy 與 beam 5 均為 AABB。
- 三幀分段：完整與分段輸出都是 AABB，logits 差約 9.54×10⁻⁷。

`mocha_expectation(logits, window=2)` 新增窗寬參數的兩個範圍已讀取確認；預設 w＝2 的算法保持相同。串流格已改用 `torch.as_tensor` 並實際更新該格輸出，最後版本沒有原先的 tensor 複製警告。

## 最後格式結果

- 58 條公式以專案 vendor KaTeX 解析，0 errors；公式經 HTML parsing 後的文字內容也逐條相符。
- 43 張圖片尺寸正確、alt 齊全，首圖 eager。
- 63 個本地檔案引用均存在。
- 28 張表具 caption 與可鍵盤捲動容器。
- 4 段 pre 具 tabindex。
- 44 題答案索引與選項格式正確。
- 未留待修項。正式頁面的桌面與手機檢視交由 root 整合時處理。
