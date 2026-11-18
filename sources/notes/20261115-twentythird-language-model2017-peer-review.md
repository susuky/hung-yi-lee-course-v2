# 語言模型 2017：完整互審通過

73 節、24 題互動題與 48 題開放題已讀完。正文 63 張圖與 Notebook 15 張輸出圖由根代理逐張原尺寸核對；我另看完 22 張關鍵論文原頁。全部修訂已同步 6 份 parts、題目檔與 Notebook。

## 數值結果

獨立核算共 **77,924 組、87,892,748 個值**，保留的 31 個模型與 38,460 次訓練更新資料皆已納入。12 組 NCE／MLE 路線的 23,400 次更新逐步重播；小說與延遲模型逐個核對保存的驗證停點、選模、固定權重評估、第一步完整前向／BPTT／裁切／Adam，以及延遲探針。中間神經網路更新依保存的 batch 與 loss 聚合核對，沒有重播所有中間權重更新。互審新增訓練為 0。

初次比較的 26 個旗標皆已有逐項證據：6 個來自 float32 梯度範數歸約次序，依原次序可精確重現；20 個是 OOV 同輸入的 argmax 與衍生計數。三個 RNN 的空格答案各有 6／10／13 題、全句各有 25／29／30 題，在 float64 重算後取到另一個相同 token 序列的候選。最大原分數差為 4.0531158e−6；238 題已知詞子集的排序完全一致。原分數、原答案、原成績保留，正文與 Notebook 加入具體例子與同分計數門檻。

## 閱讀範圍

完整原片 62 段 ASR；官方教材與助教作業共 60 頁 PDF、60 張 PPT、5 則實質 notes；10 份原論文／MSR 報告共 89 頁；Karpathy 部落格 47,938 字元；7 份實驗程式與 Notebook 全部 41 格、20 個程式格。

## 修訂

- Restored four complete formula paragraphs whose raw w_{<t} text was consumed as HTML; now use the valid TeX less-than command.
- Explained the 21:40 slide transition: the old squared-error formula remains above the new softmax/cross-entropy diagram; the implementation normalizes the full output vocabulary.
- Corrected eight lesson route spellings and the Notebook lesson link.
- Added the measured OOV floating-point tie example, precise 1e-7 tie-count definition, and corresponding exercise/Notebook explanations while retaining all saved scores and original experiment totals.
- Made three code examples keyboard-scrollable.
- Root enlarged three original paper Figure 1 regions, clarified the NCE figure caption, balanced 24 MC answer positions, and refreshed Notebook cells 1/7/33 without training.

## 最終檢查

KaTeX 225 式，0 錯誤、0 警告；171 個本機引用全部存在。6 份 parts 與題目檔均和正文一致。Notebook 所有 20 個程式格有執行記錄、0 error，保留 15 張 PNG。所有表格及 3 段程式區塊可鍵盤捲動。

詳細證據見同 prefix 的 peer-reading、peer-source-native-review、peer-numerical、peer-numerical-supplement、root-peer-native-review、peer-qa 與 peer-katex-check JSON。
