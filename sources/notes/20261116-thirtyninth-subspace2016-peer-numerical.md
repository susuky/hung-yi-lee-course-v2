# 子空間 2016：完整獨立數值互審

**passed**。主實算、六個新 seed73 矩陣與 Notebook 附加題全數通過。

- 585 組比較，7,567 個比較值。
- 79 個實際保存陣列，1,988 個值。
- 33 次列運算，逐步檢查基本矩陣、累積 E、E 的反矩陣及 EA。
- 6 個新矩陣的 U/V 抽樣、指定 rank、全部 null 方向、增廣消去、one-to-one／onto 條件。
- 343 個整數右側逐一求增廣 rank，25 個有解；Notebook 自選 b=(2,1,2) 無解。
- Notebook 39 格／19 code 的 source 與實際文字輸出完整閱讀；附加 7 個陣列均核對。

獨立實作使用 SymPy 有理數 RREF、rank、inverse、nullspace，從原矩陣與新種子重新推導。全部檢查使用保存結果，不執行作者實算或訓練。

## 報告

- 20261116-thirtyninth-subspace2016-peer-numerical-main.json
- 20261116-thirtyninth-subspace2016-peer-numerical-notebook.json
- 20261116-thirtyninth-subspace2016-peer-numerical-notebook-extras.json

未解決數值差異：0。圖片原尺寸與完整正文審讀另由整體 peer 記錄承接。
