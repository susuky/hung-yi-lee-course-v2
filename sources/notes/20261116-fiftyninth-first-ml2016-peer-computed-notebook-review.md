# 第 59 篇獨立互審：通過

機器學習第一堂課：從一封信、sigmoid 到兩層網路

74 個正文段落、60 題完整解答及 24 題選擇題已逐項閱讀；102 張最終圖片已逐張檢視。沒有未解決項目，可交 root 正式整合。

## 數值與 Notebook

| 檢查範圍 | 陣列 | 值 |
|---|---:|---:|
| main、Notebook base/custom、作者 controls 四份保存資料 | 1,201 | 258,656 |
| 同儕實改全部 83 個參數與 4 個邊界，共 28 格 | 277 | 74,534 |
| 練習另外精算 66 組 | 66 | 203 |
| 合計 | 1,544 | 333,393 |

保存資料與改參數資料採獨立 SymPy/NumPy/SciPy 公式逐項覆算；最大浮點差為 1.42e-14。精確表示式另比較 3,642 個值。練習涵蓋 55 題數值計算及 5 題證明／資料邏輯，包含第 59 題直接微分完整合成損失、第 60 題實際執行刊出的程式。

Notebook 的 CORE_SOURCE、FIGURE_SOURCE 與最終實驗程式一致。圖面修正後只重跑原先的 10 格，所有保存數值完全相同，沒有新參數案例。

## 圖片與來源

- 26 張採用原片幀、24 張主圖、24 張 Notebook 嵌入圖、28 張同儕參數圖，共 102 張唯一圖片。
- 修後確認 L2 梯度與損失標籤、窄範圍與單點 log 刻度、XOR 圖例與文字對比、機率標記位置、負向分數變化用語、仿射圖例位置。
- 沿用已完成的 30 頁官方 PDF/PPT、79 段完整 ASR 與來源精算；同儕讀完整來源準備並逐張檢視採用原幀。
- 全文保留原課獨立 sigmoid＋argmax 的做法；softmax、BCE 推導、可分資料及兩層反傳清楚列作補充。觀測標籤、模型機率與分數的定義一致。

## 原執行結果

- independent recalculation of all four saved packets：e76501d6ed3e4d309427d224345facb0，actual exit 0。
- 83 changed assignments, 24 full controls and four boundaries：c6356354f06e4105bb03837c17ad2117，actual exit 0。
- seven original control cases reexecuted after L2/log/XOR repairs：83b882b32e7e4a5ca82526d31ed0858d，actual exit 0。
- three original control cases reexecuted after probability/odds/legend repairs：7ef677f691b24cfeaa242dfed078ef6b，actual exit 0。
- independent practice calculations and published code execution：45cf2105d0c5451f870f67c02a12a0d9，actual exit 0。
- original author main execution observed without rerun：f92320ad322e4e7f9fcafb9e9eb35e21，actual exit 0。
- original whole Notebook execution observed without rerun：be7b49d06a3d472da02c37dd00ef02d6，actual exit 0。
- original author control execution observed without rerun：a2547a99efa9444eb981a56365c067e4，actual exit 0。

## 交接

完整逐項資料見同 BASE 的 peer-independent-numerics、peer-controls、peer-practice-exact、peer-native-review、peer-source-content-review 與 peer-computed-notebook-review JSON。正式稿與作者交接資料維持作者最終版本，交 root 整合。
