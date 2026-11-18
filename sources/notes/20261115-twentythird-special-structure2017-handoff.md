# Highway／Grid LSTM 2017 作者交接

## 成品

- 正文：sources/notes/20261115-twentythird-special-structure2017-lesson.json
- 56 節、24 互動題、32 開放題與解答。
- 65 張正文圖：38 原片、24 實算、1 論文裁圖、2 作業／專題官圖，全部逐張原尺寸閱讀。
- Notebook：notebooks/20261115-highway-grid-lstm2017.ipynb，42 格／21 程式格／16 圖，完整執行零錯誤。
- 原片公開於 2017-03-20；錄影日期未有來源。官方同組日期列 2017/03/17、2017/03/24。

## 實際訓練

24 個主模型共 21,600 更新。函數題 4 配置 × 3 seed，每組 1,200 更新；序列題 4 配置 × 3 seed，每組 600 更新。Notebook 另從零跑 seed73 的 8 個模型，共 2,000 更新。2 個 pilot 的 40 更新單列。

主函數任務 residual 平均 test MSE 約 .001084 最低；序列任務 Grid parallel 約 .001597 最低。長度由 16 改成 8／32／64 的明顯退步和常數 baseline 全部保留。Notebook 的短訓練排序與主實驗分開顯示。

## 來源

全片39段、41頁PDF、41張PPT和18筆非空notes（其中17筆有實質內容）、HW1的33頁PDF／33張PPT、Final的16頁PDF／16張PPT均已全文讀。3份原論文38頁沿用同一作者在 ForDeep22 獨立互審的全文閱讀紀錄，並重讀本堂引用區域；詳細紀錄見 sources/notes/20261115-twentythird-special-structure2017-reading-progress.json。

本片對應 SpecialStructure v6 第15–24頁。保留2017講解的GRU簡化、highway逐層lesion、Grid四份狀態與三維擴充；延伸加入實算Jacobian、2×2格子、完整訓練和長度測試。

## 必核細節

Grid priority 更新所選方向的順序在最後。原論文第3頁輸出門寫在 tanh 內，課堂和本文實驗採門在 tanh 外的式子。Highway Figure4右圖是CIFAR100，且量的是完整training set CE。Grid原論文加法是15位數逐位輸出，實驗條件在PDF第6–7頁。

逐步核算所需權重、batch indices、首步梯度／Adam、全checkpoint預測均已保存於 experiments/output/highway-grid-lstm-2017/。不必重訓主模型。

## QA

結構與全部本地引用：20261115-twentythird-special-structure2017-structural-qa.json。
公式：20261115-twentythird-special-structure2017-katex.json。
原尺寸圖像：sources/notes/20261115-twentythird-special-structure2017-native-review.json。
Notebook：sources/notes/20261115-twentythird-special-structure2017-notebook-run.json。
作者核算：sources/notes/20261115-twentythird-special-structure2017-author-qa.json。
獨立 peer 尚待指定；正式網站與共享目錄由 root 整合。
