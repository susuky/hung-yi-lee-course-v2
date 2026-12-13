# HW14 持續學習講義：root 交叉覆核

日期：2026-11-10  
結論：PASS，可接正式內容與來源整合。

## 覆核版本與範圍

- 草稿 `.qa/continual-learning-workshop-draft.json`：SHA `c1afa977d93ca1e25c36024ae123fea7d5cf6ae803c3d78cfe245cc4afd572bc`；32 節與 12 題完整讀取，題目、選項、答案與解說逐題核對。
- `experiments/continual_learning_workshop.py`：611 行全文，SHA `221c3049af81375429fc00a285b6cf2eaf05ae512aa740a390f3d34195575840`。
- `experiments/output/continual-learning-workshop/checks.json`：6343 行全部語意欄位已讀，SHA `27f78cfca1e764ea1a167fef17a278ad7627908939a94b25004a9e3d363ab6c5`；211 項檢查通過。
- 三組各 50 輪、合計 150 筆完整訓練紀錄，以及原 Notebook 六組各 50 點、合計 300 個保存數值均已讀。新訓練與原保存輸出分開標示。
- 原片實際全尺寸抽查 225、488、865、1065、1402、1542 秒；原 Notebook cell 38 的 SCP 演算法圖已實看。
- 4 張實驗圖全尺寸實看：validation-matrices、training-and-retention、importance-order、source-saved-histories。
- SCP 接受稿第 8–9 個 PDF 頁面的相關文字已讀，第 9 頁原圖實看；Algorithm 1 第 3–7 行的逐方向梯度外積與講義對角版本相符。其餘原始資料的完整閱讀範圍由作者來源紀錄保存。

## 實際核對的重點

1. 五份固定 permutation 維持標籤空間，同一任務各 split 共用排列。三個 arm 共用初值、訓練批次順序與資料；重要性校準使用訓練子集，驗證與最後 held-out test 分別記錄。
2. EWC 的逐例平方平均與原碼 batch 平均後平方、MAS 的逐例絕對值與平均後取絕對值，均以正負梯度抵消反例核對。尾批等權造成的 7/6 與 45/32 差異也與實作相符。
3. SI 的 path 使用實際 optimizer 位移；原碼 update 位置漏記最後一步、單批 buffer 問題、RWalk loader 邊界衰減的順序效應，均能在已保存的算例輸出對回原碼。
4. SCP 原碼合併投影後反傳一次並取絕對值；接受稿 Algorithm 1 沿每個方向求梯度再累加外積。相反方向測試得到原碼 (0,0) 與逐投影對角版本 (1,0)。資料平均與方向平均的位置在正文逐項展開。
5. 150 筆驗證列保留任務別成績。平均下降、BWT 與歷史最佳成績定義的 forgetting 使用不同參照，題目算式與正文矩陣一致。
6. 新訓練 final valid 為 baseline 82.9%、EWC 84.2%、SI 82.9%；held-out test 為 79.48%、80.04%、79.44%。正文限定於這組共同資料與設定。
7. SI checkpoint 連 optimizer、anchor、importance、path、RNG 等狀態保存；原模型與重載模型接相同兩批的 loss、權重與 path 一致。兩步續訓核對另記，未混入 400 updates 的主訓練統計。

## 已完成的修訂

- SCP 圖說原寫第 6–9 行，已依實際圖改為第 3–7 行。
- SCP 顯示程式已補 `model.eval()`、固定 seed 2021、同 device/dtype 的 100 個隨機方向與單位向量正規化。讀者可沿文內初始化直接執行。
- 修訂後 scoped snippet 報告 `.qa/continual-learning-workshop-scp-snippet-check.json`，SHA `3d55f295a5561b655b1b3a3dfd01e7877e8d847f002e3b6da413616616106772`：100×10、CPU float32、100 次逐投影梯度，與 helper 最大差 0，training_updates=0。process `8fe8f6c021a9485c8c7e7389f102c005` 已 exit 0，輸出讀至 623。
- 作者針對目前草稿的 158 個 KaTeX、134 個正文公式、31 張圖片與 42 個本地引用均已通過；桌面與手機實際頁面由 root 在整合後檢查。

本覆核通過內容、數值與採用圖像；正式來源帳目、網站建置及兩種視窗大小另記於整合報告。
