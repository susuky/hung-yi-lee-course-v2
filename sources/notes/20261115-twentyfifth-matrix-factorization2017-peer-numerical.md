# Matrix Factorization 2017：獨立數值互審

結果：**通過**。共 17,395 組比較、907,690,484 個值；所有初次差異已定位並以額外計算核實。

## 核對範圍

|項目|實際完成|
|---|---|
|真實評分模型|39 個主／追加模型，加 2 個 Notebook 模型；41 組共 138,140 次原有 Adam 更新|
|保存停點|790 個完整 epoch；每輪 train／validation 前向、RMSE、驗證選模與冷啟動零向量|
|selected／final|41 組 × 2 停點 × 3 splits；全部預測、裁切 RMSE、MAE、群組與筆數|
|首步與排序|41 首步完整手寫梯度、Adam m／v／參數；790 個 epoch 起點 batch 的 loss／gradient norm；全部排列索引|
|小矩陣|9 組共 13,500 步；逐步 loss、梯度、兩個動量與參數全部獨立重算|
|資料／基準|原始 CSV、官方 ratings.dat、三種切分、時間 ties、genre 向量；30 組基準的 50 次座標方程|
|分析|三 seed 平均／SD、頻率與星級群組、micro 與兩種 user macro、原空間近鄰、個案分解|
|Notebook|43 格來源全文；其中兩個新 seed 73 模型已包含在上列核算|

保存的真實模型中間梯度沒有逐步留存。本次逐步核算的 Adam 更新為 41 個首步與小矩陣的 13,500 步；真實模型其餘更新透過保存的逐步 loss／norm、排序及每輪完整權重核對。所有原有模型、正文與 Notebook 輸出均保持原值。

## 最後數值

- 全部保存預測與獨立 float64 前向的最大通過差：1.30999729109e-06。
- 首步手寫梯度的最大通過差：1.30056661607e-07。
- 用已核梯度重算 Adam 首步的最大差：1.77414000158e-08。
- 課程資料以平均驗證 RMSE 選到 bias32、λ=.1；三 seed 測試均值 0.866120707。
- 時間切分保留雙 bias 基準優於該設定 MF 與 genre MF 的結果。
- micro RMSE 0.866694715；每人 MSE 等權再開根號 0.892717601；每人 RMSE 平均 0.834314777。
- t-SNE 核對 555 部電影的資格、輸入向量及兩種 perplexity 下的相同 seed 座標；未重跑 t-SNE。

## 三種已解決的差異

1. 初版審查程式把 μ／σ 留作 NumPy float64 scalar，原程式使用 Python float 與 float32 評分。按原 dtype 規則重算後，41 組 target 全部逐值相同。
2. 三個 MLP 中央差分在 ε=1e−5 穿過 1／3／1 個 ReLU 折點；ε=1e−7 時 activation masks 完全不變，差分與解析梯度吻合。
3. ML1M random seed 17 的 Q 第 4814 個座標有接近零的梯度抵消。以手寫 float32 導數和 scatter 累加重算得到 −9.408829271251307e−10，與保存梯度完全相同；Adam 更新差約 3.93e−10。沒有呼叫 autograd 或 optimizer.step。

原始比較紀錄與追加證據分別保存在四份 phase 報告及 roundoff-resolution，canonical JSON 列出全部路徑。
