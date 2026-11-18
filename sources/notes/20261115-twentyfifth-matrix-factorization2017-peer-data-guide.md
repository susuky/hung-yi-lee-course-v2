# Matrix Factorization 2017：數值互審入口

固定版本：20261115-twentyfifth-matrix-factorization2017。正文 sources/notes/同 base-lesson.json，Notebook notebooks/20261115-matrix-factorization2017.ipynb。現有訓練輸出全部保留，獨立讀取與重算保存狀態即可。

## 先讀哪些檔

- experiments/matrix_factorization2017.py：真實評分模型、資料切分、座標式 bias baseline、Adam。
- experiments/matrix_factorization2017_mechanisms.py：小矩陣、遮罩、SVD、ALS、可識別性、LSA。
- experiments/matrix_factorization2017_analysis.py：固定權重統計與 t-SNE。
- OUT = experiments/output/matrix-factorization-2017/。
- OUT/results.json：33 個主模型；OUT/regularization-followup.json：6 個強正則追加模型；OUT/notebook-seed73/results.json：2 個新 seed73 模型。
- OUT/data.json、analysis.json、diagnostics.json、notebook-seed73/forward-replay.json。

共 41 個真實評分模型：39 個主／追加模型 136,380 次 Adam 更新，Notebook 兩個模型 1,760 次；另 9 個小矩陣模型 13,500 次，合計 50 個模型、151,640 次 Adam 更新。三協定另有 30 個 baseline 候選擬合，與上述 Adam 模型分列。

## 真實評分資料與模型保存

OUT/{protocol}-data.npz，protocol 為 course-random、ml1m-random、ml1m-time。鍵 u/i/y/timestamp/genre/train/validation/test/user_count/item_count；train/validation/test 是同一資料陣列的列索引。課程資料沒有原始時間戳，不與官方 ML-1M 的 user id 拼接。時間協定在完整評分事件上先切分，邊界同 timestamp 保留同側。冷啟動判斷只看 train 已見 id。

每個模型目錄 {protocol}-{config}-seed{seed}（Notebook 位於 notebook-seed73 下）保存：

- epoch-00.npz：初始化；epoch-01.npz 至最後 epoch：每輪權重。
- first-step.npz：indices/target/prediction/loss_parts、grad__參數名、after__參數名、m__參數名、v__參數名。
- training.npz：逐更新 loss、gradient_norm、每輪 permutations。**loss 欄位順序為 MSE、原始 regularizer、total objective。**
- validation-XX.npz：每輪驗證 prediction。
- selected.npz、final.npz；selected-predictions.npz、final-predictions.npz：train/validation/test 預測。
- final-adam.npz；result.json：組態、參數量、best_epoch、曲線與各分割指標。

程式採 float32、dense Embedding 梯度、Adam lr=.01、betas=(.9,.999)、eps=1e-8。整個密集參數陣列的動量每步更新；請依原程式的 Adam 寫法對齊。每輪不同排列，批次 4,096。主要配置 20 輪，Notebook 5 輪。最小驗證 RMSE 選 checkpoint，配置比較用三 seed 的驗證 RMSE 平均；test 於結果階段讀取。各模型的 μ／σ 只由 train 估計。

P、Q、bu、bi 為 embedding。沒有 biases 的 dot 模型仍有固定 train μ。MLP 用 concat(P,Q)→64 ReLU→16 ReLU→1，加使用者與電影 bias；genre 模型有使用者×genre 向量及共同 genre 係數。新 id 的 P/Q/bias/使用者 genre 向量初始化為 0；電影 genre 本身可供共享係數使用。

主程式保存了每一輪完整權重、第一步完整梯度及 Adam 槽、逐步 loss/梯度 norm／批次順序；後續每步完整梯度沒有逐一保存。可獨立重算第一步、每 checkpoint 的預測／指標／選模，若重播後續更新請在報告清楚區分已保存資料比對與自己推導的軌跡重播。

## 小矩陣與推導

OUT/mechanisms/results.json、mechanisms.npz；9 條模型為 masked／masked-ridge／zero-filled × seeds17/29/43，每條 1,500 Adam 更新，float64。

每條 NPZ 保存 theta(1501,18)、gradient(1500,18)、loss、adam_m、adam_v、prediction、known、lam。**此處 loss 欄位順序為 TOTAL、MSE、原始 global L2，和真實資料模型不同。** lr=.03、betas=(.9,.999)、eps=1e-8。masked-ridge 的 λ=.02 作用於全體 P/Q 平方和；真實資料主模型則按當批評分取出 embedding 的平方和再平均，需分別核算。

mechanisms.npz 包含完整 X/mask/P/Q、來源藍字 printed_missing、完整 rounded_predictions(5×4)、rounding_intervals、SVD、factor 伸縮／旋轉、手算梯度／差分、兩個互不相連觀測的 rank-1 例子、ALS 解與 stationarity、TF-IDF／LSA。

請特別核：零填完整 20 格的 rank-2 SVD 五個位置可四捨五入為投影片藍字；只學 15 格會補出另一組數字。P/Q 的一位小數值與原藍字之間另有 rounding interval 分析。此計算描述重現投影片數字的數學結果，原片沒有提供當時程式。

## 分析與 Notebook

analysis.json 包含 39 個固定模型、frequency bins／true rating groups／個案逐項分解／冷啟動四類與每人平均 RMSE。movie-embeddings-layouts.npz 保存 555 部電影的四組 t-SNE；PCA 初始化使同 perplexity 的兩個 seed 座標完全相同，圖中只畫兩種不同 perplexity。

Notebook 43 格／21 code，另訓練兩個 seed73 模型 1,760 次，全部有相同保存格式。原先已用獨立 NumPy 前向重算 39 模型 selected/final ×3 splits，共234組、71,996,142個預測，最大差1.31e-6。這是作者驗算紀錄；peer 請另存自己的計算報告。

## 最有資訊的核對項

1. 遮罩梯度、重複 id 梯度累加、全零因子停住、bias 與 per-rating 正則。
2. 完整 SVD／15 格補值／GL 伸縮與正交旋轉／不連通觀測／ALS。
3. 切分無交叉、時間 tie、cold 分組、train μ／σ、驗證選模。
4. 39 主模型＋2 Notebook 的保存權重、第一步、預測與指標；MLP／genre 前向。
5. λ=.1 的三 seed course test mean .866120707；時間切分的雙 bias baseline .957024439，優於該設定 MF .966005112 與 genre MF .958549839，負結果保留。
6. micro RMSE、兩種 user macro、電影頻率／真實星級分組、clipping、個案 bias 分解與冷啟動 fallback。

主文、parts 與圖片可能仍有最後文字／圖說校對；訓練輸出與配置已固定。正式作者 handoff 另行通知。
