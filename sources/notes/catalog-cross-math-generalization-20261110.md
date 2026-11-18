# 泛化與訓練診斷：獨立數值覆核

日期：2026-11-10  
覆核者：official_catalog  
結果：通過，無待修項。

## 實際閱讀範圍

- 全文讀取 experiments/math_generalization_examples.py，共 441 行。
- 完整解析 experiments/output/math-generalization/results.json 的 14 組結果；4181 行 JSON 中的 86 筆 fit_log 全部以程式逐筆檢查。
- 原作者程式有 123 次 assertion；本次獨立核對共 356 次，結果保存在 .qa/catalog-generalization-independent-review.json。
- 原講課表格與影片圖像由 root／math_lessons 核對；本次對 lecture_tables 組核算欄平均與選擇結果。

## 固定候選的選擇偏差

對每個候選，驗證正確數為 Binomial(n=4,p=1/2)，各候選獨立。用有理數運算直接計算最大值的 PMF：

P(M=j)=F(j)^K−F(j−1)^K，
E[M/n]=Σ_j (j/n) P(M=j)。

這與原程式的 survival-function 求和是兩種計算法。結果：

| K | 最佳驗證 accuracy 的精確期望 | 至少一個驗證全對的機率 |
|---|---:|---:|
| 1 | 0.5 | 0.0625 |
| 4 | 0.7486419677734375 | 0.2275238037109375 |
| 16 | 0.9103587303573102 | 0.6439258695482072 |
| 64 | 0.9959811509026371 | 0.9839246036490473 |

候選在讀驗證資料前固定；此實驗的每個候選真實 accuracy 為 1/2，測試結果獨立於選擇用的驗證結果。依驗證選出索引後，獨立測試的期望仍為 1/2。原程式的 20000 次 Monte Carlo 均貼近精確期望；n=2、K=2 的 256 種窮舉，平均驗證／測試為 11/16 與 1/2。

## Hoeffding 與 2ε

條件在 code／JSON 中已明寫：

1. 給定訓練資料後，候選集合固定，與驗證抽樣獨立。
2. N 筆驗證樣本獨立來自目標分布。
3. loss 位於 [0,1]。

以 δ=0.05、ε=0.05，2K exp(−2Nε²)≤δ 的最小充分整數 N 為：

| K | N | N 的上界值 | N−1 的上界值 |
|---|---:|---:|---:|
| 3 | 958 | 0.0498747443 | 0.0501247425 |
| 1000 | 2120 | 0.0498320195 | 0.0500818035 |
| 10³⁰ | 14554 | 0.0498219300 | 0.0500716635 |

N=200／2000 的 ε 也逐組核對通過。無界 MSE 小例子採直接計算，這個 [0,1] loss 的界限有自己明確的適用條件。

若同時有 |R(h)−R̂(h)|≤ε，且選擇驗證風險最小的 ĥ，則：

R(ĥ)≤R̂(ĥ)+ε≤R̂(h*)+ε≤R(h*)+2ε。

原例真實風險 [.20,.22,.25]、驗證風險 [.23,.19,.24]，最大偏差 .03、選到真實風險 .22、最佳 .20。鏈為 .22≤.22≤.26≤.26，實際超額風險 .02，2ε=.06。

## Nested CV 與 preprocessing

每筆 fit_log 都重新核對 mean／std 僅來自其 train_ids；每個 inner fold 的 train＋validation 恰好涵蓋該 outer training partition，並避開該 outer heldout。

- 5 個 outer folds，每 fold 4 候選 × 3 inner folds，加 1 次 outer-training refit：5×(4×3+1)=65。
- 全部 30 筆資料再做 4 候選 × 5 folds 選最終設定，加 1 次全量 refit：21。
- 合計 86 次 fit。其中 85 次有非空 evaluation，最後一次為全量 refit，evaluation_ids 為空。
- 每個樣本在 outer validation 恰好出現一次。
- 五個 outer folds 都選 degree 2；每個候選使用同一份該輪切分。

獨立覆核改用原始 x 座標的 polynomial fit，避免直接照抄原程式的標準化座標設計矩陣。完整多項式基底在這兩種座標下可表達相同函數，所得預測應一致；本次所有 inner／outer 與 final 結果均相符：

- nested out-of-fold MSE：0.14047548565486406。
- 最終 5-fold CV 的四候選 MSE：4.462623841053593、1.010184548512513、0.13213296249223577、0.2278697878233577。
- 最終 degree：2。
- 全量 refit 後，對無噪音規則的 101 點 grid MSE：0.007295843767829654。

## 其他組別

線性與二次模型、梯度穩定範圍 0<η<5/34、36 層 identity ReLU、dropout 的 7.5／0 loss、插值家族、augmentation label 變換、ridge 三個閉式解、early stopping 第 2 次更新、族群權重、人物切分、fold 權重與 train-only preprocessing，皆與原輸出相符。

本次未改原實驗程式或原 results.json。獨立核對沒有重跑 Monte Carlo 或原作者完整實驗，只做精確算式與小型多項式 refit。
