# 推理效率後半段交叉閱讀

閱讀 `.qa/reasoning-efficiency-draft.json` 第17–26節、`experiments/reasoning_efficiency_examples.py` objective/gradient/fit_policy/allocate_budget，以及 `experiments/output/reasoning-efficiency/results.json` 的 lcpo_finite_policy、budget_allocation、length_metrics。

六回答設定、Exact/Max rewards、KL扣分與softmax梯度一致；解析式 p*∝q exp(R/β) 推導正確。正文六列accuracy、mean length、超長率均對應8000步實跑欄位，與解析最佳解有分欄。原始q準確率0.9、平均1120；均分1800 budget的期望答對1.98，分配200/600/1000的期望2.25；假設曲線標示已由root補好。600/1400對目標1000的平均偏差0、MAE400、超長率50%正確。

這次未發現實錯，未改正文或實驗程式，也未重跑8000步訓練。
