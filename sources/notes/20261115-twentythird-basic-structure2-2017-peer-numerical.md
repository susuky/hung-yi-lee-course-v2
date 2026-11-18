# CNN / Pooling 獨立數值互審

結果：passed；2,999 組、673,026 個數值。

28 個保存模型包含主實驗 21 個與 Notebook 新種子 7 個，共 13,200 次已完成訓練更新；本次重算所有 181 個保存 checkpoint 的各資料集 logits、CE、準確率，並逐模型重算第一批梯度與第一步 SGD。

獨立實作使用 NumPy float64，沒有 import 作者模型或重新訓練。全域最大值的梯度按並列最大值平均分配，與原實驗 amax 的語意一致。

| 類別 | 組數 | 數值 | 最大絕對差 |
|---|---:|---:|---:|
| data | 66 | 97,224 | 0 |
| finite differences | 112 | 112 | 1.41e-10 |
| first SGD | 112 | 21,304 | 1.49e-08 |
| gradient | 140 | 21,332 | 1.24e-07 |
| mechanism | 60 | 253 | 0 |
| metrics | 1248 | 1,248 | 2.1e-07 |
| parameters | 181 | 181 | 0 |
| representation | 12 | 12 | 1.75e-07 |
| sampling | 28 | 1,792 | 0 |
| saved forward | 624 | 529,152 | 3.66e-06 |
| selection | 412 | 412 | 1.4e-07 |
| totals | 4 | 4 | 0 |
