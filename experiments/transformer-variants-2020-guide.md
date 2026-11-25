# Transformer 變體跟做

這份跟做把 2020 助教課中的架構選擇拆成可直接重算的小實驗。已執行 Notebook 保留每一格輸出與三張圖。

## 開始執行

解壓縮後，從包含 experiments 與 assets 的根目錄執行：

```bash
python -m pip install torch numpy matplotlib
python experiments/transformer_variants_2020.py
```

Notebook 位於 experiments/transformer-variants-2020-follow-along.ipynb。從第一格依序執行；在一般 Jupyter 或 Colab 都使用相同的小型 CPU 實驗。程式輸出 JSON 在 experiments/results/transformer-variants-2020/results.json，圖在 assets/experiments/transformer-variants-2020/。

## 會得到哪些數字

| 實驗 | 結果 |
|---|---|
| 16 組 Sandwich，k=0、1、6、15 | 各保留16個s、16個f；主要矩陣201,326,592參數 |
| 固定s與f交換順序 | 最大逐元素差0.75 |
| 30,000×128＋128×768 | 3,938,304參數，較23,040,000少82.9067% |
| 小block共用12次／各自12份 | 1,072／12,864參數 |
| 三個位置的停止輪數 | 2、3、4；最後各輪remainder為0.4 |
| 八輸入shuffle | [1,5,2,6,3,7,4,8]，inverse回到原序 |
| 三個switch階段的可達集合 | 每列2、4、8個原輸入 |
| m=4 Residual Switch | 272參數，保留係數0.9，新分支係數0.10897247 |
| 六位置給定桶號 | 排序後原位置[0,2,1,4,3,5]，因果遮罩沿原時間比較 |
| 雙路徑可逆公式 | 2、3→8、12→2、3；神經網路float64還原誤差約1e−16 |
| 8192×8192 FP32分數表 | 256MiB |
| softmax([ln7,0,0,0]) | [0.7,0.1,0.1,0.1] |

每個小實驗都在 Notebook 說明使用的輸入與設定。ACT 使用給定停止量，候選 attention 使用給定桶號與「同桶、因果、允許自身」規則，Residual Switch 使用固定seed的PyTorch Linear初始化，可逆例子使用確定性F/G追前向及還原。完整模型的訓練、動態停止函數、多輪候選與反向重建可以沿這些數值例子逐項接上。

## 三個修改練習

1. 改Sandwich的k，列出排列並數s、f。
2. 將桶號全部改0，再全部改成不同桶，觀察候選與輸出。
3. 更換可逆例子的F/G hidden width與非線性，重新讀最大還原誤差。

## 來源

- 原課：https://www.youtube.com/watch?v=lluMBz5AoOg
- 投影片：https://docs.google.com/presentation/d/1saF8O0TFQDTLmLpoeOPdsQylXimxyGp5yOMFNexEXkg/edit
- Sandwich：https://arxiv.org/abs/1911.03864
- Universal Transformer：https://arxiv.org/abs/1807.03819
- RSE 2020 v1：https://arxiv.org/abs/2004.04662v1
- ALBERT：https://arxiv.org/abs/1909.11942
- Reformer：https://arxiv.org/abs/2001.04451

實跑日期：2026-11-20。PyTorch 2.15.0+cpu，Notebook共21格，其中10格程式皆已執行。
