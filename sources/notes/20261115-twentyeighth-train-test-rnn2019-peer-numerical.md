# Train+Test as RNN：獨立數值互審

狀態：**passed**。共 105,168 組、224,564,755 個數值，未解差異 0。

## 核對範圍

14 個模型：三個主 seed 各有 LSTM、TC、attention、compact SNAIL，另有 Notebook seed 73 的 attention 與 compact SNAIL。獨立重算全部 16,800 次 Adam 更新、537,600 個模型所讀的訓練回合；不同架構共用抽樣 tape，四個 seed 合計 153,600 個不同抽樣回合。

使用獨立 NumPy 方程、手寫反向梯度與 Adam，逐步以保存的更新前權重重算 query CE、raw gradient、norm clipping、下一步權重及末態 moments。重建 RNG 抽樣序列、全部初始化、800/164/659 類切分、每類不同圖片與支援順序。未匯入作者模型實作，未重新訓練。

另核對 182 個停點的 dev logits 與選模，及 112 組 selected/final × dev/test ×1/5shot 評估。固定權重對照包含 K=1…5、query-only、清空標籤、反轉順序、一致改名、prototype 基準與各層 trace。

## 保留的實驗結果

| 模型 | Seed | 選定更新步 | Test 1-shot | Test 5-shot |
|---|---:|---:|---:|---:|
| lstm | 17 | 700 | 16.8% | 19.3% |
| tc | 17 | 500 | 16.8% | 16.8% |
| attention | 17 | 1200 | 35.7% | 38.0% |
| snail | 17 | 1200 | 39.3% | 43.1% |
| lstm | 29 | 1100 | 16.7% | 17.4% |
| tc | 29 | 800 | 16.9% | 16.8% |
| attention | 29 | 1200 | 34.8% | 38.8% |
| snail | 29 | 1200 | 43.3% | 48.9% |
| lstm | 43 | 1000 | 16.8% | 17.1% |
| tc | 43 | 900 | 20.0% | 20.1% |
| attention | 43 | 1200 | 34.7% | 36.8% |
| snail | 43 | 1200 | 42.2% | 47.1% |
| attention | 73 | 1200 | 27.2% | 29.5% |
| snail | 73 | 1200 | 46.1% | 52.1% |

同一固定 encoder 的 prototype 基準為 64.4%／81.0%。TC seed17 固定猜 local label2，dev 題目中該標籤占22%，test 占16.8%，數字直接對上；LSTM／TC 接近固定答案的結果均保留。

## 順序與小算例

第一個 attention block 在最後 query 的讀取，反轉同一組支援資料後只差浮點加總量級。兩層 attention 的最後 logits 最大變化0.24071076437，compact SNAIL 為0.67382464933；20回合分別改4題與8題答案。過去位置的表示含各自前綴，因此第二層接到的內容隨順序改變。

LRUA 的 cosine、讀寫與清空；延遲標籤；dilation 起點1與2的可達位置；causal prefix invariance；query-only loss 對支援輸入的梯度與差分均已獨立核算。Notebook 五張 query 分別重新讀同一 support，參數前後完全相同；一致改名後的機率對齊與 L1 差也已核算。

所有原訓練輸出保持原值。分項差異與最大誤差見同名 JSON 與 peer-numerical-parts 各報告。
