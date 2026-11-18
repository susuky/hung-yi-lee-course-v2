# LSTM learned optimizer 2019：獨立數值互審

**通過。24 個模型、12,000 次 outer Adam 更新與 720,000 次任務內更新均已核對。** 本報告記錄 58,765 組、104,583,208 個數值對照；未解決項目為 0。原訓練與保存輸出保留。

## 核對方式

以獨立 NumPy 寫出普通 LSTM 的前向與逐時間反傳、兩層 delta 輸出、單層 gates 輸出、支援集梯度及 Hessian-vector product。每個 outer 步驟都從保存的更新前參數和固定四個任務重新計算 loss 與完整梯度，再核全域裁切、Adam 更新與 moments。裁切係數為 min(1, 1/(norm+1e−6))；Adam 使用 .003、(.9,.999)、epsilon 1e−8。

梯度與 loss 作為更新器輸入時固定，theta 與 h/c 的時間鏈持續反傳。Gate 保存的是前一門的 preactivation。另以完整微分與固定輸入的 surrogate，分別核對八個三步機制及中央差分／五點差分。

18 個主模型使用種子 11、29、47，各 600 次 outer 更新；Notebook 六個模型使用種子 73，各 200 次。144 個選模停點全部重算，包含 outer 0，取 validation 最早最小值。所有 186 組延長／轉移／baseline 評估、24 組各 11 個候選步長的調參都已核對。二次函數延長至 100 步，少樣本迴歸至 50 步，OOD 條件至 60 步。

## 選模與結果

表中迴歸 loss 是半個 MSE。二次函數的訓練目標是四任務、20 個更新後 loss 的平均；少樣本目標是第 10 步 query loss。

| 模型 | outer 更新 | 選定 outer | validation loss | test loss |
|---|---:|---:|---:|---:|
| fewshot-delta-s11 | 600 | 600 | 0.35300386 | 0.417191944 |
| fewshot-delta-s29 | 600 | 600 | 0.351369626 | 0.402702997 |
| fewshot-delta-s47 | 600 | 500 | 0.352987392 | 0.413851142 |
| fewshot-delta-s73 | 200 | 200 | 0.600136587 | 0.673449538 |
| fewshot-gates-s11 | 600 | 400 | 0.318937929 | 0.379154896 |
| fewshot-gates-s29 | 600 | 400 | 0.319413659 | 0.446306625 |
| fewshot-gates-s47 | 600 | 600 | 0.318860018 | 0.351350385 |
| fewshot-gates-s73 | 200 | 200 | 0.390978328 | 3.27670293 |
| fewshot-step-s11 | 600 | 600 | 0.363198973 | 0.408509683 |
| fewshot-step-s29 | 600 | 600 | 0.365288048 | 0.40763476 |
| fewshot-step-s47 | 600 | 600 | 0.364801326 | 0.405413086 |
| fewshot-step-s73 | 200 | 200 | 0.504853811 | 0.539878969 |
| quadratic-delta-s11 | 600 | 500 | 0.0380275338 | 0.039297812 |
| quadratic-delta-s29 | 600 | 600 | 0.00801033707 | 0.00792360232 |
| quadratic-delta-s47 | 600 | 600 | 0.0134055143 | 0.0120537027 |
| quadratic-delta-s73 | 200 | 200 | 0.723716112 | 0.752572243 |
| quadratic-gates-s11 | 600 | 600 | 0.412533198 | 0.409366629 |
| quadratic-gates-s29 | 600 | 400 | 0.120147362 | 0.124986357 |
| quadratic-gates-s47 | 600 | 600 | 0.172579593 | 0.161008591 |
| quadratic-gates-s73 | 200 | 0 | 1.07745453 | 1.20956962 |
| quadratic-step-s11 | 600 | 600 | 0.227446758 | 0.247506885 |
| quadratic-step-s29 | 600 | 600 | 0.227982561 | 0.24810628 |
| quadratic-step-s47 | 600 | 600 | 0.226735873 | 0.246711725 |
| quadratic-step-s73 | 200 | 200 | 0.489890695 | 0.54465433 |

## 長時間回饋如何放大浮點差

獨立 NumPy 初查留下 245 個長軌跡對照及 3 個短軌跡末狀態差異。逐一採另一份 functional Torch float64 前向、保持原始算術順序後，248 個對照全部與保存值相同，最大差為 0。原始差異記錄仍保留，對應原因列於 arithmetic-resolution.json。

具體案例為 quadratic-delta-s11：2,029 個參數，validation 選 outer 500，訓練展開 20 步。第一步 theta 最大差 7.22e−16，第20步為3.40e−11、第40步1.93e−8、第54步首次超過1e−6、第80步1.65e−4、第100步為.19027。第100步的128任務平均 loss，原Torch為.03322554978，NumPy為.03329099087，相差6.5441e−5、約.197%。最大 theta 差出現在 task73、座標9；該任務末 loss 分別為.02732083與.03884997。

把每一步的 gradient 與 loss 輸入固定為原值後，NumPy 的100步 theta 差縮至2.22e−15，末平均 loss 同樣重現。第91個梯度輸入才首次跨 preprocess cutoff，早期分歧已先經回饋逐步放大。這個案例可用來解釋訓練長度之外的數值敏感性；講義正式曲線保留原Torch結果。

## 新種子的兩個負結果

Quadratic Gate 的 validation 三個停點為1.0774545、5.5812286、13.6497601，因此選 outer0。選模規則照實保留這個結果。

Fewshot Gate 選 outer200，validation=.3909783284，test平均=3.2767029335、中位數=.3340313523、標準差=32.45188161。第12個任務 loss=367.5371083，占128任務總 loss 的87.63027%；其餘127任務的描述性均值為.4085107653。正式平均仍使用全部128個任務。

該任務 query loss 從1.02818降至第4步.411264，之後第7步3.99733、第8步16.83637、第9步67.01690、第10步367.53711。50步完整 theta、門值與 query residual 已獨立重算。該任務 support Hessian 最大特徵值6.925101，固定純量SGD的上界2/λmax=.288804。將當步門值固定時，diag(f)−diag(i)H 的譜半徑自第3次更新約1.728起超過1，後面約2.2；完整學習型更新還包含門與狀態對參數的導數。

## Notebook 與解析參考

45格／22程式格／16張PNG的程式與文字輸出完整讀取，零error；原21程式格完整執行後，顯示格33與新增43以固定輸出局部更新、0新增訓練。六個新模型的輸出文字與保存結果相符。原尺寸圖像檢查另隨全文互審完成。

已知生成均值、先驗變異.25、雜訊變異.01時，獨立用8×8 posterior precision解重算128個任務，對照作者6×6 dual公式；query half-MSE為.2674970033。最小範數解為.4795223365。

Notebook fewshot-delta 的原始中央差分 h=1e−5 誤差.000191039已重現；手寫完整梯度與另做 h=2e−6 的五點差分相差1.74e−9。固定輸入的梯度另依其 surrogate 核對。

## 檔案

- 完整数值結果：20261115-twentyseventh-lstm-meta2019-peer-numerical.json
- 每模型主訓練：20261115-twentyseventh-lstm-meta2019-peer-training-*.json
- 每模型固定權重評估：20261115-twentyseventh-lstm-meta2019-peer-evaluation-*.json
- 資料／baseline：20261115-twentyseventh-lstm-meta2019-peer-baselines-data-*.json
- 機制：20261115-twentyseventh-lstm-meta2019-peer-mechanisms-*.json
- 算術差異逐項定位：20261115-twentyseventh-lstm-meta2019-peer-arithmetic-resolution.json
- Notebook／尾端診斷：20261115-twentyseventh-lstm-meta2019-peer-notebook-tail.json

此處為數值互審。全文來源、正文、題目與原尺寸圖像另接續審讀。
