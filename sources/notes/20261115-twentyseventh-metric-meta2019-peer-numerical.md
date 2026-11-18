# Metric-based Meta Learning 2019：獨立數值互審

狀態：passed。Reviewer：/root/resume_transfer_peer_rl18。

共核算 **16 個模型、16,000 次 Adam 更新、72,127 組比較、515,414,896 個數值**。未解決差異 0 項。

## 覆蓋範圍

| 輸出 | 模型 | 更新 |
|---|---:|---:|
| 主實驗：Siamese／Prototype／Concat Relation，seed 17、29、43 | 9 | 10,800 |
| Relative 追加，seed 17、29、43 | 3 | 3,600 |
| Notebook 四方法，seed 73 | 4 | 1,600 |

全部 176 個驗證停點、每點兩種 shot，以及 selected／final 的四種測試條件都已重算。各狀態的 1,623×20×32 全影像嵌入、原生 head 與替換 readout 均有逐值對照。Notebook 已讀完 43 格、21 程式格和全部文字輸出；15 張圖的原尺寸視讀由作者與根代理處理。

## 逐步更新如何核對

用獨立 NumPy 程式重寫卷積前向、卷積反向、三層 encoder 與四種比較 head。每一步以保存的更新前參數和 episode 資料重算 loss、完整梯度及範數；Adam 另外從保存梯度重建動量、偏差修正和下一組參數。程式未匯入作者的訓練實作。

所有 Adam 更新通過；最大參數差 6.22414360052e-08。資料抽樣也從 seed 重新產生，800／164／659 類完全分開，每個 episode 的 support 與 query 圖片互斥。

## 45 個近零分支

最初雙精度 NumPy 重算有 45 個梯度差異，全部位於絕對值或 ReLU 的零附近。逐項保留步數、節點、座標、雙精度值及原 float32 值；依原 float32 計算順序重建前向與反向後，45 份完整梯度和保存值逐值相同。手寫 NumPy 導數固定到實際啟用分支後，也全部通過原門檻。

例如 relative seed 17 的第 94 步，絕對差的雙精度值為 3.5747×10⁻⁷，原 float32 算成 0；seed 29 第 212 步為 −3.1133×10⁻⁷ 對 0。relative seed 43 第 879 步則在 head ReLU 兩側。原始訓練報告保留初次旗標，解決依據完整存於 -peer-float32-paths.json。

## 評估與對照實驗

所有保存分數的 argmax、每題 NLL、每個 episode 準確率、樣本標準差及選模結果均對上。雙精度前向與原 float32 的極小分差可能改變並列最高分的先後；各筆分差都在實測捨入範圍內，沒有穩定分差下的分類不一致。

另核算每類 1–5 張支援圖、類內反轉、類別重排、全部支援圖重複、嵌入類內／類間分散、直接像素 prototype、未訓練 encoder，以及同一批 episode 的成對差值。這部分 1,023 組／28,793,270 值通過。

## 值得保留的結果

原 Concat Relation 三組末態都接近常數分數 r=0.2。同一 episode 的全部 query 都選同一類，測試 MSE 約 0.160002。對常數分數族，L(r)=0.2(r−1)²+0.8r²=(r−0.2)²+0.16，這正好解釋該平台。

Relative 追加同時把支援加總改成平均，並把 head 輸入改成絕對差與逐項乘積。它是兩項改動一起比較，三組原 Relation 結果完整保留。

| Notebook seed 73 | 選中更新 | 5-way 5-shot 測試準確率 |
|---|---:|---:|
| siamese | 100 | 0.68416 |
| prototype | 400 | 0.84864 |
| relation | 100 | 0.20000 |
| relative | 400 | 0.81712 |

Prototype 的支援分支梯度、共享 Siamese 梯度、單位向量 Jacobian、FCE 的全部讀取狀態、triplet 三種負例、Hoffer 目標、Sphere／AM／Arc 邊界及 hallucinator 梯度也已獨立核算。機制共 127 組／4,374 值，最大差 7.3125×10⁻¹¹。

## 檔案

- canonical：sources/notes/20261115-twentyseventh-metric-meta2019-peer-numerical.json
- 逐步：20261115-twentyseventh-metric-meta2019-peer-training-*.json
- 評估：20261115-twentyseventh-metric-meta2019-peer-evaluation-*.json
- 分支：20261115-twentyseventh-metric-meta2019-peer-float32-paths.json
- 資料、機制、分析與 Notebook：20261115-twentyseventh-metric-meta2019-peer-{data-protocol,mechanisms,analysis,notebook}.json

數值原稿與訓練輸出保持目前版本。本報告計數是比較次數，重複評估同一數值會各自計入；45 次分支補核與 pilot 另列，未加進主計數。
