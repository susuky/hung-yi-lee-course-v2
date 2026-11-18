# MAML 2019 獨立數值互審

**通過。16 個模型、48,000 次外層 Adam 更新，合計 195,068 組／335,472,438 個數值比較，待解差異 0。**

主實驗 12 組及 Notebook 新 seed 73 的 4 組皆已核算。作者權重、訓練輸出和 Notebook 輸出保留；互審新增訓練次數為 0。

## 核算範圍

| 項目 | 已完成內容 |
|---|---|
| 資料與起點 | 四 seed 的振幅、相位、support/query 點、初始 1,761 參數，以及 dev/test 任務按 RNG 規格重建。 |
| 48,000 次外層更新 | 保存權重逐次重算 loss、手寫反向梯度、MAML Hessian–向量乘積、FO/Reptile 更新、gradient norm、Adam 更新及 moments。 |
| 選模 | 16 × 31 停點，共 496 個 dev 分數；每個停點先做一次 support SGD，再算 101 點 query grid MSE，包含第零步、同分取最早。 |
| 新任務適應 | selected/final 的 dev/test 全部 0、1、5、10、32 步權重與預測；相鄰保存停點間重播 SGD，保存權重各自重算前向、support/query MSE。 |
| 統計與圖表 | 每任務 MSE、平均、中位數、樣本 SD、三 seed 平均與 SD；93 個 pooled 未適應 dev 停點、逐任務配對與首步梯度夾角。 |
| 機制 | tanh 解析 Jacobian/Hessian、梯度內積、MAML/FO/Reptile Taylor、五步 Adagrad 累積量導數、六停點 MSL、ReLU 二參數 Hessian、相位母體平均。 |
| Notebook | 43 格全文與文字輸出已讀，21 code 按序執行、15 PNG、0 error；三個 float64 座標差分已獨立重算。 |

主核算使用 NumPy 手寫前向、反向及 directional Hessian–vector product。float32 差異另以獨立 Torch 前向重現運算次序，再把相同 activation 交給手寫 NumPy 導數比對；沒有 import 作者程式。

## 10 處浮點差異

初輪主實驗留下 9 處、Notebook 1 處差異；原始報告保留。全部按原 float32 次序重播後，與保存值的最大差為 0。相同 activation 上的 NumPy 手寫梯度最大差為 3.8147×10⁻⁶。

| 位置 | 第一個分支或累積差的具體對照 |
|---|---|
| 17/maml/selected/dev/10to32/sgd | 適應第 31 步；support 第二層 [11, 6, 30]：NumPy z=1.192092896e-07，Torch z=0。 |
| 17/maml/final/dev/10to32/sgd | 適應第 31 步；support 第二層 [11, 6, 30]：NumPy z=1.192092896e-07，Torch z=0。 |
| 17/fomaml/selected/dev/10to32/sgd | 適應第 30 步；support 第二層 [25, 5, 30]：NumPy z=-1.788139343e-07，Torch z=5.960464478e-08。 |
| 17/fomaml/final/dev/10to32/sgd | 適應第 30 步；support 第二層 [25, 5, 30]：NumPy z=-1.788139343e-07，Torch z=5.960464478e-08。 |
| 29/maml/final/test/10to32/sgd | 適應第 14 步；support 第二層 [227, 7, 9]：NumPy z=0，Torch z=1.788139343e-07。 |
| 29/reptile2/selected/dev/1to5/sgd | 適應第 2 步；support 第二層 [85, 5, 38]：NumPy z=5.960464478e-08，Torch z=0。 |
| 43/fomaml/2900/outer_gradient | support 第二層 [7, 0, 20]：NumPy z=-3.725290298e-09，Torch z=2.048909664e-08。 |
| 43/reptile2/655/outer_gradient | query_after_one 第二層 [2, 6, 6]：NumPy z=1.490116119e-08，Torch z=0。 |
| 43/reptile2/selected/dev/10to32/sgd | 22 次更新分支皆相同；參數差從 5.96×10⁻⁸ 累積至 9.2566×10⁻⁵，逐步參數、梯度與 activation 距零值均已保存。 |
| 73/reptile2/2113/outer_gradient | support 第二層 [6, 9, 34]：NumPy z=0，Torch z=1.043081284e-07。 |

outer 索引從 0 起算，索引 2900 即第 2901 次更新的梯度。初輪檔案的 differences_to_resolve 描述當時狀態；本 canonical 與 precision-resolution 報告記錄完成定位後的通過判定。

## 實際結果

| 方法 | 主三 seed 一步 test MSE | 32 步 test MSE |
|---|---:|---:|
| 完整 MAML | 1.768211 | 0.969761 |
| FOMAML | 3.023015 | 2.050532 |
| 兩步 Reptile | 3.625839 | 4.009065 |
| 共同訓練 | 4.127095 | 4.713885 |

共同訓練依 dev 選到 seed 17/29 的第 100 次、seed 43/73 的第 0 次。selected 與 final 均保留。Notebook seed 73 的 MAML 一步 test MSE 為 2.686924，獨立列出，沒有併入原三 seed 平均。

完整相位週期的零預測器母體 MSE 為 4.2516666667。五步 Adagrad 完整外層梯度與 FO 相差 norm 0.2777667，切斷 accumulator 導數相差 0.1561462。六停點 MSL 值 0.98674492，最後停點值 0.98465348；解析導數與獨立差分一致。

## 詳細紀錄

- 20261115-twentysixth-maml2019-peer-main-numerical.json：145,962 組／223,467,138 值。
- 20261115-twentysixth-maml2019-peer-notebook-numerical.json：48,654 組／74,489,046 值。
- 20261115-twentysixth-maml2019-peer-mechanisms-numerical.json：251 組／3,296 值。
- 20261115-twentysixth-maml2019-peer-precision-resolution.json：155 組／37,512,822 值。
- 20261115-twentysixth-maml2019-peer-notebook-extras.json：46 組／136 值。

這份完成獨立數值互審；影片、正文、來源頁碼及採用圖片的全文互審由根代理接續。
