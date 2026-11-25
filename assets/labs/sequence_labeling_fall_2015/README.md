# Sequence Labeling：同一句話，四種訓練方式

先開已執行的 [預設 Notebook](../../../notebooks/20261123-sequence-labeling-fall-2015.ipynb) 或 [改參數 Notebook](../../../notebooks/20261123-sequence-labeling-fall-2015-custom.ipynb)。表格與圖片已保留，從上往下讀即可看到每一步。

預設版用 John saw the saw 串起 HMM、CRF、structured perceptron 和 structured SVM。前半部展開原課算例與 12 組教學算例；後半部把同一批十句語料真的跑完，保留每個詞的機率、每一維梯度和每次參數更新。CTC 另外把全部對齊路徑列出來。

## 直接看結果

| 內容 | 預設版 | 改參數版 |
| --- | --- | --- |
| 完整輸入 | [data.json](runs/default/data.json) | [data.json](runs/custom/data.json) |
| 全部數值與訓練歷程 | [results.json](runs/default/results.json) | [results.json](runs/custom/results.json) |
| 28 張 CSV 的索引 | [tables.json](runs/default/tables.json) | [tables.json](runs/custom/tables.json) |
| 每一維更新 | [CSV](runs/default/tables/training-every-weight-update.csv) | [CSV](runs/custom/tables/training-every-weight-update.csv) |
| 每句話的完整梯度 | [CSV](runs/default/tables/training-every-example-gradient.csv) | [CSV](runs/custom/tables/training-every-example-gradient.csv) |

預設版 28 張表共 7,111 列；改參數版共 8,695 列。每版另有七張圖，Notebook 也嵌入相同圖片。完整結果保留未四捨五入的 float64 數值。

## 從哪裡改

Notebook 的 OVERRIDES 儲存格可直接改數字。命令列也接受 [custom-overrides.json](custom-overrides.json)：字典逐層合併，陣列整段替換。

| 參數 | 改動後看哪裡 |
| --- | --- |
| mini.observations / gold | 全路徑分數、Viterbi、forward-backward、gold 機率與導數 |
| mini.weights | 每一維依 emission、transition、start、end 排列；對照 feature_names |
| mini.eta / lambda | 同一個起點做一次 CRF、perceptron、SSVM 更新 |
| mini.forbidden_edges | 把指定轉移設為負無限大，再重算可行路徑與 Z |
| training.train / validation / focus | 三種更新方法共用訓練語料，另列驗證句與觀察句 |
| training.smoothing | HMM 的每一格加上 alpha；transition 的分母包含 end |
| training.epochs / learning_rates / lambda | 完整批次的平均資料梯度，CRF 與 SSVM 再加 L2 |
| ctc.probabilities / targets | 每一列是一個時刻，欄序為 blank、A、B；列和為 1 |
| hybrid.posterior / prior | 看 posterior / prior 如何改變 HMM 的局部分數 |
| objectives | 觀察機率乘積、NLL、逐句錯誤平均與逐詞錯誤平均的差別 |

這份已執行的改參數版把小鏈延長成四格、改十二維權重、改禁用邊與步長，把 CTC 延長成四個時刻，並換了觀察句及 HMM 平滑量。小鏈因此從 8 條變成 16 條路徑；CTC 從 27 條變成 81 條路徑。

## 重跑

在專案根目錄執行：

~~~text
python -m pip install -r assets/labs/sequence_labeling_fall_2015/requirements.txt
python assets/labs/sequence_labeling_fall_2015/run_experiments.py --output assets/labs/sequence_labeling_fall_2015/runs/my-run
python assets/labs/sequence_labeling_fall_2015/run_experiments.py --overrides assets/labs/sequence_labeling_fall_2015/custom-overrides.json --output assets/labs/sequence_labeling_fall_2015/runs/my-custom
~~~

完整輸入可以用 --data 指向另一份 JSON。輸出資料夾含 data.json、results.json、tables.json、tables/ 和 figures/。重跑時同名結果會更新；想保留多次實驗就換 output 名稱。

要把 Notebook 儲存格重新執行並存回：

~~~text
python assets/labs/sequence_labeling_fall_2015/run_notebook.py --input notebooks/20261123-sequence-labeling-fall-2015.ipynb --output notebooks/my-sequence-run.ipynb
~~~

執行器使用這次命令的 Python 環境啟動 Notebook，開頭會印出實際 Python 路徑。兩版均已執行 12 個程式儲存格，保留 22 個結果與 7 張圖。

## 這次真的學到了什麼

十句訓練語料的 HMM 起點已把詞性判對。三種判別式更新共用這一組 log 參數，所以起點完全相同。

| 預設版模型 | 有資料梯度的輪數 | 有 L2 梯度的輪數 | John saw the saw 正解份額 | 驗證句平均 NLL |
| --- | ---: | ---: | ---: | ---: |
| HMM | 0 | 0 | 0.830003 | 0.144365 |
| CRF | 25 | 25 | 0.835372 | 0.141247 |
| Perceptron | 0 | 0 | 0.830003 | 0.144365 |
| SSVM | 0 | 25 | 0.816082 | 0.157735 |

四個模型在這四句驗證語料的逐詞錯誤率都為零。Perceptron 的最佳序列已是正解，資料更新停在零；CRF 還會把正解特徵和整個分布的期望特徵拉近。這次 SSVM 的 margin 條件也已滿足，25 輪只留下 L2 收縮；分數差距縮小，正解份額從 0.830003 降到 0.816082。

圖上的 normalized-score NLL 把每個模型的路徑分數取 exp 後，以所有路徑的和正規化。CRF 直接以這項 NLL 訓練；perceptron 與 SSVM 的表格同時保留各自的資料目標，方便對照「目標變好」和「正解份額變大」何時一致。改參數版也保留全部 18 輪，讀者可以換語料或平滑量，觀察開始誤判或 margin 不足時的資料梯度。

逐步結果中，理論為零的 hinge 或 perceptron loss 偶爾會顯示約 −10⁻¹⁵。DP 與特徵內積的加總順序造成這個浮點殘差；對應的特徵差與更新量都是零。

## 程式與計算約定

- [sequence_core.py](sequence_core.py)：通用特徵、log-space DP、全路徑枚舉、HMM 計數、三種更新、神經梯度與 CTC。
- [run_experiments.py](run_experiments.py)：組合輸入、執行、匯出 CSV 和完整 JSON。
- [sequence_figures.py](sequence_figures.py)：從實際結果畫七張圖。
- [notebook_tools.py](notebook_tools.py)：完整顯示表格與圖，不截掉路徑或梯度座標。

HMM 以出現次數估計 start、emission、transition/end。三種判別式方法以 HMM 的 log 參數起跑，每輪使用十句話的平均資料梯度；CRF 與 SSVM 的 L2 套在全部參數上，perceptron 不加 L2。SSVM 的 task loss 是每句錯誤詞數除以句長。候選分數相差在 10⁻¹² 以內時，依標籤索引的字典順序選最早路徑。

Forward-backward 的 beta 包含結尾分數，排除當格 unary；edge marginal 保留前一標籤與當前標籤兩個索引。CTC 先合併連續重複，再移除 blank；target forward 的跳兩格轉移只開給非 blank 且與前兩格不同的標籤。

## 回查講義與原始數值

[原課 PDF](../../../sources/pdf/mlds2015-sequence-v4.pdf)、[12 組固定數值](../../../sources/notes/20261123-sequence-labeling-fall-2015-full-fixed-numerics.json)、[固定數值的獨立覆算](../../../sources/notes/20261123-sequence-labeling-fall-2015-full-independent-fixed-numerics-review.json)、[本實作逐項對照](../../../sources/notes/20261123-sequence-labeling-fall-2015-full-lab-fixed-values-review.json)。
