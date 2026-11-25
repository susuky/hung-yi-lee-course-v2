# 結構化學習：48 組完整算例

本包對應 2015 秋季的 Structured Introduction、Structured Linear Model、Structured SVM 三堂課。共用數學 Notebook 分成 12／12／24 組，每組保留完整輸入、候選、動態規劃、梯度、更新與原表。

## 開始

在包的根目錄執行：

    python -m pip install -r assets/labs/structured_fall_2015/requirements.txt
    python assets/labs/structured_fall_2015/run_notebook.py --input notebooks/20261123-structured-fall-2015-math.ipynb

自訂版：

    python assets/labs/structured_fall_2015/run_notebook.py --input notebooks/20261123-structured-fall-2015-math-custom.ipynb

也可用 Jupyter 開啟同一份 Notebook，依序 Run All。Runner 可從其他工作目錄用絕對路徑呼叫；相對的 input 預設從解壓根目錄解析。--output 可指定執行後的 Notebook 檔，--workdir 可指定 kernel 工作目錄，--timeout 為每格秒數。

## 修改參數

Notebook 的 OVERRIDES 逐層覆蓋 data.json。改動 RUN_NAME 便會另存一次實驗。每組完整輸入會在輸出表再次呈現，包括機率、網路權重、summary budget、NMS 門檻、C、loss matrix、prior 與步長。

預設輸出：assets/labs/structured_fall_2015/runs/math-default/
自訂輸出：assets/labs/structured_fall_2015/runs/math-custom/

兩版各產生 data.json、results.json、48 個 tables manifest、1,109 份 CSV 與 24 張 PNG。CSV 數量會隨輸入結構改變。all-values.csv 使用 path/value 保留全部葉節點；逐表 CSV 的巢狀資料用完整 JSON 字串序列化。圖像由當次 results.json 產生。Notebook 所有長表均完整保留，可展開與橫向捲動。

## 計算規則

- float64；候選依輸入或字典序排列。
- 最大值差在 1e-12 以內時，選第一個候選。
- 框座標 [x0,y0,x1,y1) 採連續面積；IoU 沒有額外 +1。
- NMS 僅在 IoU 嚴格大於設定門檻時移除候選。
- 線性鏈參數依 emission(K×F)、transition(previous,current)、start、end 排列。
- n-slack 的目標為 0.5||w−prior||²+sum_n C_n ξ_n。
- one-slack 使用平均特徵與平均 loss，C_one=N·C_n。
- 小型 QP 枚舉活躍面；完整限制、乘數與 KKT 都留在結果中。

## 檔案

structured_core.py：通用計算。
structured_examples.py：重建全部 48 群，支援 --output 與 --data。
notebook_math_tools.py：完整表格、CSV 與下載連結。
notebook_math_figures.py：24 張圖，build(result, output_dir, data=None)。
run_notebook.py：實際執行 Notebook。
data.json／results.json：原始凍結輸入與結果。
sources/pdf 與 sources/papers：Notebook 所引用的原課與原典 PDF。

歷史原表保留各自版本、資料集、前端特徵與更新範圍。origin 欄區分原課數字、原表與新增的教學輸入。
