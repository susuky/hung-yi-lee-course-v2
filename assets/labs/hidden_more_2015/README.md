# Hidden More 2015：CCCP 與隱藏結構模型

## 開啟 Notebook

在解壓後的專案根目錄執行：

    python -m pip install -r assets/labs/hidden_more_2015/requirements.txt
    python -m jupyterlab

開啟：

- notebooks/20261122-hidden-more-2015-cccp.ipynb：16 組例子，區塊特徵、IoU、兩種凸上界、不同起點、三輪完整 QP 與工作集合。
- notebooks/20261122-hidden-more-2015-extensions.ipynb：8 組例子，Max／Sum、HCRF 梯度與 Hessian、Perceptron、後驗溫度、DC 分解及同分停滯。

修改前段 CONFIG，執行 Run All。兩本都能從專案根目錄或 notebooks 目錄開啟。全部例子的輸出、隱藏型態與座標從 0 起算；原課動畫的指派表保留原畫面的 1-based 編號。

## 直接執行

    python assets/labs/hidden_more_2015/run_notebooks.py all
    python assets/labs/hidden_more_2015/run_notebooks.py cccp
    python assets/labs/hidden_more_2015/run_notebooks.py extensions

Runner 使用呼叫它的 Python 啟動 kernel。也可傳入 --notebook、--output 與 --workdir 指定另一份 Notebook、輸出路徑及工作目錄。

## 參數

| 參數 | 用途 |
|---|---|
| weights、bad_weights | 單筆候選的四個權重 |
| single_C | 單筆正則化目標的 hinge 係數 |
| scalar_C | 一維非凸例子的 hinge 係數 |
| positive_start、negative_start | 一維例子的兩個初始值 |
| four_C、initial_four | 四筆 CCCP 例子的係數與四維初始權重 |
| hcrf_scores | 兩個輸出、兩個隱藏型態的 2×2 分數 |
| perceptron_weights、perceptron_eta | 兩維 Perceptron 權重與更新倍率 |
| temperatures | 正確輸出內隱藏後驗的正溫度 |
| dc_quadratic | x^4 − a x^2 的正係數 a |

兩本顯示各自使用的參數。四筆例子的全表特徵列在 Notebook 中，也保存在 data.json。初始完成型態與後續輪數會隨設定改變。

## 每輪輸出

預設目錄：

- runs/hidden-more-2015-cccp/
- runs/hidden-more-2015-extensions/

run_results.json 保存當次全部參數與 24 組結果；all-fields/ 保存各組逐欄位 CSV；tables/ 保存 Notebook 實際顯示的每張資料表；figures/ 保存同輪 PNG 與圖說 manifest。inventory.json 列出全部當次檔名。重新執行會更新同名輸出；要保留兩輪比較，可更換 OUTPUT_NAME 或先另存上一輪。

QP 表以 D = 正確分支特徵 − 候選特徵，residual = D·w + slack − margin。另列每條限制的對偶乘子與完整 primal／dual 結果。same-score 容差為 1e−10，依固定表格順序選第一個候選。

## 計算與來源

hidden_more_examples.py 是固定數值核心；notebook_examples.py 依 CONFIG 重算各組；notebook_tables.py 輸出表格與 CSV；notebook_views.py 由本次結果製圖。results.json 保留講義預設算例；Notebook 的結果另存 runs。

原稿位於 sources/pdf/mlds2015-spring-hidden-more-v3.pdf 與 sources/pptx/mlds2015-spring-hidden-more-v3.pptx。四筆數值特徵是本講義選定的教學資料，原課動畫指派另以時間與頁碼列出。
