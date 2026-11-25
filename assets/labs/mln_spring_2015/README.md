# Markov Logic：2015 春季完整實驗

三本 Notebook 對應邏輯與世界機率、推論與權重學習，以及規則搜尋／關係分群／遷移／共指。每本都有已執行的預設版與自訂版，表格、圖與完整中間值均已保存。

## 開啟與執行

在解壓後的專案根目錄安裝套件：

~~~bash
python -m pip install -r assets/labs/mln_spring_2015/requirements.txt
python -m jupyterlab
~~~

開啟 notebooks 內相應的檔案，修改前段參數格，選擇 **Run All**。

| 內容 | 預設 Notebook | 自訂 Notebook | 計算群 |
|---|---|---|---|
| 邏輯、grounding、世界分布、logistic、CNF 與負權重 | 20261122-mln-spring-2015-foundations.ipynb | 20261122-mln-spring-2015-foundations-custom.ipynb | 01–06 |
| Gibbs、MC-SAT、slice、完整／條件／隱變數 likelihood、pseudo-likelihood | 20261122-mln-spring-2015-inference.ipynb | 20261122-mln-spring-2015-inference-custom.ipynb | 07–16 |
| 規則搜尋、MRC、KL、predicate mapping、共指與原研究表 | 20261122-mln-spring-2015-discovery.ipynb | 20261122-mln-spring-2015-discovery-custom.ipynb | 17–24 |

也可在專案根目錄使用命令列。runner 會清除輸出、執行全部程式格，將結果保存回指定 Notebook：

~~~bash
python assets/labs/mln_spring_2015/run_notebook.py --input notebooks/20261122-mln-spring-2015-foundations.ipynb
python assets/labs/mln_spring_2015/run_notebook.py --input notebooks/20261122-mln-spring-2015-inference.ipynb
python assets/labs/mln_spring_2015/run_notebook.py --input notebooks/20261122-mln-spring-2015-discovery.ipynb
~~~

執行自訂版時，把檔名換成對應的 -custom.ipynb。加上 --output 可另存已執行的 Notebook，例如：

~~~bash
python assets/labs/mln_spring_2015/run_notebook.py --input notebooks/20261122-mln-spring-2015-discovery-custom.ipynb --output notebooks/discovery-my-run.ipynb
~~~

## 本輪結果放在哪裡

參數 OUTPUT_NAME 決定資料目錄：

~~~text
assets/labs/mln_spring_2015/runs/OUTPUT_NAME/
  run-results.json
  notebook-settings.json
  csv/
  figures/
    manifest.json
~~~

保存的六輪名稱為 foundations-default、foundations-custom、inference-default、inference-custom、discovery-default、discovery-custom。同名重新執行會更新該目錄；比較兩輪時，先改 OUTPUT_NAME，再另存 Notebook。

每張顯示表都有同名 CSV。CSV 保存 17 位有效數字，畫面中的表格通常顯示 9 位有效數字。各組的 all-values.csv 將 JSON 的完整中間值依路徑列出。Discovery 的 23_all_steps_all_partitions.csv 另列每個更新時點、全部 52 個配置的分數與機率；預設 81 個狀態共 4,212 列，自訂 46 個狀態共 2,392 列。

## 可以改哪些輸入

Foundations 可改兩個規則權重、logistic 的特徵與係數、CNF 對照權重與負公式權重。原課兩人例固定使用 F(A,B)、H(A)、H(B)、R(A)、R(B) 五個 atoms；完整分布有 32 個世界，給定 F(A,B)=H(A)=1 後有 8 個世界。

Inference 的參數格列出取樣、強等式、slice、高度與梯度示範的本輪設定。圖表由同一輪結果重畫，完整轉移矩陣、平穩分布、正負相期望與更新前後目標都可在 CSV 查閱。

Discovery 可改八個世界的多重度、L2 與規則長度成本、18 個 ground triples、平滑量、分群目標係數、clique 計數與 Dirichlet 平滑、共指起始權重、步長和更新次數。Newton 在梯度最大絕對值小於 2×10⁻¹¹，或完成 80 次更新時停止；表中保留各步梯度與實際步長。自訂版的等價規則候選跑到 80 次上限，最後梯度最大絕對值約 5.62×10⁻¹¹。

五個 mention 的共指例明列完整輸入與 52 個分群；合法集合有 4 個配置。P_U 使用全部 52 個配置的分母，P_U_given_allowed 使用合法集合的分母。目標為合法總機率的對數，訓練段再扣除 L2。

## 原研究結果的讀法

第 24 群保存 Poon 與 Domingos 原論文的 MUC-6、ACE-2 結果與三個 UW-CSE 來源版本。這些原表隨 Notebook 原樣重畫，數字與來源設定都列在表旁。

MLN-1 每份文件各自估權，MLN-30 將 30 份文件共同估權；後續依序加入 parser head、apposition、predicate nominal。MUC-6 實驗提供真正的 mention 範圍，以未標共指關係的測試文件學習。M&W 的 precision／recall 原表未提供：CSV 留空，顯示表用 NaN。gain_points 是 F1 百分點差。

三個版本的 UW-CSE 資料規模分開保存。CSV 空欄與畫面 NaN 表示該來源未以同一欄位提供數字。

## 檔案入口

- data.json：24 群固定輸入與原研究表。
- results.json：講義使用的固定數值。
- mln_core.py、mln_examples.py：模型、列舉、取樣矩陣與梯度計算。
- notebook_tools.py、inference_tools.py、discovery_tools.py：Notebook 表格與圖。
- figures/foundations、figures/inference、figures/discovery：講義採用的預設圖。
- notebooks/：六份已執行 Notebook，位於專案根目錄下。
- sources/pdf/mlds2015-spring-mln-v3.pdf 與對應 PPTX：77 頁原稿與備註。
- sources/video/legacy-mlds2015-spring-original-l026-1.mp4：完整原片。
- sources/papers/ 與 sources/notes/：原典、逐頁對照與計算閱讀紀錄。
