# 選句摘要與隱藏分段：講義實驗

原課是李宏毅 2015/05/08 的「Structured SVM + Hidden Information (Summarization)」。本包包含完整講義、原稿與原片、五份方法原典、逐步算例、十二篇文件的訓練結果，以及可修改參數的 Notebook。

## 開啟與執行

將 `summarization-hidden-2015-full-lab.zip` 解壓，保留整個目錄結構。從解壓後的根目錄安裝套件：

```bash
python -m pip install -r assets/labs/summarization_hidden_2015/requirements.txt
```

在 JupyterLab 開啟 `notebooks/20261122-summarization-hidden-2015.ipynb`，執行 **Run All**。已執行的預設本有 43 格、21 個程式格與 14 張圖；每個表格保留全部候選與中間值。

`notebooks/20261122-summarization-hidden-2015-custom.ipynb` 保留一輪自訂設定。兩本的 `OUTPUT_NAME` 分別為 `default` 和 `author-custom`。

命令列也能執行整本：

```bash
python assets/labs/summarization_hidden_2015/run_notebook.py
```

另存一份執行結果：

```bash
python assets/labs/summarization_hidden_2015/run_notebook.py --input notebooks/20261122-summarization-hidden-2015.ipynb --output notebooks/20261122-summarization-hidden-2015-rerun.ipynb
```

已執行 Notebook 保留在 `notebooks/` 這一層，來源與 CSV 的相對連結會指向包內檔案。

## 修改哪些參數

Notebook 前段的參數格直接定義 `EXAMPLE`、`TRAINING` 與 `OUTPUT_NAME`。

| 設定 | 用途 |
|---|---|
| `EXAMPLE.mmr_alpha` | MMR 重要性與最大重複度的權衡 |
| `EXAMPLE.mmr_limit` | MMR 選取句數 |
| `EXAMPLE.redundancy_penalty` | 全域句對模型的重複扣分係數 |
| `EXAMPLE.purity_bits` | 原課 purity 算例的七句選句位元 |
| `EXAMPLE.C`、`cccp_rounds` | 三篇固定算例的 QP 權衡與交替更新輪數 |
| `TRAINING.C_values` | 十二篇文件實驗的候選 C 清單 |
| `TRAINING.binary_steps`、`binary_eta`、`binary_l2` | 逐句 logistic 分類的更新次數、步幅與正則化 |
| `TRAINING.minimum_cluster_length`、`maximum_cluster_length` | 合法段落的句數範圍 |
| `TRAINING.budget` | 摘要詞數上限；資料中的每句有四詞 |
| `TRAINING.salience_scale` | 每句的第一個特徵 salience 的縮放倍率 |
| `OUTPUT_NAME` | 本次輸出的資料夾名稱 |

修改後重新執行 Run All。圖表、所有 QP、候選比較、模型重訓與測試選句會一起更新。沿用同一個 `OUTPUT_NAME` 會更新該目錄；比較多輪時，替每輪取不同名稱。

## 本次結果在哪裡

每次執行輸出到：

```text
runs/summarization-hidden-2015/OUTPUT_NAME/
```

| 檔案／目錄 | 內容 |
|---|---|
| `examples.json` | 13 組小算例的完整輸入、狀態、候選與答案 |
| `training/results.json` | 十組候選、驗證選模、三個重訓模型與完整軌跡 |
| `run_results.json` | 本次兩部分結果 |
| `similarity-comparison.json` | 原典平均 cosine 與自訂 cosine-to-mean 的逐步比較 |
| `figures/` | 本次 14 張圖與尺寸清單 |
| `csv/` | 28 份完整數值與文字資料表 |
| `csv-manifest.json` | 每份 CSV 的檔名與列數 |

CSV 使用 `path / value / type` 三欄；例如 `trace[1].qp.weights[0]` 指向第 2 次 QP 的第一個權重。每個陣列位置都有獨立一列，能沿 JSON 的層級追到原值。

原表機器欄名的精確讀法：

- `hidden_no_inclusion`：移除 inclusion completeness 的「整段全選／整段全不選」兩項，但保留 consecutiveness。
- `inclusion_effect`：完整模型減去上述模型的分數。

Notebook 的顯示表與圖使用 `without completeness`／`completeness_effect`，數值與保存欄位逐項相同。

## 十二篇文件的實驗

`data.json` 列出十二篇人工明定的短文件，每篇四句；所有句子、字詞、salience、位置、topic 向量與人工選句都在檔內。前八篇用於訓練，接著兩篇選模型，最後兩篇用於測試。三種方法是逐句 logistic 排序、整組 Structured SVM，以及帶隱藏連續分段的模型。

候選以驗證 ROUGE-1 F1 選定；同分按事先列出的順序選取。選定設定後，用訓練加驗證的十篇重新訓練，再產生測試摘要。

本實驗的文件相似度採 `cos(topic_i, mean_topic)`。Shiang 等人原文採每句與文件內所有句子的 cosine 平均。Notebook 與講義直接列出兩種定義、全部分數與 MMR 選句順序。

固定教學設定的保存結果位於：

```text
assets/labs/summarization_hidden_2015/results.json
assets/labs/summarization_hidden_2015/training/results.json
```

Notebook 的新結果寫入 `runs/`。也可直接以預設設定重訓十二篇文件：

```bash
python assets/labs/summarization_hidden_2015/train_experiment.py --out runs/summarization-hidden-2015/manual-training
```

## 原始資料與閱讀

原稿 PDF／PowerPoint 位於 `sources/pdf/`、`sources/pptx/`；完整原片位於 `sources/video/`。原研究表格來自 Shiang 等人（2013）的臺大課程錄音實驗，講義保留六種方法的 36 個表值，以及全選／全不選特徵的消融設定。

五份原典涵蓋 2012 Structured Summarization、2013 隱藏分群摘要、McDonald 的全域推論、MMR、ROUGE。對應 PDF 在 `sources/papers/`，原頁圖與原片關鍵幀則位於 `assets/primary/`、`assets/frames/`。

講義、Notebook、原稿圖及每份計算結果都有相互連結。
