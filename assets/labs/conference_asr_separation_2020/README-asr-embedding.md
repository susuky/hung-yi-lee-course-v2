# 詞向量如何加入語音辨識

先開 `notebooks/asr-word-embedding-2020.ipynb`，從上到下執行。改參數版是同目錄的 `asr-word-embedding-2020-custom.ipynb`。兩本的參數都集中在 `CONFIG`，輸入、完整中間表、所有梯度與四張圖會一起更新。

需要 Python、NumPy、Matplotlib 與 Jupyter。從解開後的資料夾啟動 Jupyter，保留 `notebooks`、`assets`、`sources` 的相對位置。原論文連結放在第一格。

E01／E02 使用同一個 decoder 狀態，分別練普通交叉熵加向量正則，以及融合機率加向量正則。每次更新六個參數張量的全部 29 格；固定詞表 E 與狀態 h 保持原值。傳回 h 的兩路梯度另列，方便接到更前面的 decoder。

E03 比較線性機率融合與 log 機率加權，列出所有候選直線交點。E04 列完九條兩 token 句子，再實際跑 beam 1、2、3。E05 讀原論文的 WER 表；改參數版選不同的起點與候選。E06 計算輸出頭參數、固定詞表容量，以及每 token 的 dense 乘加。

`asr-embedding-equations.md` 列出完整方程與排序規則。`asr_embedding.py` 負責數值，`asr_embedding_display.py` 展開表格與解釋，`asr_embedding_plots.py` 畫圖。輸入及固定結果存於 `asr-embedding/inputs-*.json`、`results-*.json`；Notebook 實際執行結果另存 `results-notebook-*.json`，圖放在 `asr-embedding/figures/`。
