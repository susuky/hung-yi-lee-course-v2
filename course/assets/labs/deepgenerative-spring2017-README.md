# 2017 生成模型實作包

先解壓整個 ZIP，再開 notebooks/20261121-deepgenerative-spring2017.ipynb。Notebook 已附執行輸出，Run All 會重算 14 組算例、重算 best checkpoint 的 test NLL、兩個 baseline，再使用新的 seed 生成四張補圖。

## 安裝與開啟

本次實際執行環境是 Python 3.12.14、NumPy 2.5.4、PyTorch 2.15.0+cpu。從解壓後的根目錄執行：

    python -m pip install numpy torch matplotlib nbformat nbclient ipykernel jupyterlab
    python -m jupyterlab notebooks/20261121-deepgenerative-spring2017.ipynb

## 重算小例子與圖片

    python experiments/deepgenerative2017_examples.py
    python experiments/deepgenerative2017_plots.py

## 從頭訓練

    python experiments/deepgenerative2017_train.py --steps 1200
    python experiments/deepgenerative2017_plots.py

訓練程式會重寫 experiments/output/deepgenerative2017。先另存想保留的舊輸出，再改模型或設定。原資料、固定切分、所有 batch 索引與生成 seeds 均已提供。

## 包內內容

- experiments/：算例、訓練、產圖三支程式。
- experiments/output/deepgenerative2017/：資料與索引、config、history、完整結果、initial／step1／best／last 權重、兩個 baseline 表、70 組生成、九張圖。
- notebooks/：已執行的 56 格 Notebook。
- sources/data/：原課 792 張 20×20 色碼、167 色表與原圖壓縮檔。
- sources/pdf/、sources/papers/、sources/pptx/：Notebook 與閱讀路線引用的原典。
- sources/notes/：閱讀路線、執行記錄與獨立 peer 結果。

## 怎麼改

小算例輸入在 deepgenerative2017_examples.py 的 numeric()。改完從 Notebook「產生十四組結果」重跑。新生成練習格可直接改 seed、temperature、prefix_length 和 rule，再跑下一張圖與最後保存格。

閱讀路線：sources/notes/20261121-spring2017-deepgenerative-full-reading.md。
