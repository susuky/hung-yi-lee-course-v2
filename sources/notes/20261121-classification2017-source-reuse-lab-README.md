# Gaussian 分類：八點例子與寶可夢 CSV

這個資料夾包含完整可重跑的 Notebook、Python 腳本、CSV、已存結果與圖。

## 執行

在解壓後的根目錄開啟終端機，安裝：

~~~powershell
python -m pip install numpy matplotlib pillow jupyterlab
~~~

開啟 `experiments/classification_2016_follow_along.ipynb`，執行全部儲存格。
Notebook 的工作目錄使用它所在的 `experiments` 資料夾；保留目錄結構，便會從 `../sources/data/...` 讀入 CSV。

也可以在解壓根目錄執行整支程式：

~~~powershell
python .\experiments\classification_2016.py
~~~

程式會將數值寫到 `experiments/output/classification-2016/results.json`，五張圖寫到 `assets/experiments/classification-2016/`。

## 內容

1. 八點的 mean、covariance、likelihood、QDA／LDA、prior shift。
2. 類內 covariance 與全體 covariance 的差異。
3. 寶可夢 CSV 的 140／70 切分與五種 Gaussian 設定。
4. 每筆測試 posterior、混淆矩陣與 Tirtouga 新點。
5. `sources/notes/20261121-classification2017-source-reuse-reading.md`：2016 原片與 2017 v2 官稿的六／七欄、實驗數字與閱讀路線。

原始 CSV 來源：[abcsds / Pokémon with stats](https://www.kaggle.com/datasets/abcsds/pokemon)；
此課採用的本地 CSV 經由標明該來源的 [Hugging Face 副本](https://huggingface.co/datasets/jason1966/abcsds_pokemon) 取得。
