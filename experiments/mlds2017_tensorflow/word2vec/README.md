# Word2vec：2017 Spring 七個實作關卡
完整text8、官方v1.0.0程式、相容版、100001次更新的參數與Notebook。

## 執行
使用Python 3.12，在解壓目錄：

    python -m pip install -r requirements.txt
    python run_notebook.py

Notebook重算配對與NCE，用20000token跑400次更新，再載入完整模型重畫八張圖。
也可在Jupyter或VS Code逐格執行companion.ipynb。

重新跑完整100001次更新：

    python skipgram.py --steps 100001
    python plots.py

完整模型已保存，近鄰可直接執行Notebook載入區段。

## 檔案
- skipgram.py：詞表、原generator、graph、NCE、訓練、近鄰。
- plots.py：八張圖與t-SNE。
- data/text8.zip：完整資料，來源https://mattmahoney.net/dc/text8.zip。
- outputs/full/parameters.npz：輸入表、輸出表、bias。
- outputs/full/vocabulary.json：與向量列對應的詞表及次數。
- outputs/full/training.json：設定、loss、前後近鄰、計時。
- outputs/mechanisms.json：配對與NCE手算。
- outputs/center-exposure.json：原走訪各詞當中心的次數。
- outputs/inference.json、projection.json：類比、cosine、t-SNE。
- original：原十頁PDF、v1.0.0官方程式與Apache-2.0授權。

## 完整實驗
50000詞、128維、每批128配對、window1、每中心2配對、noise64、SGD1.0、seed2017、100001次更新。
text8共17005207token。原版每批前進67位置，最後index6700074。
正確配對12800128，最後2000批NCE平均4.6825095379。
five近鄰four/six/seven/eight/three/nine/zero/two。
unit(king)-unit(man)+unit(woman)的queen排名542，完整結果已保存。

## 2017示範
原終端step100000的loss4.68713451362，five近鄰第五個eight；原頁條列誤打right。
原第7頁保留第2題placeholder截圖；本Notebook七關卡依官方完整程式重新編排。

## 相容修改
compat.v1入口、明確seed與路徑、保存參數及數值、placeholder可變batch。
原不rewind的generator保留；continuous=True另展示連續走訪。
t-SNE改用max_iter，perplexity30、init=pca、learning_rate200、early_exaggeration12、5000iterations、seed2017。

## 來源
https://docs.google.com/presentation/d/105bFkQXeIasPYxZ-IBzQr2M_JEmazSdWwYltDO9Xvyg/edit
https://github.com/tensorflow/tensorflow/blob/v1.0.0/tensorflow/examples/tutorials/word2vec/word2vec_basic.py
https://mattmahoney.net/dc/textdata.html
https://www.tensorflow.org/extras/candidate_sampling.pdf
