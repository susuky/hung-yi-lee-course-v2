# October Word Embeddings 實驗

這一包接續 2017 Fall ADL × MLDS 的兩篇講義：word2vec，以及 GloVe／詞向量評量／cross entropy。

## 執行

開啟 word_embeddings_2017_fall.ipynb，選 Run All。需要 Python 3.10+、NumPy、Matplotlib 與一般 Jupyter 環境。Notebook 的輸入與函式都在檔內；執行後會建立 word_embeddings_output，內有 results.json 與六張 PNG。

純 Python 版本可執行：

    python word_embeddings_lab.py

這個版本將結果寫到程式所在目錄。

## 實驗內容

- 四個詞、兩維的 full softmax：重複目標、加總與平均 loss、輸入／輸出梯度、同時更新。
- 四葉 hierarchical softmax：路徑乘積、葉機率總和、路徑內梯度。
- Negative sampling：固定正樣本與重複負樣本，二元 loss 與梯度。
- CBOW 與最小 LM：平均層的 1/C、重複 context 回到同一列、前文預測下一詞。
- 課堂 12 筆資料的 24 個有方向配對，兩維詞表訓練與經驗 entropy。
- GloVe 共現建表、距離權重、兩個 bias、加權平方損失及 AdaGrad。
- 完整 cosine 類比、七詞對的 Spearman、穩定 softmax、分差、entropy 與 KL。

## 資料從哪裡來

5×3 查表矩陣來自官稿第 19 頁；12 筆中心／context 組合來自第 29 頁。GloVe 練習把每筆組合另排成 [context0, center, context1] 三詞句，左右半徑 2、距離權重 1/d；這一步是講義為了練習建表而指定的排列。

四詞小型向量、四葉樹、類比座標與七組夾角是講義設定。ice／steam 機率與另外報告的比例來自 GloVe Table 1；七個人工評分來自官稿第 42 頁。

## 固定結果

| 實驗 | 結果 |
| --- | --- |
| Full softmax sum loss | 4.390969627502012 |
| 同時更新一次後 | 4.249121484119865 |
| SGNS 固定抽樣 loss | 2.920450257850846 |
| CBOW loss | 1.3666448529422075 |
| Food 平均 NLL 起點 → 第 2500 步 | 2.082227774717543 → 1.1091403649893972 |
| Food 經驗 entropy | 0.9318399936705001 |
| GloVe 計數總量／非零格 | 60／30 |
| GloVe 平均 loss 起點 → 第 3000 步 | 0.582356482749155 → 約 9.50×10⁻²² |
| 手設七詞對 Spearman | 0.9642857142857145 |

本次完整執行使用 Python 3.12.14、NumPy 1.26.4。Food 的固定學習率 0.8 在部分步驟有局部上升；較後段的逐步軌跡對浮點計算順序敏感。比較不同環境時，可先用相同的已存 V、U 重算 loss 與梯度，再看訓練軌跡。

Food 資料的 eat 沒有當過中心，它的 empirical 零列是儲存占位，該條件分布未定義，圖中標為 no observed center。V[eat] 維持初始化，U[eat] 仍參與 softmax。

## 原始資料

- [官稿 49 頁](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171016+171019_WordEmbeddings.pdf)
- [週四全片](https://www.youtube.com/watch?v=u_tDdcpkgJI)
- [週一全片](https://www.youtube.com/watch?v=-GPs7mrRWiY)
- [Efficient Estimation](https://arxiv.org/abs/1301.3781)
- [Distributed Representations，NIPS 出版版](https://papers.nips.cc/paper/2013/file/9aa42b31882ec039965f3c4923ce901b-Paper.pdf)
- [GloVe](https://aclanthology.org/D14-1162/)

官稿第 27 頁負採樣 loss 的符號在講義中依原論文式 4 修正；第 28 頁的 3/4 次方值另外做總和正規化。GloVe 的 Xi 採 context 列總和。類比使用完整 cosine，softmax loss 則以精確 log-sum-exp 計算。
