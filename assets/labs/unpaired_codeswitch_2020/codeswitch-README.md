# 只讀單語句，怎麼接中英夾雜的下一個詞？

這組講義跟著 Shun-Po Chuang 的 ICASSP 2020 報告，把輸出詞向量、分布限制、語言切換位置的機率，一路接到實際 LSTM 更新與雙語詞彙排名。

## 開始閱讀

講義有 41 節正文、22 張原片關鍵幀、3 張原典頁圖、40 題四選一與逐選項解釋。六題詳解各自給兩套完整輸入，公式、中間值、梯度與更新都放在題目裡；`codeswitch-default.ipynb` 與 `codeswitch-custom.ipynb` 可直接重新計算。

| 算例 | 實際會算什麼 | 圖上會看到什麼 |
| --- | --- | --- |
| C01 | 四詞完整 softmax、兩語言機率、raw／unit row 梯度與一次 SGD | 同方向、不同長度的詞向量經 normalization 後重合 |
| C02 | 兩群詞向量的均值、population covariance、雙向 Gaussian KL、全部梯度與一次更新 | Gaussian 輪廓與均值怎麼移動 |
| C03 | 先逐列 normalization，再平均與計算 cosine distance；完整反向傳播 | 梯度通過 unit vector 的 Jacobian |
| C04 | 72 個參數的 LSTM：兩句、六個預測目標、全部門值、BPTT、24／28 輪 SGD | 每輪 CE、SKLD 與總 loss |
| C05 | ZH、EN、CS、CSP、Overall 五種 token mask 的 PPL，early stopping，原論文全部 18 列結果 | 整句改善和切換位置改善如何各自發生 |
| C06 | 12 詞雙向 cosine 排名、MRR、P@10；排列前後的 exact Gaussian moments | Gaussian 分布相同、個別翻譯詞卻排錯的例子 |

## 執行 Notebook

兩本 Notebook 都包含完整程式與輸入。開啟後修改第一個程式格的 `CONFIG`，選擇從頭執行所有格，就會產生新表格、四張 PNG 與完整 JSON。

使用 Python 3、NumPy、Matplotlib、IPython 和 Jupyter。若環境還沒安裝，可執行：

```bash
python -m pip install numpy matplotlib ipython notebook
python -m notebook codeswitch-default.ipynb
```

Notebook 會在目前執行目錄下建立 `codeswitch-default` 或 `codeswitch-custom` 子資料夾。隨講義保存的實跑輸出放在 `notebook-output/`，兩套各有四張圖與 `notebook-results-codeswitch-*.json`。所有訓練更新也保留在 JSON 的 `C04.updates`，每筆含更新前參數、72 個梯度與更新後參數。

若要用命令列重新計算，進入本資料夾後執行：

```bash
python codeswitch_calculations.py --config codeswitch-config-default.json --output my-codeswitch-default.json
python codeswitch_calculations.py --config codeswitch-config-custom.json --output my-codeswitch-custom.json
```

`codeswitch-equations.md` 集中列出每組算例的方程與運算順序。兩份 `codeswitch-config-*.json` 是可修改的輸入，`codeswitch-results-*.json` 保存講義所用的完整結果。

## 這幾個設定會影響怎麼讀數字

輸入詞向量 `X` 與輸出詞向量 `W` 分開保存。每列 JSON 向量代入 column 形式的方程；`W` 的形狀是「詞彙數 × hidden 維度」，投影片畫成詞向量為 column 的版本時，兩者互為轉置。每次 CE 都對完整詞彙表取 softmax，因此另一種語言的輸出列也會得到梯度。

Gaussian covariance 採 population 定義，分母是該群詞數；SKLD 是兩個方向的 KL 相加。C04 每一個 batch 含兩句、六個預測目標，先平均 CE，再加一次 `lambda × SKLD`。每句的初始 hidden／cell 都歸零，兩套分別跑 24 與 28 輪更新。完整輸入、學習率和 regularizer 權重都列在題幹與 `CONFIG`。

C05 的五種 PPL 使用不同 token 集合。`CSP` 只納入前一詞與當前詞語言不同的位置；本組教學輸入把句首也納入一般 PPL，句首不列入 CSP。C06 保持詞義真值固定，只排列英文向量；exact Fraction 比較決定 cosine 排名，同分取較小的候選索引。

## 原片與原典

- 原片：[Training a Code-Switching Language Model with Monolingual Data](https://www.youtube.com/watch?v=qf0j0A0-SVM)，2020-05-04，12 分 05 秒。
- 原論文：[arXiv v1](https://arxiv.org/pdf/1911.06003v1)，2019-11-14；[arXiv v2](https://arxiv.org/pdf/1911.06003v2)，2020-05-21。兩版全文與原頁都隨講義保存；第 2–5 頁文字相同，首頁作者名字大小寫與版本日期不同。
- [MUSE](https://github.com/facebookresearch/MUSE)：word substitution 使用的雙語映射資源。
- [SEAME dev-set](https://github.com/zengzp0912/SEAME-dev-set)：資料切分說明。原論文將官方目錄 `dev_sge` 寫作 `dev_sgn`，講義保留兩種名稱與對應。

原片、兩版 PDF、原頁圖片與 gpt-transcribe 口述轉錄都可從講義的來源入口開啟。頁碼與原片秒數依各節內容列出。
