# Hidden Information：28 組可重算例

開啟 hidden-information.ipynb 或 hidden-information-custom.ipynb，可直接閱讀已執行的全部表格與圖。兩本各有 32 個已執行 code cells，分別使用 inputs.json 與 inputs-custom.json。

## 重跑

第一次執行先安裝套件，再重跑兩本 Notebook：

```sh
python -m pip install -r requirements.txt
python run_notebooks.py
```

執行時會使用啟動此指令的 Python 環境，結果保存在兩本 Notebook。若只需要 JSON 數值，在本資料夾執行：

```sh
python hidden_information.py --data inputs.json --out results.json
python hidden_information.py --data inputs-custom.json --out results-custom.json
```

模組使用 NumPy；Notebook 另使用 nbformat、nbclient、ipykernel、IPython 與 Matplotlib。

## 直接改哪些資料

inputs.json 保存 28 組例子共用的設定。alignment 區塊可改 15 格觀察與五個初始均值；six_pair 可改權重、C、學習率；dc 可改兩個 gold 分支、錯類斜率及初始值；em 可改資料、先驗與 Bernoulli 參數；sentiment 的 L 是選句數上限，合法候選包含空集合。perceptron 可改觀察、gold labels 與 emission/transition 初值。

results.json 與 results-custom.json 保存全部中間數值。H04 每輪保存 75 格 emission、DP、backpointer 與 1,001 種合法切法；H18 保存 30 個梯度與 30×30 Hessian；H25 保存 64 個 hidden paths、每輪 Viterbi 與完整參數更新。

## 索引

H01–H04：max/sum、soft features、語音對齊。
H05–H08：六配對、三種 oracle、一步 SGD、完整 QP。
H09–H12：非凸一維模型、CCCP、折點與 weak auxiliary。
H13：兩成分 Bernoulli 模型的八輪 EM。
H14–H18：共指、排序、選句、摘要、三節點動作模型。
H19–H24：DPM 搜尋、負樣本 cache、NMS、HOG、階層模型與 iCCCP。
H25–H28：latent perceptron、平均權重、margin lifting 與 shortfall。

正文與完整原典連結位於 ../../../index.html#/lesson/hidden-information-fall-2015。新增小例的數字都明列為本講義構造；原課與原典的實驗表保留在圖文講義中。

