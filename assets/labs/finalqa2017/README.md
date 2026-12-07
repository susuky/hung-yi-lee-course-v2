# 2017 Fall 中文問答實作

開啟 lesson.html 讀完整57節圖解與32題解答，或用 Jupyter 開啟 notebooks/20261121-ml2017fall-finalqa.ipynb。

## 安裝與執行

使用 Python 3.10 以上。從解壓後的根目錄執行：

    python -m pip install -r requirements.txt
    python -m jupyter notebook notebooks/20261121-ml2017fall-finalqa.ipynb

也可在 VS Code 的 Jupyter 環境開啟同一個檔案。Windows 圖表使用系統的 Microsoft JhengHei；其他系統可安裝 Noto Sans CJK TC，繪圖程式會選可用字型。

預設 Run All 會：
1. 重算14組小例子，讀完整原資料核對答案座標。
2. 顯示兩模型已保存的訓練、驗證與保留集輸出。
3. 載入 best pointer／sequence checkpoints，重新推論一題。
4. 寫出 notebook-live 的新端點圖、文字、機率與執行記錄。

## 可以直接改的輸入

- 「自己改合法區間」：START、END、MAXLEN。
- 「重算一題」：CASE_INDEX、MAX_ANSWER_LENGTH、QUESTION_OVERRIDE。
- 其餘固定手算：experiments/finalqa2017_examples.py 內對應函式；改完從「產生14組結果」往下執行。

本次原樣實驗使用512題訓練、96題驗證、96題保留評估。記事中的結果與自己的修改可依 experiments/output/finalqa2017/notebook-live/ 比較。

## 重訓與繪圖

在實作包副本裡修改 experiments/finalqa2017_train.py 的 CFG，再執行：

    python experiments/finalqa2017_train.py
    python experiments/finalqa2017_plots.py

訓練會保存資料切分、600組batch、初始／best／last權重、完整首步梯度與Adam更新，以及18份逐題預測。Notebook預設載入保存權重。

實際驗證環境：Python、PyTorch 2.15.0+cpu、NumPy 2.5.4；執行時間與版本寫在 notebook-run 及 training-summary。數值採float64小算例，實訓採float32。

## 主要檔案

- experiments/finalqa2017_examples.py：14組手算與資料位置。
- experiments/finalqa2017_train.py：兩個精簡模型、資料切分、訓練與推論。
- experiments/finalqa2017_plots.py：由保存結果重畫8張圖。
- experiments/output/finalqa2017/：資料、配置、曲線、checkpoint、逐題結果、CSV與圖表清單。
- sources/data/ml2017-fall-final-qa/：當年作業train/test的公開保存副本。
- sources/pdf/、sources/papers/、sources/pptx/：正式投影片與三篇原論文。
- sources/notes/20261121-fall2017-finalqa-full-reading.md：來源版本與逐頁閱讀路線。
- sources/notes/20261121-ml2017fall-finalqa-independent-{numerics,training}.json：獨立覆核範圍與結果。

## 指標與資料單位

原文位置從0開始，採Unicode code point；答案含兩端的[start,end]以Python context[start:end+1]切回。
本地文字F1採原code points的multiset overlap，含空白、標點，逐題macro平均；另列原位置F1。
CSV的answer_text欄是以空白分隔的原文字元位置。包內96列CSV是本次保留集示範，使用該組題目ID。

官稿第14頁段落數為4404／500；保存JSON為4403／479，題數皆14611／1741。兩版數字在講義中各自標示。
