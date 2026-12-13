# PAC Learning：完整離線講義

解壓縮後開啟 index.html，選「閱讀講義」。文字、練習題回饋、原頁放大與公式均使用本地檔案。

## 內容

45頁原投影片、完整繁中解說、十組default/custom算例、兩本已執行Notebook、全部結果JSON及十張／每版本的計算圖。A03 default的六個檢查點取自原投影片；其餘資料與custom是明列條件的教學案例。

## 重算

安裝Python與圖表／Notebook套件：

    python -m pip install matplotlib numpy jupyter nbformat nbclient ipykernel

在解壓後根目錄執行：

    python assets/labs/pac_learning_2021/pac_examples.py
    python assets/labs/pac_learning_2021/pac_examples.py --inputs assets/labs/pac_learning_2021/data/inputs-custom.json --output assets/labs/pac_learning_2021/data/results-custom.json

也可開啟notebooks中的兩本Notebook並執行全部儲存格。每本逐組顯示輸入與完整結果，重新產生圖表與notebook-results JSON。

## 數字的條件

所有log使用自然對數。Fraction保留可精確表示的數字；log、平方根與作圖使用浮點數。A07界限情境將四種分數模式各重複m/4次，population Rademacher上限為題目給定的0.005。A08使用ML2021第39頁常數；原論文不同版本的常數已在正文與來源紀錄對照。

## 來源

Pei-Yuan Wu，ML2021 PAC Learning，45頁。補充閱讀聚焦Mohri多類別課件第5–6頁，以及Golowich、Rakhlin、Shamir論文v3第1–9頁。source-reading JSON保留各自的實讀範圍與原頁符號修正。
