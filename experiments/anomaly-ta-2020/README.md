# 異常偵測跟做
開啟 anomaly-ta-2020.ipynb 可閱讀已執行結果；從頭重跑會重新產生六張圖、各步驟數值，以及 600 筆測試分數。

## 執行

    python -m pip install -r requirements.txt
    python companion.py

outputs/classical-test-scores.csv 保存每筆資料、正確標籤、異常類型與三種分數。classical-data.npz 保存訓練、校準、測試三組資料。其他 JSON 保存手算例與梯度更新軌跡。

原片：https://www.youtube.com/watch?v=-C8RUrWb7F8
官方投影片：https://docs.google.com/presentation/d/1kpAp9k_cDJ-lGASgsY4VGKy7Q8oab3nbn0P8e9pN6lk/edit
