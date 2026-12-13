# A1 實驗報告

## 資料與計分
說明來源、講者切分、特徵、標籤映射、padding/q 處理與平均編輯距離的分母。列出 train/dev/test 的句數及計分格數。

## RNN
畫出輸入、hidden、每格 logits 的形狀；說明單向或雙向、hidden size、loss、optimizer、學習率、epoch、batch 與 checkpoint 規則。

## CNN-RNN
說明卷積核沿哪兩軸移動、padding、pooling 與 RNN 連接形狀。以相同資料與訓練預算比較模型。

## 改進方法與原因
提出一個具體改動。例如五格 categorical mode 如何消除短跳動，哪些短音可能被蓋過。列出改動前後相同 checkpoint 的 I、D、S 與平均距離。

## 結果
|模型|參數|選中 epoch|Dev mean ED|Test mean ED|39 類 frame accuracy|
|---|---:|---:|---:|---:|---:|
|RNN MFCC||||||
|CNN-RNN MFCC||||||
|RNN FBank||||||
|CNN-RNN FBank||||||

挑一個改善最多的句子與一個錯誤仍多的句子，附參考/預測音素與最短對齊。說明下一個改動要觀察哪種錯誤。

## 重跑入口
列出實際命令、依賴版本、資料路徑與輸出 CSV 格式。原 2017 作業報告規定中文、最多四頁。
