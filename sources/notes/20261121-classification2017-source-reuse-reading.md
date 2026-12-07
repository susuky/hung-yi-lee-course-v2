# Classification：2017 官稿與原片對照

2017 春季課表的 Classification 排在 2017/03/16，註明重用 2016/10/07 錄影。

- [2017 官方課表](https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML17.html)
- [官方原片](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/Classification.mp4)
- [YouTube 同一堂錄影](https://www.youtube.com/watch?v=fZAZUYEeIMg)
- [2017 v2 PDF](../pdf/ml2017-classification-v2.pdf)
- [2017 v2 PPTX](../pptx/ml2017-classification-v2.pptx)
- [2016 v3 PDF](../pdf/ml2020-classification-v3.pdf)

## 讀數字時，先對上版本

| 頁面 | 2016 v3／原片 | 2017 v2 |
|---|---|---|
| 第 4 頁 | Total 加六項基礎能力，共七欄 | 刪 Total，剩六項 |
| 第 21 頁 | 二維 47%；七欄 54% | 二維 47%；六欄 64%，矩陣改為 6×6 |
| 第 24 頁 | 七欄；54%→73% | 清單六欄，仍印 54%→73% |

v2 第 21、24 頁保留各頁實際印出的數字。PPTX 第 4 頁備忘仍留著 Total 與七欄，閱讀欄位定義時以該版可見投影片為準。

## 從資料重算

`Pokemon.csv` 有 800 列。實作取 Type 1 為 Water／Normal 的 210 列，`#<400` 的 140 列訓練，其餘 70 列測試；同一編號的不同形態保留各列。

Total 在所有列都精確等於六項基礎能力相加，所以六維完整 Gaussian 使用 HP、Attack、Defense、Sp. Atk、Sp. Def、Speed。

| 模型 | 測試分對 |
|---|---:|
| 二維，各類 covariance | 36／70 |
| 二維，共享 covariance | 34／70 |
| 六維，各類 covariance | 45／70 |
| 六維，共享 covariance | 54／70 |
| 六維，對角 covariance | 40／70 |

結果、每筆 posterior 與混淆矩陣在 `experiments/output/classification-2016/results.json`。原片的 Normal covariance 顯示值與此 CSV 重算值不同；Notebook 使用讀入資料後的 MLE 值，並完整列出。

## 沿原片走

- 0:14–1:59：四個應用與分類輸入／類別。
- 2:00–7:11：十八屬性、七欄能力、相剋表、圖鑑和 ID 切分的用意。
- 7:26–16:09：平方誤差、too-correct、無序類別編碼與 0–1 loss。
- 16:09–24:26：兩箱 Bayes、類別 prior、79／61 與 validation。
- 24:26–42:17：Gaussian 點雲、密度、likelihood、MLE、posterior、原片結果。
- 43:55–54:41：共享 covariance、加權估計、模型三步。
- 54:41–59:13：分布家族、bias／variance、diagonal、Bernoulli、Naive Bayes。
- 59:13–1:09:40：log odds、sigmoid、展開與抵消、w 和 b。

本輪完整讀 1232 則創作者字幕、35 頁 v2 圖文與 11 份非空講者備忘；全片 209 組同時間候選幀逐組對照。兩個錄影使用同一時間軸。轉場附近 YouTube 版有間歇黑幀，官方 MP4 保留投影片。
