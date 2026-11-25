# ML2021 前後測：留下學習起點與變化

解壓縮後開啟 `index.html`，可以離線閱讀講義、放大原頁、作答 8 題練習。原始 PDF 是教育部機器學習能力前測的一頁說明；本文逐項整理研究用途、成績、旁聽生、共用試題、後測安排與填答率。

## 三組自學算例

這三組數字由本講義自訂，用來讀懂填答率與前後觀察。

| 算例 | 輸入 | 要看的結果 |
|---|---|---|
| P01 | 20 人受邀、15 人前測、12 人後測、10 人配對 | 75%、60%、50%、10/15 約 66.67% |
| P02 | 同五人的滿分 10 分前後測 | 平均增加 2.4 分，相當於 24 個百分點 |
| P03 | 四人前測、兩人後測 | 兩批全部回覆的平均差 30 分；同 C、D 兩人的平均差 10 分 |

`assets/labs/ml_pretest_2021/data/inputs.json` 保存完整輸入；`results.json` 與 `notebook-results.json` 保存執行結果。Notebook 逐組列出輸入、中間表與一張配對圖。

## 執行 Notebook

在解壓縮的目錄安裝 `requirements.txt` 中套件，再用 Jupyter 開啟 `notebooks/ml-pretest-2021.ipynb`，執行全部儲存格。Notebook 會從所在目錄往上尋找講義資料夾，所以也可直接在 `notebooks` 目錄啟動 Jupyter。

修改 `data/inputs.json` 的人數或分數後再執行。填答人數請與受邀人數一致，配對人數是兩次都有回答的人；分數表的 ids、pre、post 要逐人對齊。P03 的 `null` 表示該人沒有留下後測回覆。

只需要計算結果時，可以直接執行：

```sh
python assets/labs/ml_pretest_2021/pretest_examples.py
```

## 原始資料

- `sources/pdf/ml2021-pretest.pdf`：一頁原始說明。
- `assets/readers/20261124-ml2021-pretest-full-sources.html`：原頁、官方課表位置、原表單讀取紀錄與算例入口。
- `sources/notes/20261124-ml2021-pretest-full-source-reading.json`：完整來源閱讀紀錄。
- 原頁的 Google Forms 網址於 2026 年 11 月 24 日回覆 HTTP 404；回應和原始 HTML 已保存。
