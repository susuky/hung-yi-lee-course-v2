# 20261114 英文 Self-attention 作者檢查

## 成品

- sources/notes/20261114-attention-english2021-additions.json：attention-basics 4節9題，attention-applications 2節5題。
- 原片正文圖共8張，路徑皆存在；29張候選均已逐張以960×720實看。
- 53個正文公式使用專案 assets/vendor/katex/katex.min.js 的 renderToString、throwOnError=true 解析：0錯誤。
- 14題均為4選1，所有answer索引落在0–3，解答與手算及實跑結果對應。
- experiments/20261114-attention-english-examples.py 執行 exit code 0，逐項結果已保留。

## 已做修改

成本表把Q/K/V產生視為一個步驟。原先稱「四個矩陣乘法」會把三個投影混成一次運算，已改成「四個計算步驟」，讓文字與分組方式一致；總純量乘法數240／640維持原值。

## 待續

已交 foundations_2016 內容互審。正式合併後的UI與完整頁面檢查由父代理統一處理；production維持in_progress。

## 互審回覆

foundations_2016已獨立審完6節14題、程式、8張原幀與ReLU字幕，數學與圖說通過。已依審查將ReLU提及時間從概略的27分多改為28:17，並直接連到1697秒。production的content_peer_review通過，status維持in_progress，reviewed仍false，等待整合UI。

## 可修改輸入的 Notebook

experiments/20261114-attention-english.ipynb 自帶標準函式庫定義，7個code cells已依序實際執行、保存7組cell輸出，沒有執行錯誤。六組例子對應長度成本、讀取方向、權重變換、相同元素數量、複製比例與有向圖。basics執行段與applications有向圖段已加入下載連結。
