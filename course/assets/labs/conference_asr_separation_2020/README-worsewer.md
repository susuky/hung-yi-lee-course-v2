# WER、BLEU與詞向量：六個可重算的例子

開啟 `notebooks/worse-wer-better-bleu-2020.ipynb` 看預設版，或開啟同名 `-custom.ipynb` 看另一套完整輸入。兩本都保留執行結果；直接往下讀，可以看到逐格表格與四張圖。

要自己計算，保留 `notebooks`、`assets`、`sources` 的相對位置，在有 NumPy、Matplotlib、IPython 與 Jupyter 的 Python 環境開啟 Notebook，執行全部儲存格。

## 從哪裡改

第二個程式儲存格的 `CONFIG` 列出全部初值：

- W01：參考句與辨識稿。每格編輯成本是0或1，回溯同分依對角線、刪除、插入。
- W02：各句候選與一份或多份參考。採無平滑的1–4階語料BLEU；closest reference長度同分取較短者。
- W03：四個固定詞向量、來源狀態、投影矩陣與bias、正解、溫度和學習率。CD與CS各從同一初值做一次更新。
- W04：固定cosine分數、溫度清單、詞表大小與正值縮放倍率。
- W05：語音記憶、來源狀態、query、目標讀出矩陣、兩個loss權重與學習率。所有指定參數一次共同更新；固定詞向量保持固定。
- W06：兩組六點向量、已知配對、評估配對與CSLS近鄰數。以三個anchor求映射，再對另三個詞計分。

W06的教學排名先將分數取到小數點後12位，再以分數由大到小、原索引由小到大排序。近鄰平均、cosine與CSLS原始分數保留原精度；表格另外列出排序鍵。這樣數學上同分的候選會按明訂規則排列。

## 輸出在哪裡

Notebook把六組結果寫到 `worsewer/results-notebook-default.json` 或 `worsewer/results-notebook-custom.json`。四張圖寫到 `worsewer/figures/default/` 或 `custom/`。每組輸出先列輸入，再列中間值、梯度或回溯，最後列更新後結果。

`worsewer-equations.md` 集中列出六組例子的數學定義。原論文位於 `sources/papers/20261123-conference-asr-separation-full-worse-wer-bleu-acl2020.pdf`；BLEU與CSLS的原典也在同一資料夾。
