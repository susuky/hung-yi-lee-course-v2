# Visual Question Answering：可修改參數的實作

六本 Notebook 對應圖文講義的向量運算、四模型訓練，以及 2015 年 Ask, Attend and Answer 的注意力方程。預設與自訂版本都已實際執行，表格、梯度、更新後結果與圖保留在 Notebook 裡。

## 從哪一本開始

| 想做的事 | 預設版本 | 自訂版本 |
| --- | --- | --- |
| 從詞向量、五個候選、softmax 算到 VQA 評分與 CSV | `vqa-math-default.ipynb` | `vqa-math-custom.ipynb` |
| 比較四種輸入，觀察完整訓練曲線 | `vqa-training-default.ipynb` | `vqa-training-custom.ipynb` |
| 逐項算整句一跳、逐詞一跳、逐詞兩跳及反傳 | `vqa-attention-default.ipynb` | `vqa-attention-custom.ipynb` |

在這個資料夾開啟 Notebook，修改「本次輸入」或「完整訓練設定」的 `CONFIG`，再執行全部 cells。所需 Python 套件是 NumPy、Matplotlib、IPython 與 Jupyter。這六本的計算使用 NumPy；筆記執行與表格顯示由 Jupyter 完成。

## 可以改什麼

`vqa-fall2015-default-config.json` 與 `vqa-fall2015-custom-config.json` 分成 `examples`、`training` 兩部分。前者明列十組算例的完整輸入；後者明列四筆圖像問答、顏色向量、隱藏層寬度、seed、學習率與更新次數。修改顏色向量時，讓同一模型讀到的向量長度一致；修改類別時，同時更新四筆資料的答案名稱。

四個訓練模型依次收到「問題」、「圖片」、「沒有位置的平均圖片加問題」、「完整位置加問題」。曲線上的 accuracy 是明列四題的正確率。每一種輸入另列分組上界：將完全相同的輸入放在同一組，每組最多可答對該組出現最多次的標籤數。預設與自訂的前三種輸入都得到 50%，完整輸入得到 100%。

`vqa-attention-default-config.json` 與 `vqa-attention-custom-config.json` 明列每個位置的圖片向量 `S`、每個詞的向量 `V`、七組可更新權重、目標答案 `target` 與學習率 `eta`。每列 `S` 是一個位置，每列 `V` 是一個詞；`target` 從 0 起算。第二跳以第一跳的 `E=S W_E` 作 key，另以 `E2=S W_E2` 作 value，因此 `W_E` 的梯度含兩條路徑。表中保留兩條貢獻與總和。

注意力程式先對每個位置取各詞分數的最大值，再對位置作 softmax。精確同分時選最小詞索引的分支；兩份已執行設定的最大詞皆唯一。三種模型從同一組起始權重各自更新一步。`S` 保持固定，程式仍列出完整 `S` 梯度，讓讀者看到繼續回傳到圖片編碼器的訊號。

`vqa-project-default-config.json` 保留原專題三筆題目、各五個候選與原訓練答案。三個表的列序刻意不同，計算以 `q_id` 配對。`scores` 是這份練習明列的分數輸入；選取最大分數後輸出 A–E。原訓練答案列在比較欄。

## 在命令列重跑

工作目錄設為本資料夾，以下指令會重新計算完整數值：

```bash
python vqa_fall2015_lab.py --config vqa-fall2015-default-config.json --output vqa-fall2015-default-results.json
python vqa_fall2015_lab.py --config vqa-fall2015-custom-config.json --output vqa-fall2015-custom-results.json
python vqa_attention_fall2015.py --config vqa-attention-default-config.json --output vqa-attention-default-results.json
python vqa_attention_fall2015.py --config vqa-attention-custom-config.json --output vqa-attention-custom-results.json
python vqa_project_fall2015.py --config vqa-project-default-config.json --output vqa-project-default-results.json --csv vqa-project-predict.csv
```

Notebook 另保存 `*-executed.json`。數字表顯示 12 位有效數字，JSON 保留完整雙精度值。訓練兩本與注意力兩本會把圖同時保留在筆記輸出和 `plots/`：兩張四模型 loss／accuracy 圖，以及兩張注意力／答案機率／loss 圖。

## 原課與原典

主線採官方 46 頁 *Introduction to Visual Question Answering*；35 張五人專題稿提供原資料格式、三筆題目與作業安排。注意力採 *Ask, Attend and Answer* 的 2015 年 11 月 17 日 v1 方程。原課五個詞向量、22 類問題結果與四位置問題真值表，也都從明列輸入逐項算出。

- [圖文講義](../../../index.html#/lesson/visual-question-answering-fall-2015)
- [原頁對照](../../readers/20261123-vqa-fall-2015-full-original-pages.html)
- [官方 46 頁 PDF](../../../sources/pdf/mlds2015-introduction-to-visual-quesiton-answering.pdf)
- [Ask, Attend and Answer：2015 v1](../../../sources/papers/20261123-vqa-fall-2015-full-ask-attend-2015v1.pdf)
