# Span：移除向量後，係數怎麼重新分配？

兩本 Notebook 使用同一份程式，分別保存原目標與一套自訂輸入。打開後改 `CONFIG`，再選 **Run All**，四組表格會一起更新。

1. 原片 S₃ 的全部係數族。
2. 三維例中，把 v 的係數分回 u₁、u₂，再放回零倍 v。
3. S₃ 各刪一支與連刪兩支的可達目標。
4. S₄ 留下 c、d，重建 a、b 與任意二維目標。

程式使用 Python 標準庫 `fractions.Fraction`；輸入分數請寫成 `"1/2"`，結果會保存精確分數。Notebook 顯示表格使用 IPython。

從這個資料夾也可以執行：

```bash
python span_redundancy.py config-default.json my-results.json
```

預設輸入的三維例為 u₁=(1,2,0)、u₂=(0,1,1)、v=2u₁−3u₂。原係數 (−1,4,3) 換成 (5,−5)，兩者都得到 (5,5,−5)。

`config-custom.json` 換成 u₁=(1,0,1)、u₂=(0,2,−1)、v=−u₁+2u₂，原係數 (2,−3,4) 換成 (−2,5)，輸出為 (−2,10,−7)。原片二維目標則從 (1,2) 換成 (5,1)。

u₁、u₂ 的 rank 為 2 時，程式列出的單參數族就是全部表示法。若改成互為倍數，`family_is_complete` 會標為 False，兩個保留向量之間也有額外的係數自由度。

原片：[Span 的概念](https://www.youtube.com/watch?v=FEnFCtNILtI)；[在 Span 時耍廢的向量](https://www.youtube.com/watch?v=-zIPQ8hcsps)。
