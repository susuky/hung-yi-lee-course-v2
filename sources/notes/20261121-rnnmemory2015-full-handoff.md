# RNN／BPTT作者交接

兩篇draft、Notebook、實訓、來源對照與離線包已完成。

| 講義 | 正文／總節數 | 選擇題 | 手算詳解 | 圖 |
|---|---:|---:|---:|---:|
| rnn-memory-2015 | 68／71 | 40 | 12 | 42 |
| bptt-gradients-2015 | 43／46 | 40 | 12 | 17 |

來源為兩段完整原片（59:00.544／39:13.792）、44＋22頁原稿、20＋12份非空PPTX備註、10＋7段OpenAI Audio API gpt-transcribe。664候選幀中採用39個原片幀，另有12張投影片／原典圖與8張實驗圖。

固定23算例已有獨立5697項比較與79參數五點差分。完整訓練另有root獨立711644項比較，最大誤差8.44e−15。兩Notebook全部27個code cell實際執行成功；完整表保留337／1297參數、2000次更新與完整向量。

Notebook統一由TRAINING_DIR選run，runner支援--training-dir。ZIP解壓後已跑default與新資料：hidden=2、train_length=5、long_length=11、8 updates；兩Notebook讀到15／51參數，UNIT自動選1。

所有parts與完整draft由root全文讀過，24題詳解與80MC也已逐題讀過。已修正36步read=0結果比較、曲線非單調描述、初態是否可學、句尾loss條件、SGD clipping距離、AdaGrad/RMSprop歷史量與原音樂訓練細節。MC選項按固定seed重排，正確文字保持一致。

Pascanu source ID使用既有gatedrnn2017-pascanu2013。topic為既有「語音與語言」。canonical與共享索引由root整合。

主要入口：
- sources/drafts/rnn-memory-2015.json
- sources/drafts/bptt-gradients-2015.json
- assets/labs/rnnmemory2015/rnnmemory2015-full-lab.zip
- .qa/20261121-rnnmemory2015-full-package-stage/index.html
- sources/notes/20261121-rnnmemory2015-full-draft-manifest.json
- sources/notes/20261121-rnnmemory2015-full-portable-execution.json

如需在內容修訂後重建：執行對應part generator，再執行rnnmemory2015_assemble.py、rnnmemory2015_package.py。Notebook generator會產生未執行的新檔，修改後須重新執行再覆寫發布副本。package script以fresh drafts建立ZIP，排除自身package report。
