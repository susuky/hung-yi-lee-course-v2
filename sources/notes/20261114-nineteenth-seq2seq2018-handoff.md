# Seq2seq 2018 author handoff

- draft: sources/notes/20261114-nineteenth-seq2seq2018-lesson.json
- reading: sources/notes/20261114-nineteenth-seq2seq2018-reading.json
- notebook: notebooks/seq2seq-2018.ipynb
- selected_assets: sources/notes/20261114-nineteenth-seq2seq2018-selected-assets.json
- native_review: sources/notes/20261114-nineteenth-seq2seq2018-native-review.json
- author_qa: sources/notes/20261114-nineteenth-seq2seq2018-author-qa.json
- claim: sources/production/20261114-nineteenth-seq2seq2018.json

正文74節；24選擇＋48手算/開放題。85張採用圖，55原課影格、8官方/TA、15實算、7原片分鏡，全數原尺寸查看。Notebook34 cells／16 code／15圖已完整閱讀，0 error。KaTeX206式全過，0 warning。

完整來源：6769.594秒原片235段ASR；53頁Seq(v2)；53張PPTX/32筆notes；35頁HW2-1 TA；九篇論文97頁；原始scorer和PyTorch2.15 GRU文件。

主實驗三組各2400步，共7200；Notebook從同一attention1800checkpoint續跑λ0/.05各300步，共600；另有四句policy toy40步精確期望梯度。權重、逐句輸出、六組beam、第一批前向/梯度均在output/seq2seq-2018。

主測試TA BLEU：fixed .6277046435；attention .6257405003；scheduled .6496272324。Coverage控制vsλ.05：BLEU .6409506417→.6304863560，coverage .6474059092→.4830925828，testCE2.8236399200→2.8185041231，負結果保留。

互審從JSON裡的reading/source/selected_assets開始。建議獨立NumPy重建GRU reset-after、dev/test CE與全部greedy、原TA clipping/closest-length tie/macro、六組beam與EOS、coverage T/N與mask及兩組追加模型，再核手算例/題解。無需重訓。

Root接入2018指定課表列與兩個Seq(v2)material；2019混合列及HW2-2保留各自覆蓋狀態。8官方圖路徑明列JSON。


## 完整互審完成

獨立來源、74 節／72 題、85 張正文圖與 15 張 Notebook 輸出圖均通過。13,386 組、18,423,314 個數值通過；206 個公式零錯誤。完整報告：20261114-nineteenth-seq2seq2018-peer-review.json。已同步圖說、段落與論文頁碼修正，待 root 整合 UI。
