# Seq2seq 2018：完整互審通過

74 節、24 題選擇與 48 題手算全部讀完。原片 235 段轉錄、官方 PDF 53 頁、PPT 53 張與 32 頁 notes、HW2-1 35 頁、原助教 scorer，以及 9 篇論文 97 頁都完成對讀；其中 4 篇沿用本人第 18 批已完成的全文閱讀記錄。34 格 Notebook 與全部文字輸出也已讀完。

## 圖文與來源

55 張原片幀、15 張實算圖、8 張官方圖、7 張案例拼圖共 85 張，全部逐張以原生圖檢視。七張案例圖包含 42 個原始影格。另看完 15 張 Notebook 輸出圖與 6 張新論文原頁。

修正集中在原片對位：420 秒是 Naive RNN；720 秒呈現候選與 input 投影；840／900 秒是含舊 cell 的 peephole 與 diagonal 連線；960 秒才是記憶相加；1020 秒完成 h 與輸出。第一步 conditioning 的圖片向量與 BOS 同時進入輸入。Chung 的更新式改指 PDF 第 4 頁，TIMIT 圖說、attention query、cosine match 和 coverage 說明也已同步。

原始切薑案例有 15 句參考：ginger 7、potato 4、pickle 1、vegetable 2、vegetables 1。正文與題解明確寫出單複數合計 3 句。其他六個案例的物件、動作、生成句、得分與熱圖均已核對。

## 獨立數值

共 13,386 組、18,423,314 個數值通過。使用獨立 NumPy 寫 GRU、attention、手動 BPTT、teacher CE、greedy、beam 與助教計分；未 import 作者模型。三組初始梯度最大差 1.3e-08，座標差分最大差 9.7e-11。

所有 25,906 句目標與切分、共同初始參數、抽樣方案、六組最佳模型 CE、684 句主模型生成、600 句 beam 輸出、兩組 Notebook coverage 模型的 200 句輸出均重新計算。八支原始 80×4096 float64 特徵抽出的 20 個 float32 位置逐值吻合。七案例的 21 組句子／熱圖、詞頻與最大改善／退步選取也吻合。

梯度 norm 的初始差異來自 PyTorch float32 分張量歸約；直接重現同一歸約即與紀錄相同。獨立 float64 範數與保存梯度吻合，三組第一步皆低於裁切門檻 1。主訓練 7,200 次與 Notebook 600 次更新已檢查程式和紀錄；互審重算保存權重的實際前向與梯度，沒有重跑訓練。

## 交付狀態

206 個 KaTeX 式子零錯誤、零警告。204 個本機連結都存在，85 個採用圖路徑唯一，九個 sections 分稿與正文一致。Canonical draft、selected-assets、分稿、handoff 與 claim 都已同步；接續由 root 做目錄整合與桌機／手機版檢視。

完整記錄：20261114-nineteenth-seq2seq2018-peer-review.json；逐項修正：20261114-nineteenth-seq2seq2018-peer-corrections.json；數值：20261114-nineteenth-seq2seq2018-peer-numerical.json。
