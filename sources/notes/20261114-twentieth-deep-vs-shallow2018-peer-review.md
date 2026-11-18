# Deep vs Shallow 2018 完整互審

狀態：通過。審閱者：/root/resume_sequence_labeling18。

## 範圍

完整閱讀 537 段發布者字幕、56 節正文、56 題與全部選項及解答、八份論文共 150 頁（含附錄）、官方 55 頁 PDF、54 張 PPT／五則 notes 與 32 頁 HW1-1。共用官方教材在本批第二講作者工作已全文讀完，第三講 PDF 第 38–55 頁和全部 notes 再次逐頁對照。

45 張正文圖、九張 Notebook 原輸出與 12 張關鍵論文原頁均逐張以原尺寸閱讀。Notebook 全部 31 格、19 個程式格、文字和表格輸出均已讀完。

## 獨立數值核算

以 NumPy 多項式積分、三對角 Thomas 解法、envelope 梯度與 softmax chain rule 重建連續分段線性模型，重播全部 32,400 次保存的 Adam 更新；另核 dyadic 矩陣構造、參數計數與差分梯度。353 組、1,617,484 個值通過，最大絕對差 7.5624e−9。沒有重新訓練，也沒有匯入作者的訓練函式。

## 已同步的修正

- 16 段 SSE 範圍兩端均明列 ×10⁻⁷。
- 補明論文最後一層不含 bias；12,141／81,601 採每層皆含 bias 的 dense 重建設定。
- alt 改為藍點分割零到一數線與各段長度。
- 描述 n 的因子移到左側，將取 p 次方、p=5 標為接下來步驟。
- alt 描述畫面實際的 −p/q→1−p 與 p=5 註記。
- alt 改為共軛指數條件與兩數列代入設定。

修正同步於待整合 draft、分段稿與採用圖清單。Notebook 沒有上述字句，保留已執行輸出。433 個公式重新由 KaTeX 檢查通過，本地連結無缺漏；各分段正文與題目陣列均與合稿相同。

## 原文對照要點

- deepstructure2018-mhaskar2017：W_r^n 與二元組合子類、C∞ 非局部多項式激活、(n−1)ε^(−2/r) 與一般類別最壞情況量詞。
- deepstructure2018-eldan2016：存在分布與目標；三層寬 d^(19/4)、兩層指數寬仍有平方誤差下界；層數含輸出。
- deepstructure2018-telgarsky2016：2k³+8 層、3k³+12 節點、4+d distinct parameters；semi-algebraic 對手與 L1 1/64。
- deepstructure2018-safran2017：球示性函數存在分布下界、100 維實驗、50萬train／5萬validation、100→20、兩張RMSE、曲率條件。
- deepstructure2018-safran2017-supp：Legendre 正交投影與局部 ℓ⁵/180；Hölder 全域 n⁻4；曲率與有界中間值算術近似附錄。
- whydeep-yarotsky2017-v3：Sobolev 類別與固定深度下界；L 含輸入輸出；Eq4 的 M²/8 導致 xy/16，正文採 2M² 修正。
- deepstructure2018-yarotsky2018-v1：一般連續函數 ωf(W^(−2/d))、寬 2d+10、權重選取不連續與深度 Ω(W/logW)；L 為 hidden 層。
- deepstructure2018-liang2017-v2：binary step + ReLU bit 構造、高階導數 j! 條件、log² 數量及 hidden 層數。

完整逐項結果見同名 JSON、peer-reading、peer-native 與 peer-numerical。剩餘桌機與手機整合交由根代理。
