# 行列式：主實算獨立數值互審

結果：passed。原程序 1db77a32d1ce4bceb3482ceb5c4f29d5 已觀察 exit 0。

28 個矩陣（16 個原課／自編例、12 個 seed 36 新例）的 303 陣列、6,186 保存值全部重算；總計 4,455 組、18,081 比對，59 次列運算完整重播，差異清單為空。

獨立方法以 Fraction Bareiss 求行列式、Gauss–Jordan 求秩與逆矩陣，排列符號用 cycle parity；並逐項對照作者的遞迴餘因子與消去結果。全部排列乘積、minor、cofactor、adjugate、逐列／逐欄展開、左乘與右乘的伴隨矩陣恆等式均核對。

幾何例、列線性與全矩陣縮放、27 個多線性分枝、四階環繞反例、T₉₉₉ 與六步狀態循環、三種三對角變體、45 個單格擾動、Cramer 與奇異相容性案例、實際遞迴呼叫數均已獨立重算。浮點部分另核原始輸入儲存值、det 的上下溢、slogdet 與解析 log 值，保留每項數值容許誤差與實際差距。

實際程式：`.qa/20261116-thirtysixth-determinants2016-peer-numerical.py`。完整逐項紀錄：`sources/notes/20261116-thirtysixth-determinants2016-peer-main-numerical.json`。

沒有 import 作者程式、重跑作者主流程或修改原始輸出。Notebook seed 73 將另列獨立報告。
