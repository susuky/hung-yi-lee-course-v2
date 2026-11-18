# 行列式講義獨立數值複核

主實算、Notebook seed73主流程及自訂附加題全部通過。共8,991組核對、36,579比較值，涵蓋621陣列／12,534保存值及121次精確列運算。

主流程303陣列、Notebook主流程304陣列、附加題14陣列。獨立程式使用Fraction、Bareiss、Gaussian elimination、排列cycle parity及shoelace公式，完整重算餘因子、伴隨矩陣、Cramer換欄、三對角六週期、27分枝與全部保存列操作。浮點部分分開核對精確設計值、實際存入的二進位值及det/slogdet輸出。

Notebook附加題的原check process已觀察exit0；未匯入作者程式，沒有重新執行作者主流程或模型訓練。

分項報告：

- sources/notes/20261116-thirtysixth-determinants2016-peer-main-numerical.json
- sources/notes/20261116-thirtysixth-determinants2016-peer-notebook-main-numerical.json
- sources/notes/20261116-thirtysixth-determinants2016-peer-notebook-extras-numerical.json
