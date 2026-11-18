# 線性函數與座標：完整數值互審

狀態：passed。主例、seed73 新例與七組 Notebook 自訂題共 **833 個陣列、33,154 個保存值**，完成 **4,758 組／77,427 個值比較**。823 個精確分數陣列全部吻合，10 個圓周浮點陣列最大差為 9.44×10⁻¹⁶。

主例與 Notebook 各有 12 個新矩陣，合計 71 組消去、516 次列操作。每步左乘矩陣與中間狀態皆逐一核算，終點另以 SymPy RREF 對照。鏡射、斜基底的 Gram 矩陣、三維換基底、三對輸入輸出恢復映射、少一組觀測的映射族，以及兩端不同基底的矩形映射均已覆蓋。

Notebook 另外實際操作 **27 組參數**，115 組／527 個值比較通過，包括負向量、負尺度、零尺度、相依輸入、二至四維新例與消去步驟 0–7。這些操作另列在 control 報告，未加入上面的保存陣列比較數。

三份數值程序與兩份控制項程序均已親讀實際 exit 0。審查採獨立 SymPy 與解析計算，作者保存輸出維持原狀。

## 分項報告

- sources/notes/20261116-fortyfourth-function-coordinate2016-peer-numerical-main.json：2,333 組／38,685 個比較值。
- sources/notes/20261116-fortyfourth-function-coordinate2016-peer-numerical-notebook-seed73.json：2,326 組／38,363 個比較值。
- sources/notes/20261116-fortyfourth-function-coordinate2016-peer-notebook-custom-numerical.json：99 組／379 個比較值。
