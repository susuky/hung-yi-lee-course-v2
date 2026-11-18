# 第 49 篇互動頁程式與解析算例互審

結果：**passed**。

完整讀取 HTML 與 45 行實際 JavaScript；使用獨立 SymPy 的精確矩陣冪次與逆矩陣座標，比較 143 組算例、6435 個值，全部差值為 0。另執行 12 組實際 input/change/reset 事件情境，共 2600 項 JavaScript 檢查。

A 的 −3 到 12 次方、B 的 0 到 12 次方均涵蓋四種向量；另核三個特徵方向及 B 的短鏈方向。改算子時的負次方歸零、零向量、分數輸入、整數次數取整、上下限、空欄復原與重設皆通過。

此報告使用 DOM 屬性與事件替身執行原始 JavaScript；實際瀏覽器版面、原生輸入與鍵盤操作由 root 驗收。

來源：assets/demos/operator-diagonalization2016.html
