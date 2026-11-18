# 線性算子的對角化：作者交接

完整稿：sources/notes/20261116-fortyninth-operator-diagonalization2016-lesson.json。65 節（59 主節、6 題組），24 選擇題與 36 開放詳解；正文 16 原片幀與 24 實算圖。Notebook 43 格、21 程式格、19 張 PNG 均實際執行並逐張原尺寸閱讀。獨立互審已涵蓋全部正文、60 題、主／新 seed 73／自訂資料與互動計算。

## 來源與主線

9 頁 PDF、9 張 PPT、38 段完整 ASR、5 張接觸表與 16 張採用原幀均讀完。兩個原課算子完整展開特徵空間的列消去、P 與 Q 的逆、四條座標箭頭、矩陣整數冪，以及第二例缺少方向時的短鏈。原片最後 PageRank 為預告；本篇延伸採兩篇指定論文的小圖、跳轉與收斂例。

Langville–Meyer 全文 27 頁與 7 頁原尺寸核讀：sources/notes/20261116-fortyninth-operator-diagonalization2016-author-pagerank-langville-meyer2005-reading.json。
Bryan–Leise 全文 13 頁；完整獨立來源互審：sources/notes/20261116-fortyninth-operator-diagonalization2016-peer-pagerank-bryan-leise2006.json。

## 固定數值與畫面

獨立數值共 2,203 陣列、37,042 保存值、13,214 組／84,364 比對值，371 次列運算全數通過；0 訓練更新。Notebook 73 組原控制及 cell19 另外 15 組目前 VECTOR 分支均通過。互動頁 143 個解析算例及 12 個事件情境通過。

main01／10／21 與 Notebook17／19／31 的圖例已移出資料區。cell19 在格內重算 VM=EM@V；全部預設保存資料保持。765 式 KaTeX 零錯、零警告，97 次本機連結有效。第36題已明列有限維實向量空間。

## 交由 root 接續

正式稿與共用目錄整合、桌機／手機閱讀及互動瀏覽測試。獨立互動頁為 assets/demos/operator-diagonalization2016.html；預設 A、v=(1,2,4)、k=1。完整控制、預期輸出、圖片清單與 actual exit 0 程序列在同名 JSON。
