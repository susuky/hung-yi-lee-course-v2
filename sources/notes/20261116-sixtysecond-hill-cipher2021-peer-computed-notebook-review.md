# Hill Cipher：獨立數值與 Notebook 互審

狀態：**passed**。正文、題目、可改 Notebook 與全部採用圖面均已通過，可交正式頁面整合。

## 獨立計算

五份作者保存資料共 **818 個陣列、9,684 個值、437 項文字／數值 facts、149 組案例**，全部以獨立整數與 SymPy 實作重算。範圍包括 main、Notebook seed86、預設 custom、作者改參數結果，以及全部 36 題全解資料。驗算直接重建字元欄、餘因子、模反矩陣、歐幾里得係數與每個高斯消去中間狀態。

## 可改 Notebook

實際修改全部 **51 個參數**，執行 **21 個控制格與 2 個既定邊界案例**。這批新增保存 **135 個陣列、1,466 個值**，每一項與獨立公式相符。連同作者資料，合計 **953 個陣列、11,150 個值、172 組案例**。

兩個邊界為 NUMBER=26、MODULUS=26 的無反元素情形，以及模17的奇異矩陣消去。原作者 main 與整本 Notebook 的原始程序均親讀到 exit0，整本47格、23個程式格、21張圖已實際執行。

## 圖面與文字

逐張 native 閱讀 **96 張唯一圖**：22 原幀、6 官方投影片、24 主計算圖、21 Notebook 輸出、23 變參數／邊界輸出。50 節正文、36 題詳解與 24 題選擇題均已完整閱讀。

四處圖面問題已閉合：

- 歐幾里得標題改為「把最後的非零餘數回代」。
- 模合成數的可逆判準改用 gcd(detmod, modulus)=1，並顯示行列式餘數與 gcd；模26的餘數13已正確標為不可逆。
- 行列式掃描圖例移到圖外下方，三份講義 HTML 的最終圖片高度同步為722。
- 可改 N 的金鑰還原標題改為「從已知明文找金鑰」，預設三字與原二字案例都重新執行、重新讀圖。

僅刷新相關主圖、Notebook17／23／43與同一批受影響控制；原數值 packet 未寫入或重建。所有 finding 均已解決。

## 詳細記錄

- 20261116-sixtysecond-hill-cipher2021-peer-independent-numerics.json
- 20261116-sixtysecond-hill-cipher2021-peer-controls.json
- 20261116-sixtysecond-hill-cipher2021-peer-native-review.json
- 20261116-sixtysecond-hill-cipher2021-peer-source-content-review.json
- 20261116-sixtysecond-hill-cipher2021-peer-display-fix.json
- 20261116-sixtysecond-hill-cipher2021-peer-display-legend-fix.json
- 20261116-sixtysecond-hill-cipher2021-peer-dimension-sync.json
- 20261116-sixtysecond-hill-cipher2021-peer-recovery-title-fix.json

各實算原程序與 exit0 觀察列在同名 canonical JSON，個別圖片的 native-view 編號列在圖面報告。
