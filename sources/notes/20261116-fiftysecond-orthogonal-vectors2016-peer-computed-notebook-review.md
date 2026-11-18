# 正交向量：數值、Notebook 與圖片互審

結果通過。原課的正交條件、非零正交向量的獨立性證明、單位化，以及延伸的矩陣與能量例子，和保存的計算資料一致。Notebook 可改的九格已實際執行 68 組輸入；兩處圖片問題修正後也已重看。

## 保存的數值

|資料|陣列|保存數值|比較組數|核對值數|
|---|---:|---:|---:|---:|
|主文 seed 52|491|1917|3162|4321|
|Notebook seed 73|485|1880|3121|4231|
|Notebook 自訂輸入|221|985|1412|2219|
|合計|1197|4782|7695|10771|

獨立計算從原始分量出發，重建每個陣列；零空間從 RREF 的自由欄自行建立，參數族直接使用長度平方與秩的閉式條件。保存的精確式和繪圖用浮點值逐項吻合。

## Notebook 的實際操作

23 格中有 11 格程式、9 張輸出圖，整本原始執行沒有錯誤。68 組操作包含 49 組有效輸入與 19 組有明確錯誤訊息的預期拒絕，實際產生 49 張圖，另核對 1127 個控制陣列、7674 組比較與 10783 個值。

操作涵蓋單向量、零向量與相依欄、加入 1–3 個零欄、有理數與根式、全零或負係數、非正交正規化、共線方向、四維縮放、全部非空方向子集，以及參數族的秩 0–3。圖例修正後又執行原設定與反向共線設定，86 個陣列、552 組比較、444 個值通過。

## 圖片與修正

14 張原課幀、12 張計算圖、9 張 Notebook 圖、12 張控制代表圖，共 47 張最終圖片均以原尺寸閱讀。分配律原幀改成 4:48，展開列清楚；二維方向圖的圖例移到圖框下方，反向共線的橘色箭頭端點也完整呈現。

本次直接讀到主計算、唯一整本 Notebook、獨立數值、68 組控制，以及最後局部刷新原進程的 exit 0。原主資料與 seed 73 建立流程沿用已完成的執行；作者的 custom 保存資料維持原樣。

## 詳細紀錄

- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-numerical.json`
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-notebook-controls.json`
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-native-review.json`
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-legend-fix.json`
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-root-frame-fix.json`
