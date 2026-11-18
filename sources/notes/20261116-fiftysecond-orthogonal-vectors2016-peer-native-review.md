# 正交向量：圖片互審

47 張最終圖片全部看過：14 張原課幀、12 張計算圖、9 張 Notebook 圖、12 張改參數代表圖。

原課的正交定義、零向量反例、逐項內積證明、正規化步驟都有對應畫面。計算圖的標示與獨立核算一致；Notebook 改參數後的零向量、共線、矩形矩陣與各種秩也都有可讀的實際輸出。

本次修正兩處：分配律原幀換成 4:48，讓展開列直接出現在圖中；二維方向圖的圖例移到下方，反向共線時仍看得見完整箭頭。兩處都已重看最終圖片。

## 每張圖片

### 原課關鍵幀

- `assets/frames/legacy-la2016-spring-t01-r025-1/t048000.png`：原始三向量完整出現，分量與核心資料一致。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t024000.png`：定義要求不同索引的向量兩兩內積為零。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t088000.png`：單元素集合以藍框標示，與空配對條件一致。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t160000.png`：獨立性提問與零向量提示，銜接後續非零條件。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t216000.png`：非零正交向量定理與零線性組合假設完整可見。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t248000.png`：與固定 v_i 做內積的初始式完整可見。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t288000.png`：替換 280 秒後，下列逐項展開係數與向量的內積；上列右側 0·v_i=0 可見。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t336000.png`：交叉項消去後留下 c_i||v_i||²，非零條件以紅字強調。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t352000.png`：藍色箭頭接到 c_i=0，對應每一個索引。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t368000.png`：所有係數皆為零的證明結尾完整。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t376000.png`：單位正交的定義完整。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t512000.png`：第一支向量除以 sqrt(14) 的正規化步驟可讀。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t544000.png`：三支正規化向量與 Yes 結論完整。
- `assets/frames/legacy-la2016-spring-t01-r025-1/t552000.png`：單位向量的補充藍框可見。

### 主文計算圖

- `assets/figures/orthogonal-vectors-2016/01-source-three-directions.webp`：三個向量共用原點；分量放在外側圖例，三維刻度與箭頭清楚。
- `assets/figures/orthogonal-vectors-2016/02-pairwise-products.webp`：三組分量乘積各自相加為零；正負柱與數值符合原向量。
- `assets/figures/orthogonal-vectors-2016/03-gram-diagonal.webp`：Gram 對角為 14、3、42，非對角全零。
- `assets/figures/orthogonal-vectors-2016/04-zero-vector.webp`：第四個零欄產生零 Gram 列欄與非平凡零空間係數。
- `assets/figures/orthogonal-vectors-2016/05-coefficient-isolation.webp`：x=(14,-12,8) 的三個內積為 14、-6、126，恢復係數 1、-2、3。
- `assets/figures/orthogonal-vectors-2016/06-orthogonal-energy.webp`：方向能量 14+12+378 與座標能量 196+144+64 同為 404。
- `assets/figures/orthogonal-vectors-2016/07-normalization-lengths.webp`：三個原長度 sqrt(14)、sqrt(3)、sqrt(42) 正規化後均為 1。
- `assets/figures/orthogonal-vectors-2016/08-normalized-directions.webp`：單位方向的外側分量與正規化數值一致，三維刻度可辨。
- `assets/figures/orthogonal-vectors-2016/09-two-counterexamples.webp`：兩個面板的內積與秩清楚；圖例已移到圖框外，刷新後箭頭與完整分量均可讀。
- `assets/figures/orthogonal-vectors-2016/10-four-dimensional-family.webp`：四維原矩陣、除以 2 的 Q、Q^TQ=I4 逐項一致。
- `assets/figures/orthogonal-vectors-2016/11-rectangular-columns.webp`：3×2 的 Q、2×2 的 Q^TQ 及 3×3 的 QQ^T 尺寸與完整數值正確。
- `assets/figures/orthogonal-vectors-2016/12-parameter-family.webp`：13 組參數的長度平方表與同列秩水平條對齊；秩 0–3 各分支可讀。

### Notebook

- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-005-03.png`：自訂三個長度 3 的正交向量、外側分量圖例清楚。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-007-02.png`：四欄 Gram 與零空間係數 (0,0,0,1) 對照正確。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-009-01.png`：x=(-2,9,4)、內積 28、3、-42，恢復係數 2、1、-1。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-011-01.png`：方向能量 14、12、42 與座標平方 36、16、16，兩邊總和均為 68。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-013-02.png`：原長度 2sqrt(14)、sqrt(3)、sqrt(42) 正規化為 1。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-015-01.png`：原第二向量 (2,1) 正規化後為 (2/sqrt(5),1/sqrt(5))；fresh 外側圖例清楚。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-017-01.png`：帶正負縮放的四維矩陣、正規化 Q 與單位 Gram 一致。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-019-01.png`：保留第 1 與第 3 方向，Q 為 3×2；QQ^T 的三分之一分數表正確。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-notebook-images/cell-021-01.png`：五組參數依序得到秩 3、1、2、0、3，表格與條形圖逐列對齊。

### 改參數代表圖

- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/vectors-zero-and-directions.png`：零向量留在圖例；兩支非零箭頭與座標清楚。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/vectors-singleton.png`：單一三維向量的外側圖例與箭頭完整。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/zero-count-three.png`：六欄 Gram 與三個零空間基底欄完整可讀。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/isolation-two-dimensional.png`：二維 x=(8,-1)、內積 15、-10，恢復係數 3、-2。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/energy-zero.png`：所有係數為零時，兩邊皆顯示三個零與總和 0。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/normalization-nonorthogonal.png`：非正交向量各自縮成長度 1，原長度 1、sqrt(5) 顯示正確。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/comparison-collinear-negative.png`：修正後左、右負向橘色箭頭端點完整，圖例位於圖框下方；內積 -2、-1，秩皆為 1。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/four-dimensional-surd.png`：根式與負縮放的四維欄向量、單位正負二分之一與 Q^TQ=I4 一致。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/partial-0.png`：單一方向 Q 為 3×1，Q^TQ=1；QQ^T 的十四分之一分數正確。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/partial-0-1-2.png`：完整三方向時 Q 為 3×3，兩側乘積皆為單位矩陣。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/scan-zero-branches.png`：四列各涵蓋秩 0、1、2、3，零參數與長度平方對應清楚。
- `sources/notes/20261116-fiftysecond-orthogonal-vectors2016-peer-control-images/scan-many.png`：十列參數、長度平方與秩對齊，文字沒有擠壓或裁切。

