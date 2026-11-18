# 第 53 篇原尺寸圖像互審

最終 86 張圖已逐張閱讀通過：24 張原影片畫面、24 張計算圖、19 張 Notebook 圖、19 張改參數後的圖。

## 原影片畫面

- 192 秒：原課把兩種基底放在同一頁：orthogonal 要求兩兩正交；orthonormal 再要求每個向量長度為 1。（assets/frames/legacy-la2016-spring-t01-r026-1/t192000.png）
- 200 秒：標準基底的三個方向各占一個座標軸，內積為 0，長度都是 1。（assets/frames/legacy-la2016-spring-t01-r026-1/t200000.png）
- 448 秒：把 u 展開後，兩邊都和 vᵢ 做內積。這一步把整組未知係數拆成各自可算的量。（assets/frames/legacy-la2016-spring-t01-r026-1/t448000.png）
- 472 秒：剩下的係數乘著 vᵢ·vᵢ，所以要除以 ||vᵢ||² 才得到 cᵢ。（assets/frames/legacy-la2016-spring-t01-r026-1/t472000.png）
- 480 秒：原課接著問：如果改用正交單位基底，係數會怎麼變？每個分母都變成 1，內積就直接給出座標。（assets/frames/legacy-la2016-spring-t01-r026-1/t480000.png）
- 600 秒：原課用這組正交基底展開 u=(3,2,1)。向量分量不像標準座標軸那麼整齊，內積公式仍能直接使用。（assets/frames/legacy-la2016-spring-t01-r026-1/t600000.png）
- 752 秒：原課把剛才的展開公式延伸到投影：對任意 u，沿各個正交基底取出的分量加起來，便落在 W 中。（assets/frames/legacy-la2016-spring-t01-r026-1/t752000.png）
- 928 秒：原課把正交基底排成矩陣 C。CᵀC 的非對角位置是交叉內積，因此全部為 0。（assets/frames/legacy-la2016-spring-t01-r026-1/t928000.png）
- 1456 秒：原影片開始顯示 Gram–Schmidt 的公式。第一支向量直接取 v₁=u₁，作為接下來投影的基準。（assets/frames/legacy-la2016-spring-t01-r026-1/t1456000.png）
- 1488 秒：第二支輸入 u₂ 減去它在 v₁ 上的投影，留下 v₂。（assets/frames/legacy-la2016-spring-t01-r026-1/t1488000.png）
- 1504 秒：中央的完整公式在影片中清楚可見：第三步投影到 v₁ 與 v₂，再將兩項一起扣除。（assets/frames/legacy-la2016-spring-t01-r026-1/t1504000.png）
- 1560 秒：第 k 步把前 k−1 個正交方向的投影全部扣掉。這個樣式可以一路重複。（assets/frames/legacy-la2016-spring-t01-r026-1/t1560000.png）
- 1624 秒：原課列出新向量非零、各個前綴張成相同空間，以及兩兩正交。這三個性質合起來，才完成新的基底。（assets/frames/legacy-la2016-spring-t01-r026-1/t1624000.png）
- 1688 秒：動畫中的原始方向叫 vᵢ，正交化後叫 uᵢ，和本講義前後採用的名字相反。下面依紅、綠、藍三個方向閱讀。（assets/frames/legacy-la2016-spring-t01-r026-1/t1688000.png）
- 1720 秒：綠色原向量減去紅色方向上的投影後，留下與紅色垂直的綠色方向。（assets/frames/legacy-la2016-spring-t01-r026-1/t1720000.png）
- 1736 秒：藍色先移除沿紅色的分量，得到中間殘差；接下來還要處理沿新綠色的部分。（assets/frames/legacy-la2016-spring-t01-r026-1/t1736000.png）
- 1744 秒：藍色中間殘差再扣掉綠色投影。黃色平行四邊形展示相減後留下的藍色方向。（assets/frames/legacy-la2016-spring-t01-r026-1/t1744000.png）
- 1760 秒：動畫最後把三支正交箭頭正規化，得到長度都為 1 的 e₁、e₂、e₃。（assets/frames/legacy-la2016-spring-t01-r026-1/t1760000.png）
- 2248 秒：原課回到一般式，指出每個前綴的 span 相等。用兩邊都能組回對方，就能把這句話證明完整。（assets/frames/legacy-la2016-spring-t01-r026-1/t2248000.png）
- 2256 秒：原課用歸納法處理第 n+1 個向量；需要證明它與所有前面方向的內積都為 0。（assets/frames/legacy-la2016-spring-t01-r026-1/t2256000.png）
- 2280 秒：原課輸入三支四維向量，已知它們是 W 的一組基底。接下來逐步找出 W 的正交基底。（assets/frames/legacy-la2016-spring-t01-r026-1/t2280000.png）
- 2312 秒：原課先算出 u₂·v₁=4，再除以 ||v₁||²=4，因此第二步扣掉的係數剛好是 1。（assets/frames/legacy-la2016-spring-t01-r026-1/t2312000.png）
- 2344 秒：影片第三步的第二個分子誤寫為 u₃·u₂；代入的 −1 實際來自 u₃·v₂。PDF 使用正確的 v₂，以下計算也沿用 v₂。（assets/frames/legacy-la2016-spring-t01-r026-1/t2344000.png）
- 2352 秒：原課得到 S′={v₁,v₂,v₃}，再把第三支乘 4，寫成整數分量的正交基底。（assets/frames/legacy-la2016-spring-t01-r026-1/t2352000.png）

## 計算圖

- 1：三個內積 10、4、8 除以 14、3、42，得到 5/7、4/3、4/21。（assets/figures/orthogonal-basis-2016/01-coordinate-division.webp）
- 2：逐分量相加恢復 (3,2,1)，分數與列標均可讀。（assets/figures/orthogonal-basis-2016/02-coordinate-reconstruction.webp）
- 3：50/7、16/3、32/21 相加為 14。（assets/figures/orthogonal-basis-2016/03-orthogonal-energy.webp）
- 4：平面、u、w、z 箭頭與外側完整座標圖例可辨；修正後視角通過。（assets/figures/orthogonal-basis-2016/04-partial-projection.webp）
- 5：Gram 對角 14、3 與逆矩陣對角 1/14、1/3 正確。（assets/figures/orthogonal-basis-2016/05-gram-reciprocal.webp）
- 6：Cᵀu=(10,4)、D 換成係數，C 組回 (43,58,17)/21。（assets/figures/orthogonal-basis-2016/06-projection-three-products.webp）
- 7：原輸入、投影 (.5,.5)、殘差 (.5,-.5) 三面板清楚；修正後標題無重疊。（assets/figures/orthogonal-basis-2016/07-two-dimensional-gs.webp）
- 8：U 的三支四維輸入和 Gram [[4,4,5],[4,6,4],[5,4,7]] 正確。（assets/figures/orthogonal-basis-2016/08-four-dimensional-input.webp）
- 9：u₂ 逐項扣除一份 v₁，殘差 (1,0,-1,0) 的負值可讀。（assets/figures/orthogonal-basis-2016/09-second-residual.webp）
- 10：第三步總投影與殘差 (1,-1,1,-1)/4 可逐項對照。（assets/figures/orthogonal-basis-2016/10-third-residual.webp）
- 11：V 及 Gram diag(4,2,1/4) 正確。（assets/figures/orthogonal-basis-2016/11-orthogonal-gram.webp）
- 12：三步殘差長度平方 4、2、1/4，前綴秩 1、2、3。（assets/figures/orthogonal-basis-2016/12-prefix-spaces.webp）
- 13：Q 的根式數值與 QᵀQ=I₃ 一致。（assets/figures/orthogonal-basis-2016/13-normalized-basis.webp）
- 14：上三角 T 的 1、5/4、-1/2 係數與 VT=U 正確。（assets/figures/orthogonal-basis-2016/14-triangular-change.webp）
- 15：R 對角 2、√2、1/2，QR 正確重建 U。（assets/figures/orthogonal-basis-2016/15-qr-factorization.webp）
- 16：P 保留分量 1、3，平均分量 2、4；I-P 顯示差值。（assets/figures/orthogonal-basis-2016/16-four-dimensional-projector.webp）
- 17：新 x=(2,3,-1,5)、w=(2,4,-1,4)、z=(0,-1,0,1) 分組清楚。（assets/figures/orthogonal-basis-2016/17-project-new-vector.webp）
- 18：投影方向能量 81/4、9/2、49/4 加殘差 2，合計 39。（assets/figures/orthogonal-basis-2016/18-projection-energy.webp）
- 19：相依第三欄殘差為 0；秩維持 2。（assets/figures/orthogonal-basis-2016/19-dependent-input.webp）
- 20：零向量與冗餘方向的殘差 0、2、0、2，秩 0、1、1、2。（assets/figures/orthogonal-basis-2016/20-zero-and-redundancy.webp）
- 21：原順序、反向、縮放各自的 Q 可比較，投影差皆為 0。（assets/figures/orthogonal-basis-2016/21-order-and-rescaling.webp）
- 22：原欄只正規化的 Gram 交叉項與 GS 後 I₃ 對照清楚。（assets/figures/orthogonal-basis-2016/22-normalizing-is-not-gs.webp）
- 23：CGS、MGS、QR 正交與重建誤差分列，科學記號負號完整。（assets/figures/orthogonal-basis-2016/23-floating-errors.webp）
- 24：CGS 的 .5 交叉項與 MGS、QR 的微小交叉項均以實際數值顯示。（assets/figures/orthogonal-basis-2016/24-floating-gram.webp）

## Notebook 圖

- 5：三方向的長度平方、內積與座標一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-005-01.png）
- 7：投影、殘差與平面的視角及圖例清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-007-01.png）
- 9：改基底長度後的係數與原向量重建一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-009-01.png）
- 11：二維投影三步與外側圖例清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-011-01.png）
- 13：第二個四維殘差的逐分量柱狀圖正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-013-01.png）
- 15：第三個四維殘差的逐分量表格正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-015-01.png）
- 17：正交基底與對角 Gram 一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-017-01.png）
- 19：每一步殘差及前綴秩一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-019-03.png）
- 21：正規化後 Q 與 QᵀQ 正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-021-01.png）
- 23：T 的上三角係數及 VT 重建一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-023-01.png）
- 25：R 與 QR 重建一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-025-01.png）
- 27：P 與 I-P 的四維分量解讀清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-027-01.png）
- 29：新向量、投影及垂直殘差一致。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-029-01.png）
- 31：正交方向與殘差能量相加回原長度平方。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-031-01.png）
- 33：相依輸入的零殘差與秩顯示清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-033-01.png）
- 35：零向量與冗餘輸入的保留方向數正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-035-01.png）
- 37：三種基底的 Q 可比較，空間投影維持相同。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-037-02.png）
- 39：只除長度與 Gram–Schmidt 的 Gram 差異清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-039-00.png）
- 41：兩種誤差與三種演算法分列，負指數與非零微小值可讀。（sources/notes/20261116-fiftythird-orthogonal-basis2016-notebook-images/cell-041-02.png）

## 改參數後的圖

- coordinates-singleton：單支正交方向：長度平方 9、內積 4、係數 4/9。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/coordinates-singleton.png）
- partial-normal：向量全在法向方向時，w=0、z=x；圖例可辨重合箭頭。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/partial-normal.png）
- rescaled-negative：負縮放後的分量仍逐列組回 (1,2,3)。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/rescaled-negative.png）
- plane-negative：負分量二維輸入、(1/2,-1/2) 投影、(-3/2,-3/2) 殘差與外側圖例清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/plane-negative.png）
- second_step-new：新四維第二步：4/5、2/5 投影與負殘差可逐項對照。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/second_step-new.png）
- third_step-new：新第三步投影 (7,18,-1,9)/13、殘差 (-7,-5,14,17)/13 顯示清楚。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/third_step-new.png）
- gram-dependent：相依輸入只保留兩支方向，Gram diag(4,2)。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/gram-dependent.png）
- normalization-dependent：相依輸入正規化後 Q 為 4×2，QᵀQ 為 I₂。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/normalization-dependent.png）
- prefixes-zero：全零輸入的兩步殘差與秩皆清楚標為 0。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/prefixes-zero.png）
- triangular-three-dimensional：三維新例 T 與 VT=U 矩陣大小和分數正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/triangular-three-dimensional.png）
- qr-five-dimensional：五維輸入的 R 與 5×3 重建矩陣可完整閱讀。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/qr-five-dimensional.png）
- projector-zero：零空間 P=0、I-P=I₂ 正確。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/projector-zero.png）
- new-vector-normal：法向新向量投影全為 0、殘差等於輸入。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/new-vector-normal.png）
- energy-zero-space：零空間只有垂直殘差能量 13，總和也是 13。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/energy-zero-space.png）
- dependent-zero：相依係數設 0 後第三步殘差為 0、秩停在 2。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/dependent-zero.png）
- redundancy-all-zero：全部零向量的兩面板各步皆為 0。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/redundancy-all-zero.png）
- order-three-dimensional：三維新例在反序與非零縮放後投影差維持 0。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/order-three-dimensional.png）
- normalize-alone-already-orthogonal：原本已正交的輸入，浮點 Gram 的極小非零值用科學記號顯示。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/normalize-alone-already-orthogonal.png）
- floating-including-zero：p=0、2、8 的 CGS/MGS/QR 雙誤差圖，實際點與負指數均可讀。（sources/notes/20261116-fiftythird-orthogonal-basis2016-peer-control-images/floating-including-zero.png）

## 修正後的原幀

304→200、496→480、1712→1720、1728→1736；四張新資產均已重新以原尺寸確認。928 秒 alt 已改成畫面實際出現的 C 與投影公式。

全部列入本紀錄的圖皆為最終版本；被替換的舊幀與候選副本另記在 JSON，未計入 86 張。
