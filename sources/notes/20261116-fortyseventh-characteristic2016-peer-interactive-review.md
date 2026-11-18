# 特徵多項式互動頁獨立複核

狀態：passed。

完整讀取 HTML、CSS 與 JavaScript，實際執行頁面程式的計算函式與事件處理。共 50 個案例、355 組檢查、503 個比較值。

涵蓋原課根 −3／5、旋轉複根、重根、零矩陣、兩實根、奇異與非奇異位移、負角度及相鄰直角、近重根的數值秩門檻、按根找核方向、自訂矩陣與重設。SVG 的座標均為有限值。正式瀏覽器的版面與鍵盤操作由根代理完成。

- Default then root 5：q(t)=0, numeric rank1/nullity1; selected vector maps close to zero.
- 90° rotation preset：Complex roots0±1i, real shifted matrixrank2; q(t)>0.
- Repeated-root preset, then angle90：Single root3; e2 maps e1 at t3, numericrank1.
- Zero matrix preset：Output point0, rank0/nullity2; root0 selectable.
- Custom [1,2;3,4], t0, angle90：q=-2, output(2,4), rank2.
- Angle-number -90 and a value just below90：Signed cardinal exact and adjacent angle preserved.
- Clear one matrix field; restore; Reset：Finite-number message during empty input; valid recovery; default source restored.
- Narrow mobile viewport and keyboard root controls：Both SVG panels and polynomial fit; inputs/buttons operable.
