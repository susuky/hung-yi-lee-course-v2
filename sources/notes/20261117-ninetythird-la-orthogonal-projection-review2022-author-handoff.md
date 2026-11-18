# 第93批：2022正交投影複習

已完成11張原片幀的段落對照與圖說，另修正正交基底第27題解答的一筆TeX轉義。正式講義與共享目錄尚未修改。

## 原片對照

| 原片 | 講義／段落 | 圖說 |
|---|---|---|
| 02:24 | orthogonal-projection-2016/linearity-from-unique-decomposition | 圖中的輸入 \(u\) 對應正文的 \(v\)。倍乘或相加後，兩部分仍分別落在 \(W\) 與 \(W^\perp\)，唯一分解便讓投影跟著倍乘、相加。 |
| 04:06 | orthogonal-projection-2016/the-residual-is-perpendicular-to-the-whole-space | 圖中的 \(z=u-w\) 垂直於平面 \(W\) 的每個方向。實算時，讓殘差與 \(W\) 的整組基底做內積，結果都應為零。 |
| 04:42 | orthogonal-projection-2016/closest-point-by-pythagoras | 從垂足 \(w\) 移到另一點 \(w'\)，平方距離多出 \(\|w-w'\|^2\)；\(w'=w\) 時相等，\(w'\ne w\) 時才是圖中的嚴格大於。 |
| 05:48 | orthogonal-projection-2016/projecting-twice-and-projecting-to-extremes | 圖中的 \(u\) 在平面外，\(P_Wu=w\)；\(v\) 已在 \(W\) 裡，所以 \(P_Wv=v\)。第一次投影後已到 \(W\)，再投一次便留在原處。 |
| 08:30 | orthogonal-projection-2016/why-the-gram-matrix-is-invertible | \(C\) 的 \(k\) 欄是一組基底，故 \(C^TC\) 的大小為 \(k\times k\) 且可逆。左右再乘 \(C\) 與 \(C^T\)，得到作用在 \(\mathbb R^n\) 的 \(n\times n\) 投影矩陣。 |
| 09:30 | orthogonal-basis-2016/coefficient-formula | \(u\) 已在 \(W\) 裡時，和第 \(i\) 支基底做內積，其他正交方向的項都消失，留下係數 \(c_i=(u\cdot v_i)/\|v_i\|^2\)。 |
| 10:30 | orthogonal-basis-2016/projection-general | \(u\) 可以在 \(W\) 外；同一組內積係數組成它的投影 \(w\)。因為 \(u-w\) 與各 \(v_i\) 正交，\(u\cdot v_i=w\cdot v_i\)，所以分子仍直接用原向量 \(u\)。 |
| 11:18 | orthogonal-basis-2016/matrix-projection | 這張圖用 \(D\) 表示 \(C^TC\)，因此寫 \(P_W=CD^{-1}C^T\)。本節的 \(D\) 已定義成 \((C^TC)^{-1}\)，所以寫成 \(CDC^T\)；每一欄的內積都除以對應的長度平方。 |
| 13:30 | orthogonal-projection-2016/when-the-original-system-has-no-solution | 把 \(b\) 投到 \(W=\operatorname{Col}A\)，最近的可達輸出就是 \(Az=P_Wb\)。圖中的 \(z\) 是待求係數向量；相應殘差為 \(b-Az\)，與 \(A\) 的每一欄正交。 |
| 14:54 | orthogonal-projection-2016/what-the-line-fitting-error-measures | 四個紅點是資料；綠色線段量固定 \(x_i\) 下的 \(y\) 值差。把這些差平方後加總，就是直線擬合要縮小的誤差。 |
| 15:00 | orthogonal-projection-2016/stack-the-data-into-a-design-matrix | 把所有 \(y_i\) 排成 \(y\)，常數欄與輸入欄排成 \(C=[\mathbf1\ x]\)，整串誤差就是 \(e=y-Ca\)。當 \(x_i\) 不全相同，兩欄獨立，截距與斜率有唯一解；同 \(x\) 的情形見本章「全部 x 都相同時，斜率可以自由改」。 |

## 整合方式

以existing-patches的append_html追加到fresh-read正文；以existing-text-patches修復第27題。兩份candidate只供預覽。第92批同時增加basis新內容，整合時保留其新增段落。

## 已確認的閱讀與顯示

影片36段ASR已讀；root完整讀168候選幀及6接觸表。作者原尺寸對照採用的11幀。PDF1–16頁由continue88_peer讀，17–31頁由本作者讀，31頁全文已由root與peer讀。projection全部75節、36詳解及24MC已讀；basis全篇由continue88_peer讀，本作者重讀圖說落點與第27題。

57個圖說公式通過KaTeX。原第27題的begin/end曾被排成字母；修正後MathML中只剩正確的式子。新增圖片分布為projection 8張、basis 3張。新增章節、題目、Notebook均為0。
