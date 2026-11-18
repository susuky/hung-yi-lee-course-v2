# 2022 期中複習與既有講義對照

沿 linear-algebra-midterm-review-2021 擴充。既有 65 節、36 詳解與 24 選擇題保留。

## 新增來源內容

- 第 16 頁：Q1：V∩W 與 v+W。交集證明；v+W 為子空間 iff v∈W；原圖右側標 V∪W。
- 第 17 頁：Q8：三個集合是否為子空間。x+y≥0 不封閉於負倍率；x+y+z=1 不含零；Ay+xb 為三欄的 span，第三欄=2×第二欄−第一欄。
- 第 18,19,20,21,22,23 頁：基底定義、平面基底與 Q5 換基底。零空間採空基底；兩支獨立向量須先屬於已知二維空間；以 sum u_i 替換 u1 仍為基底。
- 第 30 頁：Q3：RREF 與 dim Null(Bᵀ)。A 為 4×5、秩 3；B 為 Null A 的 5×2 基底欄矩陣；nullity Bᵀ=3。
- 第 37 頁：乘積欄空間與左／右乘的核。Null A⊆Null PA；Null AQ 與 Null A 可互不包含，採原題非零 2×2 反例。
- 第 42 頁：Q7：五階行列式。兩次列交換及加列，det=4。
- 第 43 頁：全 1 與四個對角 2 的五階行列式。R2–R5 各減 R1，det=1。

## 可沿用既有完整推導

- 新 PDF 第 3,4,5 頁 → linear-rules, injective-onto, standard-images, prescribed-basis, prescribed-2014, composition, composition-rank, composition-dimensions, composition-injective。
- 新 PDF 第 7,8,9,10,11 頁 → inverse-meaning, inverse-2018, inverse-sides, inverse-properties, row-operation-matrix。
- 新 PDF 第 12,13,15 頁 → invertible-independence, rows-independence, row-relations-example, sum-versus-union, sum-proof。
- 新 PDF 第 24,25,26,27,28,29,31 頁 → spaces-definitions, spaces-after-rref, linked-three-spaces, linked-column-row, linked-null, row-column-location, transpose-range-dimensions, coordinate-linearity, rank-nullity, elementary-left-columns, elementary-left-rows, elementary-right-columns, elementary-right-null, elementary-left-null。
- 新 PDF 第 33,34,35,36 頁 → rank-many-faces, product-column, product-invertible-right, product-rectangular-right, bottleneck-proof, row-column-rank-proof, product-min-rank, product-rank-loss, rank-factorization。
- 新 PDF 第 39,40,41,44,45,46,47 頁 → det-row-operations, det-triangular, det-2018, det-2012。

2022 PDF 沒有舊稿開頭 2013／2014 聯立系統與 2015 反推 RREF 題，正式講義保留那些已完成節次與原來源。

## 正文需寫明的條件

- 第 4 頁：T(1,0)=(2,3,0)、T(2,1)=(1,2,1)，故 A=[[2,−3],[3,−4],[0,1]]；ASR 跟 PDF 的負號與末項。
- 第 13 頁：列獨立性用 cᵀR=(Pᵀc)ᵀA 與 Pᵀ 可逆完整證明，既有 rows-independence 已齊。
- 第 16 頁：v+W 為子空間 iff v∈W；原圖右側是 V∪W。
- 第 18 頁：零空間採空基底，維度為 0。
- 第 25 頁：消去後欄空間可能改變，原頁 Col A≠Col R 非普遍斷言。
- 第 29 頁：U:R^m→R^n 的輸入屬於 R^m，原印 x∈R^n 為筆誤。
- 第 33 頁：非零列數等於秩須限定階梯形／RREF。
- 第 37 頁：P=0 反例另需 A≠0；右乘採兩個核互不包含的非零原例。
- 第 39 頁：餘因子公式用同階方陣；圖中 m 須等於 n。
- 第 40 頁：R_j←R_j−kR_i 的 i,j 必須不同。
- 第 41 頁：沿第一欄展開歸納可涵蓋零對角，原頁直接消上方的圖解須補情形。
- 第 44 頁：排列與逆排列同號，補齊帶符號的對應。
- 第 45 頁：行列式一般不具加法性，原 ≠ 並非每一對矩陣皆不相等。
- 第 46 頁：列縮放因子皆非零；det R=det A 在奇異情形成立，可逆時 iff det A=1。

## 實際閱讀與計算

48 頁原尺寸圖片與全文全讀；舊 PDF 37 頁全文及七個對應正式節次 fresh 回讀。七組精確參考含 2019 零空間、2020／2021 五階行列式、子空間生成欄、平面基底、右乘核反例及 2014 T3。影片涵蓋範圍由 root 的影片紀錄合併。
