# 行列式補充來源閱讀

已完整讀完官方 det more property 的 16 頁 PDF、16 張 PPT、80 個 OMML 公式與 3 則備註，16 頁 PDF 均逐張原尺寸閱讀。主筆為 `/root/resume_orthogonal_basis53`。

## 可直接引用的來源

- PDF：`sources/pdf/la2021-det-more-property.pdf`
- PPT：`sources/pptx/la2021-review-linked-determinants.pptx`
- 逐頁原圖：`assets/slides/la2021-det-more-property/page-001.webp` 至 `page-016.webp`
- 完整機讀與原程序：同名 JSON。

## 推導與寫作要點

第 1–3 頁從列運算連到三角矩陣行列式。正文可用第一欄的餘因子展開歸納，零對角也直接成立。第 4–6 頁串起可逆矩陣的各種判準，參數算例的行列式為 −3c−9，c=−3 時奇異。

第 7–11 頁證明 det(AB)=det(A)det(B)：A 奇異時用 rank(AB)≤rank(A)，A 可逆時用基本矩陣分解。第 12–15 頁證明轉置不改變行列式，也列出置換式證法；寫置換證法時補上逆置換有相同正負號。

「線性」指其餘列固定時對單一列線性。整個 n×n 矩陣乘 c，會從 n 列各提出一個 c。方陣具有單側反矩陣的敘述，保留方陣前提。第 16 頁 Sator Square 是課堂補充故事。

## PPT 備註

第 5 頁：When A is square, one side is sufficient. 第 7 頁：Column is ‘linear’. 第 16 頁為 Sator Square／Tenet 的文化補充。
