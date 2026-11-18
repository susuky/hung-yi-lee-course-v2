# 90 計算與教材對照

主要章節：eigenvalue-polynomial-exercises-2021。影片 9lpOeO-ouA0；2022 共用投影片第 1–30 頁。本批接在既有推導後補題目與完整算例。

## 從哪個檔案讀

| 內容 | 檔案 |
|---|---|
| 完整候選 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-lesson.json |
| 新節與插入次序 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-additions.json |
| 24 題新詳解 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-practice.json |
| 4 個新增練習節 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-practice-sections.json |
| 12 題新互動題 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-mc.json |
| 三篇既有章節補圖 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-separate-existing-patches.json |
| 計算程式 | experiments/coordinate_eigen_review2022.py |
| 繪圖程式 | experiments/coordinate_eigen_review2022_figures.py |
| 可執行 Notebook | notebooks/20261117-coordinate-eigen-review2022.ipynb |
| 10 組可改參數與兩套輸入 | .qa/20261117-ninetieth-la-coordinate-eigen-review2022-notebook-spec.json |
| 刊出圖清單 | assets/diagrams/coordinate-eigen-review2022/manifest.json |
| 原幀清單 | sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-source-selected-assets.json |

## 數值資料格式

main 與 Notebook 的 calculations.json 用 packets；每個 packet 有 exact、arrays、shapes、info。exact 保留有理數與代數式，arrays 保存相同形狀的數值。每一組也保存 arrays.npz。practice 使用 cases，題號對應 p37、p38 等鍵。

多項式係數從常數項開始。採用 det(A−tI)，最高次係數是 (−1)^n。循環根的位置是浮點複平面座標；整數矩陣、核基底、左右基底、矩陣函數與有理係數保存精確值。

| 組別 | cases | arrays | values | 資料夾 |
|---|---:|---:|---:|---|
| 主例 | 15 | 264 | 1,551 | experiments/output/coordinate-eigen-review2022/main |
| 原參數 controls | 10 | 194 | 1,251 | experiments/output/coordinate-eigen-review2022/notebook-default/controls |
| 作者改值 controls | 10 | 198 | 1,065 | experiments/output/coordinate-eigen-review2022/notebook-changed/controls |
| 詳解數值題 | 19 | 102 | 568 | experiments/output/coordinate-eigen-review2022/practice |
| 作者四組合計 | 54 | 758 | 4,435 | 上列四組 |

Notebook 各自另保存相同的 15 組 baseline，這些複本不重複計入四組合計。獨立 peer 第三組有 10 cases、198 arrays、987 values，五組合計 64 cases、956 arrays、5,422 values，逐一對照報告在 -peer-review.json。

## 主例怎麼對應

| packet | 教材重點 |
|---|---|
| gram_eight、gram_two | A=[[2,1],[2,−1]]；G=diag(8,2)，H=[[5,3],[3,5]]，非零方向經 A 與 Aᵀ/λ 來回 |
| gram_singular_five、gram_zero | A=[[1,2],[0,0]]；非零根 5 對應，零空間由兩端分別計算 |
| four_matrix | 4×4 題矩陣的完整特徵基底；反矩陣、平方、t³+2t |
| oblique_projector | P=[[1,2],[0,0]]；(1,3)=(7,0)+(−6,3) |
| zero_projector、identity_projector | 冪等只出現 0、只出現 1 的兩端 |
| fifth_cycle、fourth_cycle | C^n=aI；逐次作用與根平方後的位置 |
| fifth_polynomial、fourth_polynomial | f_{A²}(s²)=f_A(s)f_A(−s)；直接矩陣平方對照 |
| three_dual | 2021 題三階矩陣的左右特徵基底與 UᵀR=I |
| three_collision | t²+2t 把 2、−4 同送到 8，兩條左特徵線合成平面 |
| three_modes | 以左基底讀係數，再沿右方向算 A²x |

四階矩陣是
[[1,6,−6,−6],[6,7,−6,−12],[3,3,−2,−6],[3,9,−9,−11]]。
特徵基底欄依序對應 −5、−2、1、1。原影片只給互異根，正文補齊 λ=1 的兩個方向與完整 RREF。

三階矩陣是
[[-5,6,1],[-1,2,1],[-8,6,4]]，第三列第一項為 −8。
R=[[1,1,1],[1,1,0],[1,2,1]]，D=diag(2,3,−4)，U=R⁻ᵀ。
F=(A²+2A)ᵀ=[[1,−7,−14],[0,8,0],[7,7,22]]。
倍率 8 的空間是 x₁+x₂+2x₃=0，倍率 15 的方向是 (−1,0,1)。

## 題目與程式

新詳解接續 Q37–Q60。Q39、Q40、Q47、Q53、Q54 以完整證明為主，其餘 19 題有逐值陣列。Q53 也有符號展開驗算。Q60 的程式從實際刊出 HTML 擷取並執行，stdout 與詳解一致；報告 -practice-numerics.json，程序 fe04473eab1246aa89e2e4bd2256b052，exit 0。

12 題新增 MC 各答案位置 3 題，連同舊 24 題，最終四個位置各 9 題。既有 MC 題幹、選項、正解及解析保留；-existing-mc-reordering.json 是空陣列。

## 原片省略處的補完

- 非零 Gram 特徵值：先證 Av≠0，再證往返；反方向用 Aᵀ。λ=0 另以核、秩或 det 處理。來源的 A 為 n×n。
- 冪零：使用 61:24 的完成畫面，v≠0 寫在向量上。59:54 中途誤標已由原講者後續修正。
- 冪等：特徵值屬於 {0,1}；P=0 只出現 0，P=I 只出現 1。其餘冪等矩陣兩者都出現。
- 特徵多項式：det(A−tI)=(-1)^n∏(t−λ_i)^{m_i}；圖 49:54 的圖說補上符號。
- 2−t⁵：以 s² 代換完整推導 4−t⁵，避免把非整數冪當成多項式。
- 三階題原問左特徵值；正文進一步完整求左右基底、基底縮放、合併後空間與作用次數。
- ASR 的「負數」在此段指複數；正文保留負實根。A−λI 應不可逆。座標矩陣乘積依 31:18 畫面 T=B[T]_B B⁻¹。

## 圖與 Notebook 閱讀

作者原生讀完 12 主圖、原參數 10 圖、改值 10 圖、刊出原幀 17 圖，合計 49 張；逐張工作記錄在 -author-native-review.json。來源閱讀另含全 43 頁共用 PDF、24 張原始影片 PNG，以及 143 段 ASR 全文，見 -author-source-reading.json。

Notebook 26 cells，其中 13 code。兩套都完整實跑，改值套件 10 個控制、31 欄全部改值；各有 10 張 PNG、精確文字、JSON 及 NPZ。不可逆矩陣的 spectral 圖省略倒數欄；SIDE='left' 的文字會明示以右基底讀係數、左基底組回。

### Modern Web Guidance

- 我依 responsive-table 為表格容器加上鍵盤焦點與可見表題，採用指引的 “Add a `tabindex="0"` attribute to the container”。
- 我依 accessibility 為表頭標上欄範圍，採用指引的 “Do use the `scope` attribute on `<th>` elements”。

以上指引已用 CLI 搜尋與全文讀取。表格有 caption、thead、tbody 與 scope；程式區可鍵盤捲動，圖片有實際尺寸與 alt，長公式用 aligned/gathered 分行。
