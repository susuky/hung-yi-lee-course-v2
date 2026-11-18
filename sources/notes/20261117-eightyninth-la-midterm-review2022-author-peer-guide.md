# 第 89 批作者交接：2022 期中複習

## 候選與插入方式

- 目標課文：`linear-algebra-midterm-review-2021`。
- 完整候選：`sources/notes/20261117-eightyninth-la-midterm-review2022-lesson.json`。
- 插入資料：`sources/notes/20261117-eightyninth-la-midterm-review2022-additions.json`。
- 可直接閱讀的候選頁：`sources/notes/20261117-eightyninth-la-midterm-review2022-draft.html`。
- 原有 65 節、36 題完整解答與 24 題 MC 保留。
- 新增 30 主節、4 練習節、24 題完整解答（37–60）與 12 題 MC。合計 99 節、60 題完整解答、36 題 MC。
- 圖片由 60 張增至 111 張；新增 33 張原片關鍵幀與 18 張實算圖。
- `section_insertions` 按列出的順序使用 `after`；後續新節會以較早插入的新節作為位置。最後追加 `practice-7` 到 `practice-10`。
- `text_replacements` 共 20 筆，包含原文來源稱呼、兩個閱讀入口、16 張原片圖追加及首圖載入屬性。原 24 個 MC 物件完整保留。

## 來源與兩處題目差異

來源為 w74ZOf2rrf8（5903.6038125 秒）、201 段 ASR、48 頁官方 PDF，對應課程列 `la2022-fall-t02-r004`。完整來源讀取紀錄在 `20261117-eightyninth-la-midterm-review2022-author-source-reading.json`，獨立來源比對在 `20261117-eightyninth-la-midterm-review2022-peer-source-comparison.json`、`20261117-eightyninth-la-midterm-review2022-peer-source-exact-reference.json`。

2014 題在官方 PDF 與影片中的第二個輸入都是 (2,1)。原章節保留此原題推導；新增 mid22-prescribed-variants 與第 37 題將第二輸入改成 (1,1)，作為延伸比較。兩張標準矩陣各自代回指定輸入，秩皆為 2、共同左零向量為 (3,−2,1)，所以像平面相同。

2020 五階行列式的中間格是 5−2×6=−7。原來源其中一格寫 +7，最後矩陣已寫回 −7；正文、實算圖及 Notebook 皆使用 −7，行列式為 4。四個一般參數的公式是 −a(d−2b)。

轉置行列式的完整動畫採 5808 秒；5814 秒已切至後續性質。交集段原片右側示意稱「聯集」。rank 寫成像的維度，乘積採非嚴格上界，行列式加法用交叉項判斷是否成立。

## 完整數值資料

| 資料位置（共同前綴 experiments/output/la-midterm-review2022/） | 案例 | 陣列 | 數值 |
|---|---:|---:|---:|
| main/calculations.json | 18 | 146 | 840 |
| notebook-default/calculations.json | 14 | 116 | 714 |
| notebook-author-changed/calculations.json | 14 | 116 | 624 |
| practice/calculations.json | 24 | 180 | 1216 |
| 合計 | 70 | 558 | 3394 |

每個案例含 `exact`（精確分數字串）、`arrays`（數值矩陣）、`shapes`、`info` 與繪圖欄位。空基底保留 n×0 的形狀。非唯一的核基底可用代回原矩陣與欄秩確認其張成空間；圖中右乘的標題直接顯示該次實際取用的基底向量。

計算程式為 `experiments/la_midterm_review2022.py`；實算圖程式為 `experiments/la_midterm_review2022_figures.py`。練習數值紀錄為 `20261117-eightyninth-la-midterm-review2022-author-practice-run.json`；第 50 題保留 12 張中間矩陣（原矩陣加 11 步），第 58 題符號行列式為 4(5a−3)。

## Notebook

正式可編輯檔：`notebooks/20261117-la-midterm-review2022.ipynb`。作者改值版：`.qa/20261117-eightyninth-la-midterm-review2022-author-modified-notebook.ipynb`。兩份都含 32 個 cell、17 個 code cell 與 14 張 PNG 輸出。14 組控制共 35 個欄位，作者改值版把全部欄位都改過。

輸入與 cell 位置在 `.qa/20261117-eightyninth-la-midterm-review2022-notebook-spec.json`。繪圖與計算函式內嵌於 Notebook，可獨立執行。

| 組別 | 函式 | code cell（從 0 起） | 可改欄位 |
|---:|---|---:|---|
| 1 | prescribed | 4 | k, first, second |
| 2 | intersection | 6 | N1, N2 |
| 3 | translate | 8 | direction, shift, parameters |
| 4 | sets | 10 | normal, point, level |
| 5 | span | 12 | G, coefficients |
| 6 | plane | 14 | normal, candidate, target |
| 7 | replace_basis | 16 | U, replacement, old_coordinates |
| 8 | nested_null | 18 | A |
| 9 | left_product | 20 | A, P, witness |
| 10 | right_product | 22 | A, Q |
| 11 | determinant_2020 | 24 | a, b, c, d |
| 12 | determinant_ones | 26 | n, first, diagonal |
| 13 | signed_permutations | 28 | A |
| 14 | multilinearity | 30 | A, B |

兩份執行報告與原生輸出路徑分別在 `20261117-eightyninth-la-midterm-review2022-default-notebook-run.json`、`20261117-eightyninth-la-midterm-review2022-author-changed-notebook-run.json`；文字輸出在對應的 `-notebook-text.json`。

## 圖片閱讀與已修訂的呈現

33 張採用原幀均逐張原生閱讀；原始 18 張計算圖及兩份 Notebook 的 28 張輸出也全部讀過。針對審閱發現的呈現，更新後再讀受影響的圖：

- 平移圖以 axline 顯示完整直線；右側表格保留有限參數取樣。
- 平面面片範圍包含兩支基底與目標，向量末端完整可見。
- 非基底替換例子的座標格直接說明目標不在新向量組的 span。
- 右乘核圖標題使用保存的基底向量，與畫面上的正負號一致。

圖稿清單為 `20261117-eightyninth-la-midterm-review2022-selected-assets.json`，原幀清單為 `20261117-eightyninth-la-midterm-review2022-source-selected-assets.json`。來源讀取、計算結果、圖片原生閱讀與 Notebook 實跑各自記錄於作者報告。

## 公式與網頁

候選 1876 個公式已用專案 KaTeX 完整解析。4×5 的 A、R 與 B 分開；第 37、38 題和同型並排矩陣各用獨立 display block；四項行列式展開逐行寫。新增程式區可用鍵盤捲動，圖說包含來源時間，解答使用原生 details/summary。

`mid22-notebook` 的兩段刊登程式由候選 HTML 抽出並實際執行，結果逐字對上刊登輸出。紀錄為 `20261117-eightyninth-la-midterm-review2022-published-code-run.json`。正式課文、課表、outline、routes、README 的整合由 root 接續。
