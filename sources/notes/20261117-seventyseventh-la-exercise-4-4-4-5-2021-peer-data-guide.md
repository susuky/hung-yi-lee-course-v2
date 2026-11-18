# 77 換座標與線性映射：獨立互審資料指南

## 穩定資料

- Core：experiments/coordinates_linear_maps2021.py
- Figures：experiments/coordinates_linear_maps2021_figures.py
- Main：output/coordinates-and-linear-maps-exercises-2021/main/results.json、arrays.npz
- Main 原程序 6329133a0f674842915e1e89c3d8877a，actual exit 0：38 cases、444 arrays、1,924 exact values。
- 29 主圖：assets/diagrams/coordinates-and-linear-maps-exercises-2021/manifest.json；原 ceded25d54b744728e5bcebdcc8943fa，actual exit 0。
- Notebook：notebooks/coordinates-and-linear-maps-exercises-2021.ipynb，51 cells／25 code／24 controls／83 fields／25 PNG。
- Default 原程序 7200afae93f04077ab0e71fde02c5526，actual exit 0，24 cases／280 arrays／1,194 values，cell errors/stderr 都為空。
- Default 保存：experiments/output/coordinates-and-linear-maps-exercises-2021/notebook-default/data/{results.json,arrays.npz}，同層上級 controls.json。
- Modified 原程序 7c3746db950e4fdab2c136c4fb7c5246 actual exit 0；24 controls／83 fields 全部修改，24 cases／280 arrays／1,201 values，無 cell error/stderr。資料同路徑 notebook-modified。
- Run／實際文字輸出／PNG：sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-notebook-{default|modified}-{run.json|text.json|images/}。
- 生成來源與可改參數：.qa/20261117-seventyseventh-la-exercise-4-4-4-5-2021-notebook-spec.json、-notebook-build-execute.py。

## 保存格式

results.json 為 {lesson,counts,cases}。cases 的各 key 是獨立算例，每例有 kind、settings、facts、matrices。
matrices[key]={shape:[rows,cols],data:[[分數字串...],...]}；空矩陣使用原 shape，data 的空列依原列數保存。
arrays.npz 的 key 為 case_name + "__" + matrix_name，以 float 保存同一精確矩陣。
facts 有 bool、int 或分數字串；settings 保留實際輸入。所有精確值由有理數運算產生。
Notebook 的 remember 直接以獨立 case name 覆寫 PACKETS[name]，其他包保留。

## 數學介面

core.run(kind, **settings) 的 kind 對應函式名，內部回傳 packet.kind 有少數名稱不同（inverse_map→inverse）。
- coordinates：B、x；解 B a=x，保存各基底的加權欄與 Gram。
- change：B、C、a；P=C^-1B，b=P a。
- scaled：B、a、scales；新基底 B diag(scales)，各倍率非零。
- sum_first：B、a；新第一欄是全部欄相加，其餘原欄保留。
- reordered：B、a、order；order 為 0-based permutation。
- outputs：B、Y、a；標準映射 YB^-1，Y 可矩形、相依、重複或全零。
- representation：A、B、C、a；M=C^-1AB，保存每支基底的標準輸出 Y=AB 與向量路徑。
- operator：A、B、a；C=B。
- similarity：M、S、a；A=SMS^-1。
- line：direction、x；非零二維方向，P=uu^T/(u^Tu)，H=2P-I。
- plane：normal、x；非零三維法向量，W 為 n^T 的 nullspace 基底，G=[W,n]。
- affine：normal、offset、x；n^Tx=d 的反射，Hx+2dn/(n^Tn)。
- metric：B、a、b；Gram=B^TB，實際內積 a^TGram b。
- adapted：B、gains、a；A=B diag(gains) B^-1；不預設為正交投影。
- composition：A、F、B、C、D、a；N M=D^-1F C · C^-1AB。
- mismatch：同上加 E；後段採 E，插入 bridge=E^-1C。
- linearity：A、U、B、C、scalar、a；同基底的和及倍率。
- inverse_map：A、B、C、b；反映射從 C 座標回 B 座標，B^-1A^-1C。
- kernels：A、B、C；座標核基底乘 B；列出 rank、nullity 與映到零的結果。
- powers：A、B、exponent、a；非負整數次方。
- nonbasis：B、a、t；沿第一支 nullspace 方向改係數。若核為零則係數唯一。
- recover：M、B、C、a；A=CMB^-1。這個函式加入後 main 原值沿用，不重建。

Notebook 參數變數與格號在 nb.metadata.lesson.controls；24 格為 3,5,...,49。第 29 格 plane 實際輸出兩張圖。
每格輸入本身可改；24 modified 格的全部 83 欄已設定為不同值。
identity 控制固定 A=I，僅改 B、C、a，使用 representation 回傳 packet。

## 來源與閱讀

- sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-source-reading.json：32 PDF/PPT 語意、31 OMML、1 實質 note、76 PPT 原圖、26 PDF native。
- sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-selected-pages.json：採用 22 官方 PDF 原頁，含全部 caption/alt/1600×900/原 native job。
- sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-root-source-preparation.json：root 全 32 PDF 原尺寸與來源記錄。
- sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-root-official-numerics.json：原題精確矩陣。
- sources/notes/20261117-seventyseventh-la-exercise-4-4-4-5-2021-recording-gap.json：官方 Drive viewer/download 404。video 保持 blocked，無口述、無影片幀；內容依原題及手寫頁撰寫。

## 目前範圍

主數值與預設 Notebook 穩定，正文／60 題與 native 閱讀接續中。請沿保存資料獨立重算，不重跑 build；圖面 finding 直接送作者做局部刷新。

## 最終作者交接


- 講義：sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-lesson.json
- 題目：sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-practice.json（36 題完整解答）、sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-mc.json（24 題含解析）。
- Notebook：notebooks/coordinates-and-linear-maps-exercises-2021.ipynb，51 格／25 程式格，24 組控制、83 個可改欄位；預設與全欄改參均實際執行完成。
- 65 主節＋6 練習節＝71 節；51 張圖＝22 張官方頁＋29 張實算圖。
- 作者原尺寸閱讀 101 張最終圖全部通過，圖面修正已同步兩本 Notebook 和生成來源。

## 來源

官方 4.4／4.5 的 32 頁 PDF、32 張 PPT、31 個 OMML、1 份實質備註、76 張嵌入圖片均已讀。採用的 22 頁都已原尺寸檢查。來源閱讀與範圍見 sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-source-reading.json、sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-author-source-review.json。

原錄影 legacy-la2021-fall-t02-r017-1 的官方 Drive viewer 與 download 均為 HTTP404。completed_video_ids 為空，原錄影保留 blocked，六個課程項目保留 partial；對應缺口紀錄為 sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-recording-gap.json。

## 實際計算與檢查

- 三套保存資料共 86 例、1,004 個陣列、4,319 個精確值。
- 32 道數值題另實算 115 組、365 值；3 段刊出程式直接抽出執行。
- 1,000 式 KaTeX（189 display、811 inline）零錯誤、零警告。
- 首張圖片 eager/high，其餘 50 張 lazy；3 段程式可鍵盤聚焦。
- 所有原程序與四次局部顯示刷新記於 sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-author-qa.json。
- 獨立互審：passed，報告 sources\notes\20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-computed-notebook-review.json。

正式課程目錄、路線與瀏覽器驗收由 root 接手。
