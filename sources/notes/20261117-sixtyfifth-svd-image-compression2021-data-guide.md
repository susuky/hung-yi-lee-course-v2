# SVD 圖片壓縮 — 第 65 批互審資料入口

目前為 early guide。core、main、官方完整原尺寸計算、Notebook 預設與保存數據已穩定；作者正在完成 native 檢視、60 題精算與組裝。請直接獨立覆算現存資料，不執行 author build 或整本 Notebook。

## 入口

- 20261117-sixtyfifth-svd-image-compression2021：20261117-sixtyfifth-svd-image-compression2021
- lesson：svd-image-compression-homework-2021
- row：la2021-fall-t12-r008
- canonical video：legacy-la2021-fall-t12-r008-1
- core：experiments/svd_image_compression2021.py
- figures：experiments/svd_image_compression2021_figures.py
- downloadable solution：experiments/svd_image_compression2021_solution.py
- Notebook：notebooks/20261117-svd-image-compression2021.ipynb
- Notebook generator：.qa/20261117-sixtyfifth-svd-image-compression2021-notebook-create.py
- declared controls：.qa/20261117-sixtyfifth-svd-image-compression2021-notebook-controls.json
- actual cell mapping：.qa/20261117-sixtyfifth-svd-image-compression2021-notebook-spec.json

## 完整來源閱讀

sources/notes/20261117-sixtyfifth-svd-image-compression2021-source-preparation.json/.md，亦有同內容 -peer-source-preparation.json/.md。
17 PDF／17 PPT／1 note／10 cell 官方 Notebook（4 code）／4 原 Python／19 ASR cues／112 候選／6 contacts／16 adopted frames 全部實際讀完。
來源原檔保留於 sources/pdf、pptx、notebooks、code、video、transcripts；精確路徑與原 URL 見 source-preparation。
原 ASR 全19段都讀完、reviewed=true，原片552.583333秒。

來源修正：
- 奇異值非嚴格遞減，允許相等。
- crop.py 使用上方原點、y向下；投影片小圖y箭頭朝上。
- 原 np.fromstring binary mode 在本機 NumPy 2.5.4 已移除；companion用 np.asarray(PIL RGB)。
- 官方 Notebook 留存 TODO 黑圖誤差 .5330430443102453；本次下載PNG實算 .5330339530383471。各自保留，本文使用當前PNG。
- utils docstring 的七個k過時，main.py/slide10九個k才是執行範圍。
- PPT image7 是 Norway，image9 是 Japan。初始抽圖標籤顛倒，已 native 讀圖後修正所有檔名、metadata、array prefix和cache；數值沿用。

## 保存資料

根目錄 experiments/output/svd-image-compression-homework-2021。

1. main/arrays.npz + results.json
   - 原9fc55bb74aa140e3a1b18af9ba3658a7 actual0。
   - 588 arrays／921772 values。
   - 28主例＋10新整數矩陣，seed86。
2. notebook-seed87/arrays.npz + results.json
   - 整本Notebook原43c1687ce4394994ac2eead19f7d1eae actual0。
   - 同28主例＋10新題，seed87。
3. notebook-seed87/custom.npz + custom.json
   - 24個實際預設參數格，均有保存結果。
4. official/arrays.npz + results.json
   - 198 arrays／17569 values。
   - 完整Figure1 4032×3024，九個k；Figure2–5 k5；官方旗圖k1/2/3/5。
   - 原a49fc1d8d954467b96c09e65f2e59321 actual0。
   - native旗名修正原5feab12dc73b462d964b32c0e5887d1e actual0。
   - 全尺寸重建PNG就在同資料夾，original-main-run 保留實際執行原main的產物。
5. source-exact/arrays.npz + results.json
   - 22組、94 arrays／356 values，原2c0d627a8f284f1b843a9b644d8d8af3 actual0。
6. author-controls/custom.npz + custom.json
   - 24個宣告控制格共96欄全改，另圖片路徑留空＋全零單點曲線兩案。
   - 第一段5e219b4ee0e34afba147c12ce518e02f已實際執行前7格；第7格的4×3像素表被author校驗器誤當RGB tail表，程序退出1。
   - 已改為只有包含spectra的packet才比tail；恢復已保存7格與圖，僅執行其餘19格。此資料夾目前仍寫入，待作者通知最後actual0再讀。
7. practice/arrays.npz + results.json
   - 60題逐題精算，另編譯正文實際函式並執行；程序目前執行中，待最後actual0。

## 陣列 schema

一般packet每個case都列name、kind、parameters、array_keys。
key格式「name__field」。刪除自己的case時，請使用array_keys逐一移除，避免例如photo與photo_curve前綴誤刪。
exact_arrays列整數／布林的十進位值；float_keys列浮點陣列。core不把整數證明結果藏在圖裡。

- matrix_case：A,U,s,Vh,每個外積components,Ak,residual,各k的tail_squared/direct_squared,兩個Gram,rank。
- image_case：每張圖的shape、有效k、requested_k；三通道完整spectra；raw/clip/uint8 error；4×3 squared_errors依序raw、clip、uint8、tail；原像素／重建樣本與bounds、clip_counts。
- 圖像 preview 最多96×128，採保存的preview_rows/preview_cols索引，不是所有像素；所有誤差、singular values、rank、bounds都用完整宣告尺寸。
- photo來源是core內嵌160×120 PNG，來自官方Figure1（PILthumbnail）；各case以PIL BICUBIC resize成指定尺寸。
- gradient為可分離的列＋欄整數圖樣；noise/binary_noise用numpy.default_rng(seed)；Norway/Japan理想旗由明確遮罩產生。
- curve_case 每通道一次SVD，對每個k算raw/clip/uint8，保留取樣重建。
- threshold_case 同時保存尺寸布林、誤差門檻布林與最後task_qualifies；低圖480×640、高圖240×320。
- pixel_case 的 squared_errors 也是4列，但代表 raw/clip/floor/round 的逐像素誤差，不是RGB tail schema。
- target_case 的能量全零時，retained_fraction約定為1、誤差全零、chosen_k=0；數學上能量比例0/0未定義，正文練習有明說。
- factor_file_case 的sizes依序原RGB nbytes、factor payload、NPZ、compressed NPZ、原PNG、重建PNG，均以BytesIO實際序列化取得。
- 原作業輸出是clip後astype(uint8)。理論整數附近的浮點誤差可能使floor差1；比對時也看raw殘差與取整前值，勿把數值誤差與排序／基底非唯一混成數學錯誤。

## 官方完整圖片資料

原圖：sources/code/la2021-svd-image-compression-official/hw6/imgs/Figure1.png … Figure5.png。
旗圖：sources/figures/la2021-svd-image-compression/Norway.png、Japan.png。
三通道SVD因子保留於 .qa/20261117-sixtyfifth-svd-image-compression2021-official-factors/<ImageName>-ch0.npz … ch2.npz。
Figure1的cache存前1200欄U、全部s、前1200列Vh；其他圖存本次最大k的因子。
若用cache覆核，請獨立驗原圖與因子關係、tail energy和實際像素誤差；不要只判檔案存在。
重算獨立公式可以沿用既有因子重建，或自做一次分解；不要再跑原source acquisition/ASR。

## 圖與正文

- 26主圖：assets/diagrams/svd-image-compression-homework-2021/manifest.json。
- 16原幀：sources/notes/20261117-sixtyfifth-svd-image-compression2021-selected-frames.json。
- Notebook PNG：sources/notes/20261117-sixtyfifth-svd-image-compression2021-notebook-images/，當前正確路徑在 -notebook-run.json。
- 作者改參數圖：sources/notes/20261117-sixtyfifth-svd-image-compression2021-author-control-images/。
- 52正文 raw：.qa/20261117-sixtyfifth-svd-image-compression2021-author-part1.json … part3.json。
- 60全解 raw：.qa/20261117-sixtyfifth-svd-image-compression2021-author-practice1.json … practice3.json。
- 24 MC raw：.qa/20261117-sixtyfifth-svd-image-compression2021-author-mc.json，答案分布6/6/6/6。
- 最終lesson/selected-assets/handoff組裝後會通知。

請只寫65 peer專屬檔；finding傳作者局部修正。catalog/routes/app/docs由root負責。無hash、不commit/push。


## Final author status

Author complete; independent peer review is in progress. Final assembly 5957e71ee0eb426f91d234bc6e685f20, KaTeX ba924831de2e42f8a4c28c33a23f99f7, author QA 8eaf9c1975c144b1a1530d350e414eb3: all actual exit 0.

Final lesson: 52 main sections + 10 practice sections, 60 full answers + 24 MC, 42 unique lesson images (16 original frames + 26 computed), 452 formulas. All 92 author native images passed. Notebook: 51 cells / 25 executed code cells / 24 PNG, 96 editable parameters.

Controls completed: 26 actual changed cells, 369 arrays / 710,441 values. First seven actual cells preserved from the original process; remaining nineteen completed in cf67de11862f4095bae099bc94df5315 exit 0. The failed RGB guard was an author-check schema mistake, not a numerical-source change. Practice: 60 groups / 258 arrays / 1,242 values, efad493f03a248a38b884e14ee15f5d6 exit 0. Standalone solution CLI actually ran Figure2 k=1,5,20; process e188eb3afc3b491096783f12ec54ed4a exit 0.

### Saved packets

| Packet | Arrays | Values | Path |
|---|---:|---:|---|
| main | 588 | 921772 | experiments/output/svd-image-compression-homework-2021/main/arrays.npz |
| notebook_seed87 | 588 | 921772 | experiments/output/svd-image-compression-homework-2021/notebook-seed87/arrays.npz |
| notebook_custom | 338 | 854628 | experiments/output/svd-image-compression-homework-2021/notebook-seed87/custom.npz |
| author_controls | 369 | 710441 | experiments/output/svd-image-compression-homework-2021/author-controls/custom.npz |
| official | 198 | 17569 | experiments/output/svd-image-compression-homework-2021/official/arrays.npz |
| source_exact | 94 | 356 | experiments/output/svd-image-compression-homework-2021/source-exact/arrays.npz |
| practice | 258 | 1242 | experiments/output/svd-image-compression-homework-2021/practice/arrays.npz |

Main values remain the original seed86 result. Notebook setup fixes OPENBLAS_NUM_THREADS=4 and OMP_NUM_THREADS=4. The main core itself sets neither variable, and its original launcher environment was not preserved in the report. Near-integer reconstructions can fall on either side of the floor boundary after tiny BLAS differences; independently check saved raw/clipped/quantized samples and full aggregate equations without overwriting the original data.

MC final zero-based answer indexes: [3, 0, 3, 0, 0, 1, 2, 3, 3, 1, 3, 2, 2, 1, 0, 1, 0, 2, 2, 3, 0, 2, 1, 1]. Correct option text and explanations are unchanged; -mc-option-reorder.json records the mapping.

Read final -lesson.json, -practice.json, -mc.json, -metadata.json, -selected-assets.json, and -author-source-review.json. Root copy edits are present in raw author parts, assembled parts and final lesson. Q59's all-integer minimum now explicitly requires sequential final-output measurements from k=0. Notebook target markdown documents the zero-energy ratio convention; all prior numeric outputs are retained.
