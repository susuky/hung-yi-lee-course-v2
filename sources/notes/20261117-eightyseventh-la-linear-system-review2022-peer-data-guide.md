# 87 線性系統／2022 複習：數值資料指南（核心已穩定）
- BASE: `20261117-eightyseventh-la-linear-system-review2022`
- Target existing lesson: `linear-combination-systems-2021`
- 原 main process: `9a7489941d8041d5a7da8f6cffdc5426`，作者親讀 actual exit 0；觀察 process `9cbd8708cbcc4d2c800ce063e03eac8f`。
- Core: `experiments/linear_system_review2022.py`，416 行。
- Saved main: `experiments/output/linear-system-review2022/main/calculations.json` 和 `arrays.npz`。
- 已存 27 packets、988 arrays、11,279 exact values（同量 float display）、38 次 RREF、145 次列運算。請沿用已存資料，不重跑 build。
- Schema 沿既有 80：每 packet 有 label/kind/exact/arrays/shapes/info；每一 matrix 使用 exact 字串與明確 shape（包含空基底）。
- info.row_reductions 記每次 elementary matrix/state/cumulative left/RREF/kernel；所有步驟都是實際精確計算。
- solve_data 同時保存係數與增廣 RREF，particular/null_basis/column_coordinates/left_null_basis/compatibility，以及無解時的左核證明 certificate。
- info.systems 將 original_/final_/rhs_ 的系統分開，避免同張數字表用途混淆。
- 16 個可改實驗函式：blackbox_case、affine_case、square_case、transpose_case、calculus_case、combination_case、system_case、family_case、elementary_case、form_case、correspondence_case、preserve_case、separator_case、reachable_case、transition_case、generated_case。
- 保存資料含原始 3×3 相依例、五未知數動畫例、4×6 欄對應、同表分隔線比較、同 A 改右側、(k,c) 解況圖與四組種子新題。
- 轉置採來源的 3×2→2×3；微分多項式係數按常數到最高次排列；定積分上下限固定。
- transition.types: 0 無解、1 唯一、2 無窮多；samples 在無解格的零欄只是佔位，需依 type 讀取。
- 2022 數值 4×6 的 rank=3、nullity=3；最後一欄改當 RHS 時為 5 未知數、nullity=2。6 欄 rank4 的投影片僅示意，沒有當成同一數值矩陣。
- 來源：兩片共 209 ASR、62 PDF 全文、10 PPT／59 OMML／6 notes 作者全讀；root 全讀 62 PDF native；作者另讀 67 PPT 嵌圖（七張無縮放 review plates）及 36 採用原幀。
- Author source record: `sources/notes/20261117-eightyseventh-la-linear-system-review2022-author-source-reading.json`。Source root record/calculations 沿既有 `20261117-eightyseventh-la-linear-system-review2022-root-source-preparation.json`、`20261117-eightyseventh-la-linear-system-review2022-root-video-reading.json`、`20261117-eightyseventh-la-linear-system-review2022-source-calculations.json`。
## 已穩定的圖與 Notebook
- 主圖原程序 2a3874a742cf4dd49b96a0412a1953b2 actual exit 0，23 張；manifest 在 assets/diagrams/linear-system-review2022/manifest.json。
- Figure source: experiments/linear_system_review2022_figures.py。作者23主圖、16預設Notebook圖、16改參圖均已原尺寸閱讀通過；原數據保持。
- 正式 Notebook: notebooks/20261117-linear-system-review2022.ipynb；39 cells／19 code／16 PNG。原 41e420a8a8d242fd9b31295a9b5bcd00 actual exit 0，19 格均實際執行，cell errors/stderr 為空。
- Notebook seed113 calculations: experiments/output/linear-system-review2022/notebook-seed113/calculations.json，27 packets／1,010 arrays／11,763 values／38 RREF／156 rowops。
- 預設自訂16格: experiments/output/linear-system-review2022/notebook-seed113/editable-controls/calculations.json，580 arrays／8,069 values／18 RREF／108 rowops。
- 作者實改16格全部48欄，原 5fee5d3d996449f7bf91550f98c3f360 actual exit 0；16 PNG、error/stderr 空。
- 作者改參資料: experiments/output/linear-system-review2022/author-controls/editable-controls/calculations.json，16 packets／414 arrays／2,718 values／18 RREF／25 rowops。
- 參數／cell對照與每欄新值：.qa/20261117-eightyseventh-la-linear-system-review2022-notebook-spec.json，controls 含 id、parameters、changed、code、cell_index。正式控制格為5,7,…,35；baseline只在cell3。
- 實執腳本: .qa/20261117-eightyseventh-la-linear-system-review2022-notebook-execute.py。改參本保存在 .qa/20261117-eightyseventh-la-linear-system-review2022-author-modified-notebook.ipynb；不需要重跑 baseline。
- run/index: sources/notes/20261117-eightyseventh-la-linear-system-review2022-notebook-run.json、20261117-eightyseventh-la-linear-system-review2022-author-controls.json；images 路徑請依最新索引。
- 最新局部顯示同步：18-separator 依矩陣欄數顯示未知數，原 8dc78397a89443cd9b22a5c92ff0a8a2 actual0。
- 微分組合圖例改為 (αf+βg)'，只刷新 main05 與實執 NB13：69d6d7cf63ef435eb0d12336b91cfb89 actual0，16 個custom packet逐值相同。
- generated 顯示改用 Null(A) 維度／基底，涵蓋無解分支；只刷新main21/22、實執NB35及作者控制33：75035e6f08a34f6988485805e1a8e003 actual0，兩套全部custom packet逐值相同。
- 目前三份正文 .qa/20261117-eightyseventh-la-linear-system-review2022-author-part1.json、part2.json、part3.json 共36主節；36詳解與12新增MC已完成，組裝成稿與全部題目均已由root完整閱讀通過。既有27節與12MC完整保留，MC只重排選項位置。


## 最終交接

- 作者handoff：sources/notes/20261117-eightyseventh-la-linear-system-review2022-handoff.json。
- 最終組裝69節／91圖／36全解＋24MC；新增36主節＋6練習節、59圖、36全解＋12MC。舊27節完整保留，僅首圖載入屬性與12MC選項位置有明列修改。
- 最終family圖例只局部刷新main12／NB19／作者17，原b69d122a76344629b1a662d4f6a06d18 actual0。
- 定積分標題使用下限／上限；只局部刷新main05／NB13／作者11，原14c78c5bb8c9425e941a8333bbf50db3 actual0。上述兩套custom資料逐項相同。
-36題精算：sources/notes/20261117-eightyseventh-la-linear-system-review2022-practice-numerics.json；原e95588a605764b4c8e11e98934554be5 actual0。兩段刊出程式另由HTML抽出實執9d233768b8524f2291ec45d5392f30db actual0。
- 最終組裝3897946e0f6941c2a32ed8f4adee28bd actual0；1216式KaTeX60cf46ffd87543a7b932fa5d79aea51d actual0，無錯誤／警告。
- Author computed native：sources/notes/20261117-eightyseventh-la-linear-system-review2022-author-computed-native.json；所有55張計算輸出已逐張親讀，來源另36幀與67PPT嵌圖。
- 請沿現有資料獨立重算及另組參數實執，不重建main或原baseline。當前沒有未閉合作者finding。
