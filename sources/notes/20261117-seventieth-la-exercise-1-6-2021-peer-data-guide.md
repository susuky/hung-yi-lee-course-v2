# 第 70 篇 peer data guide

- BASE：20261117-seventieth-la-exercise-1-6-2021
- Lesson：linear-combinations-span-exercises-2021
- 作者：/root/resume_orthogonal_basis53
- 目前：來源完整、main 與兩本 Notebook 實跑完成；正文 part1 已寫，part2/3 與題解續寫中。

## 已保存的三套數據

| 套件 | 路徑 | cases | arrays | values | 原執行 |
|---|---|---:|---:|---:|---|
| main | output/linear-combinations-span-exercises-2021/main | 43 | 484 | 4,059 | 972e40ecfc7d43759f16a4ab12b3c2e2 |
| default | experiments/output/linear-combinations-span-exercises-2021/notebook-default/data | 22 | 257 | 2,061 | 38e3b455486c40f88635329624fab82a |
| modified | experiments/output/linear-combinations-span-exercises-2021/notebook-modified/data | 22 | 266 | 2,101 | b48342b2fd374b9b827a6766d4de7473 |

三個原程序均已親讀 completed / exit_code 0。每套含 arrays.npz、results.json。總計 87 cases、1,007 arrays、8,221 保存值。請直接沿用已保存資料，不重跑作者 build。

- NPZ key 為 case_name + "__" + matrix_name。
- JSON cases[name] 包含 kind、info、exact。
- exact[key] 為 shape 與 values（二維有理數字串）。矩陣 0 列或 0 欄時，shape 保留尺寸。
- NPZ 是對應有理數轉 float 的視覺資料；精確判斷使用 exact 字串。
- main 首次執行 7b0fb66506c9451fa681a024beceb666 在資料寫入前因 list.rows 失敗；已拆開 matrix 轉換與長度讀取，以上原 main 才是實際完整資料。

## 核心

experiments/span_operations2021.py。全部以 SymPy Rational 計算，無作者參考工具的引用。

- solve_coefficients(U,z)：U 的欄為生成向量；消去 [U z]。in_span 時自由係數設零取得 coefficients，kernel 保存所有零空間方向；無解時 witness h 正規化到 h^T z=1，且 h^T U=0。
- coefficient_family(U,target,parameters)：a0+N P，各欄一組實際係數。無解時沿用 membership 的反證；零度 0 時僅有唯一係數。
- compare_spans(U,V)：保存 rank_U、rank_V、joined_rank 與兩邊包含關係。有包含時保存 U_from_V 或 V_from_U 的表示矩陣；不包含時保存第一個 outside 向量及 witness。
- extension(U,extra,coefficients)：V=[U extra]；新係數為舊係數下接零。
- transform_generators(U,T,coefficients)：V=UT、target=Ua。T 方陣可逆時 b=T^-1 a；其他情況直接解 Vb=Ua。coefficient_difference=Tb-a 可能非零，但 image_difference 必為零；它位於 ker(U)。
- sum_difference(u,v,a)：T=[[1,1],[1,-1]]。
- scaling(U,c,a)：T=diag(c)。kept/dropped 使用 0 起算欄索引；等 span 的條件是 retained_rank=rank_U。
- subset_scan(U)：逐 0/1 保留遮罩算 rank。masks 每一列是一組遮罩，ranks/preserved 是對應欄向量。上限 6 個生成向量供逐組顯示。
- shear(U,c,a,i,j)：新第 i 欄=u_i+c u_j，T[j,i]=c，i≠j。逆變換負號。
- elementary(m,kind,i,j,c)：左乘初等矩陣，swap/scale/add。scale c 非零，swap/add 選不同列，add c 可零。
- row_operation(A,...,alpha)：B=EA，beta=E^-T alpha。target=alpha^T A=new_target=beta^T B。
- reduce_rows(A,alpha,choose_last)：記錄每一步 trace_XX、累積 transform_XX 與 coefficient_XX=E_XX^-T alpha。最後 R=EA；row_basis 是非零 RREF 列，basis_coefficients 是 beta 前 rank 個；original_row_coefficients=E^-1 的前 rank 欄，乘 row_basis 可重建 A。
- row_membership(A,target)：解 A^T alpha=target。
- row_column_comparison(A,E)：RREF 與零空間保持；另計 column span 是否相同。
- random_change(n,g,seed,c,a)：NumPy default_rng 產生 [-3,3] 整數 U；T 為對角 1、次對角 c 的下三角可逆矩陣。保存 seed 與完整 U/T。

main 含 35 個指定例子、8 個 seed91 的新生成轉換。main 的 reduction 原矩陣為 [[1,2,0,1],[2,4,1,3],[1,2,1,2]]，alpha=[2,-1,3]，target=[3,6,2,5]。

## Notebook 介面與參數

正式：notebooks/linear-combinations-span-exercises-2021.ipynb
改參本：.qa/20261117-seventieth-la-exercise-1-6-2021-notebook-modified.ipynb
生成器：.qa/20261117-seventieth-la-exercise-1-6-2021-notebook-build-execute.py
控制 spec：.qa/20261117-seventieth-la-exercise-1-6-2021-notebook-spec.json

兩本各 47 cells、23 code 全執行、22 PNG。22 controls、66 宣告參數，作者改參本 66 欄全部更動。兩本 cell outputs 均無 error/stderr。外部 kernel 啟動日誌有現存環境警告，已完整觀察實際程序 exit 0。

- cell1 為 setup；CORE_SOURCE、FIGURE_SOURCE 皆嵌入，無須專案程式檔。
- 控制 code cell 為 3,5,...,45；名稱、欄位與預設/改參值均在 spec，metadata.lesson.controls 也列出精確 cell。
- remember(name,p,settings) 以完整 case 字典更新該組，重跑一格保留其他已跑組；沒有字串前綴刪除。
- setup 建立 ALL_CASES、SETTINGS、OUT=Path("span_operations_output")。
- peer 可獨立執行 setup，另設 OUT 指向 peer 專屬目錄，再改控制格中的參數。請保留作者 default/modified 數據。

| cell | control |
|---:|---|
|3|membership|
|5|outside|
|7|coefficient_family|
|9|extension|
|11|compare|
|13|sum_difference|
|15|sum_dependent|
|17|scaling|
|19|zero_scaling|
|21|subsets|
|23|shear|
|25|general_change|
|27|singular_change|
|29|rectangular_change|
|31|row_swap|
|33|row_scale|
|35|row_add|
|37|reduction|
|39|row_basis|
|41|row_membership|
|43|row_column|
|45|fresh_example|

## 圖與原幀

- figures：experiments/span_operations2021_figures.py
- 24 main：assets/diagrams/linear-combinations-span-exercises-2021/manifest.json
- 原完整繪圖程序 feb6e8aa7e9b40f3b5f3a42de9c473ef exit 0。
- main02 文字局部刷新 33efe577f21c49b2b92e38320d413f64 exit 0；只把 h 的說明改成「每個 Ua 的 h^T 值都是 0；這個目標的值是 1」，數據沿用。
- Notebook default 圖：sources/notes/BASE-notebook-default-images/cell-003-01.png 等。
- modified 圖：同 BASE-notebook-modified-images。
- 30 原幀：sources/notes/BASE-author-selected-frames.json，asset 指向刊用圖、source 指原始候選。
- 原幀作者全部原尺寸閱讀，9 PDF native、7 PPT raster math、14 contacts 也全讀。native job 記錄 .qa/BASE-source-native-evidence.json。

## 來源與正文

- sources/notes/BASE-source-prep.json（root）
- sources/notes/BASE-root-source-reference.json：27 組來源精算。
- sources/transcripts/ojdnvxIVTZA.local-asr-medium.json：81 cues 全文已讀。
- sources/pdf/la2021-1-6.pdf，9 頁；sources/pptx/la2021-1-6.pptx，9 張、0 OMML、7 raster math、無實質 speaker notes。
- 來源第 71 題口述「任一倍率 0 就失去相同 span」過強。正文會列刪去冗餘/必要方向兩例與精確 retained-span 條件。
- 第 72 題原片略過反向包含，正文補齊。
- 第 77 題原片口頭把其他倍率 0 更正為 1；選用 2034 秒更正後原幀。
- 原幀 192/294/324 秒實際手寫較大集合長度 m，ambient R^n；採原畫面記號，不列為混用。
- raw 正文 .qa/BASE-author-part1.json（目前18節），part2/3、practice/mc 將陸續落盤。
- 不改 shared catalog/routes/docs；正式整合由 root。


## 作者完整交接

- 正式稿：sources/notes/20261117-seventieth-la-exercise-1-6-2021-lesson.json；resolved part1…3、practice、mc、practice-sections、selected-assets 同 BASE。
- 58 主節＋6 練習節，36 全解、24 MC；30 原幀＋24 計算圖，共54圖。全部內容與圖說已由 root 逐節閱讀。
- 練習精算：output/linear-combinations-span-exercises-2021/practice/{arrays.npz,results.json}；原255e17a26fd5443f949a459931ad5f76 actual0，36題／171arrays／755值／72等式。
- 刊出3段程式 extract/exec：原4401c95f5c854d8ea9940616f0194f94 actual0，報告sources/notes/20261117-seventieth-la-exercise-1-6-2021-author-programs-and-structure.json。
- KaTeX 1088式：原eb5aa31e43aa4d8a9c66acb1fddb3fd8 actual0。
- 圖版局部刷新 f16e70f85d6343eca0a8272c6574cc37 actual0：main03/06/12/21；兩本NB11/21/37，另存局部顯示格資料。
- 參數用語 b95d4f21734141dfa61650cb9e8e60c3 actual0：兩本 embedded 同步；main17與兩本NB29局部刷新。
- 圖22係數基準 ba15c423a36b453ea62ff97f618e2a03 actual0，純文字同步全套，沿用全部圖與數據。
- 作者98張final native全讀；完整job記錄見sources/notes/20261117-seventieth-la-exercise-1-6-2021-author-native-review.json。
- 來源閱讀：sources/notes/20261117-seventieth-la-exercise-1-6-2021-author-source-reading.json；source_review：sources/notes/20261117-seventieth-la-exercise-1-6-2021-author-source-review.json；handoff：sources/notes/20261117-seventieth-la-exercise-1-6-2021-handoff.json。
