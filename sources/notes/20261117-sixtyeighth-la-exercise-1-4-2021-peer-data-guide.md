# 第 68 篇 peer data guide

BASE：20261117-sixtyeighth-la-exercise-1-4-2021  
Lesson：rank-and-solution-exercises-2021  
作者：/root/resume_orthogonal_basis53

## 已穩定的核心與 main

- 核心：experiments/rank_solutions2021.py
- 圖：experiments/rank_solutions2021_figures.py（只讀已存矩陣）
- main：experiments/output/rank-and-solution-exercises-2021/main/arrays.npz、results.json
- main 原程序 43819ac907e642a9882404ac9dd778c1，作者親讀 actual exit 0。
- main 35 cases、535 arrays、3,233 保存值。全部矩陣以 SymPy Rational 計算。
- 24 張主圖原程序 28418533048c40c9b0fca7a0c3bdb47b，作者親讀 actual exit 0。
- 主圖：assets/diagrams/rank-and-solution-exercises-2021/manifest.json

NPZ key 為 case__matrix_name。results.json 的 cases[case] 含 kind、info、exact。
exact[name].shape 明列維度；values 為精確分數的巢狀字串。NPZ 是同一組精確數轉成 float64。
空核基底形狀 n×0，values 是 n 個空列；不是遺失資料。

## 核心 API

analyze(A,b,parameters=None,trace=False,choose_last=False) 回傳 kind=system。
A 為 m×n，b 為 m×1；以實數（輸入精確有理數）討論。
info 包含 rank、augmented_rank、nullity、pivots（0 起算）、free_columns、solution_type、
every_b（rank=m）、at_most_one（rank=n）。choose_last 改挑選主元的順序。
row_transform E 滿足 EA=RREF(A)；augmented_transform 作用於整個 [A b]。
核基底以自由變數順序排列。特解把全部自由變數設為零。
PARAMETERS 每一欄是一組參數，列數須等於 nullity。未提供時用 0、各標準基底與全 −1。
無解時 left_witness y 滿足 y^T A=0、y^T b=1；由 EA 的零列與 Eb 找出。
trace_A_*、trace_aug_* 保留逐次列運算的矩陣，對應 info 中的文字運算。
唯一解沒有自由參數；PARAMETERS 應設 None。

block_case(A, mode, c="-3/2", k=2, indices=None, zero_columns=1)
- zeros：[A 0] -> [R 0]，zero_columns 個零欄。
- prefix：前 k 欄。程式允許 k=n 作端點；原題為 k<n。
- scale：cA。c≠0 -> R；c=0 -> 0。c_times_R 顯示直接乘 c 的結果供比較。
- identity：[I_m A] 原本已是 RREF；same_row_operations 為 [E R]。
- copy：[A cA] -> [R cR]，包含 c=0。
- selected：indices 為不重複的 0 起算欄索引，輸出真正 RREF 與直接選取 R 的差別。

target_scan(A,targets)：targets 每欄一個 b；type_codes：0 無解、1 唯一、2 無限。
particular_columns 對無解欄以零佔位，請以 solution_types 分辨。
right_inverse(A,targets)：要求 rank(A)=m。用主元欄方塊 P 的逆組出右逆 J，AJ=I。
column_relations(A,coefficients)：逐欄比較 Ac、Rc、EAc。
prefix_ranks(A)：前 0..n 欄的 rank，以及逐欄增量。
parameter_case(t,s)：A=[[1,1],[1,t]]、b=[1,s]。
zero_system、maximal_matrix 用於尺寸、零矩陣與極值。

核心 verify 以 SymPy 的 rref 與矩陣乘法核對數學恆等式。
peer 請獨立重建消去、參數解、秩與分塊結果，不呼叫作者 build 重造已存資料。

## Notebook

- 生成規格：.qa/20261117-sixtyeighth-la-exercise-1-4-2021-notebook-spec.json
- 生成／實跑稿：.qa/20261117-sixtyeighth-la-exercise-1-4-2021-notebook-build-execute.py
- 正式 Notebook：notebooks/rank-and-solution-exercises-2021.ipynb
- 預設原程序 1f4cb827a300449eb4e5d8290e6d1345，作者親讀 actual exit 0。
- 47 cells，23 code（準備格＋22 editable），49 個可改欄位，實際 22 PNG。
- 第 1 格 code 內嵌 CORE_SOURCE／FIGURE_SOURCE，exec 成 core、figures namespaces。
- 第 3、5…45 格是 22 個操作。第 45 格比較兩種主元選法，保存兩個 packet，
  因此 22 組操作產生 23 個案例。
- remember 用 ALL_CASES[name] 精確覆寫各案例，不以字串前綴刪除其他案例。
- notebook-default/data/{arrays.npz,results.json} 為預設保存資料；
  notebook-modified/data 同格式，原 0020b663a30541e0afe28be47a576600 actual exit 0；22 組全部改動，共 46 個欄位實際變更。
- 每組完整設定在該資料夾 controls.json。
- Notebook 每個圖真實輸出另存 sources/notes/BASE-notebook-default-images/cell-NNN-01.png；
  modified 同名資料夾另存，不覆蓋預設輸出。
- 最終原程序、數量與 stderr：BASE-notebook-default-run.json、BASE-notebook-modified-run.json。
- 自行重跑控制時，把 OUT 指向 peer 專屬資料夾即可；原始保存資料保持。

## 來源閱讀

- source-prep.json；peer-source-reading.json/.md 與 peer-source-exact-checks.json 沿用完整官方來源核讀。
- 作者已讀 10 PDF 原尺寸、10 PPT 全文／63 OMML／4 notes、79 段 canonical ASR、
  14 接觸表及 30 張候選原尺寸（採用 29 張）。
- 採用清單：sources/notes/BASE-author-selected-frames.json，含來源路徑與圖說。
- 原幀：sources/frames/la-exercise-1-4-2021/olE2_S6OuRw/t{毫秒}.png（1280×720）。
- 原片 338 秒補 RREF 限定；1146 秒已親讀 fewer->more 手寫修正。
- 594 秒只讀未採，改用 606 秒完整 n−n=0。
- main、Notebook 與講義都用 m 列 n 欄；ASR 多處 m/n 混聽，以原圖校正。

## 正式組裝與題解實跑

- 正式稿：sources/notes/BASE-lesson.json；resolved part1…3、practice、mc、practice-sections、selected-assets 同 BASE。
- 正文 54 節、36 題詳解、24 MC；29 原幀＋24 計算圖，共 53 圖。全題先由 root 完整閱讀通過。
- default：23 cases、302 arrays、2,048 values；modified：23 cases、310 arrays、1,722 values。
- figures 的二維解線與目標圖左留白已修；原 54aee1746f1a46709af0360b31557217 actual exit 0，局部重跑 default19/21、modified21。
- 題解資料：experiments/output/rank-and-solution-exercises-2021/practice/{arrays.npz,results.json}。
- 題解原 26fdb4bd72d547ba8767998e30217ff8 actual exit 0：34 數值組、185 arrays／1,027 值、117 精確比較；Q21/23 為證明。
- 主文與 Q36 的刊出程式從 HTML 直接抽出 exec，實際 stdout 在 practice/results.json 的 published_programs。

## 最終作者交接

- handoff.json/.md、author-source-reading、author-source-review、author-native-review、author-qa 同 BASE 均完成。
- 嚴格 KaTeX 原 7570ef1fb39a48e59d84a75bf87dad30 actual0：694 式、0 錯誤／警告。
- c=0 的 scaling 標題已條件化，modified31 局部刷新原 9dc9f78d177746e58570636ff7f79f58 actual0；主圖／預設圖像不變。
- 作者 97 張成品圖全部原尺寸讀完，兩個留白與零倍率標題 finding 全部 resolved。
