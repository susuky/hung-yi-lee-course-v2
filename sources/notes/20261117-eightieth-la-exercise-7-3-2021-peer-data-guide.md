# 正交補習題：獨立互審資料指南

Lesson: orthogonal-complement-exercises-2021
作者：/root/resume54_author
父 claim：sources/production/20261117-eightieth-la-exercise-7-3-2021.json（由 root 維護）

## 核心與已保存主資料

- 核心：experiments/orthogonal_complement2021.py
- main：experiments/output/orthogonal-complement-exercises-2021/main/calculations.json
- 原主程序 f50e4f7a041045a0b9c05bad59512674，親讀 actual exit_code=0、has_more=false；觀察 cbf560147d7d401eb573cfc66193b1f1。
- 32 packets／1527 exact arrays／7968 exact values／69 RREF／90 row operations。
- 第一次啟動只有 Python SyntaxError（多一個右括號），尚未計算；修正後上述主程序才是已保存的完整結果。
- 不重建 main；請以獨立實作對照保存值。

## Packet 格式

top-level 為 lesson_id、seed、field、cases、counts。
每個 packet 有 label、kind、exact、arrays、shapes、info。
exact 保存精確字串，arrays 保存同一實數的浮點展示值；shapes 明列空基底 n×0、空約束0×n。
info.row_reductions 保存每一步初等矩陣 E、步驟矩陣、總左乘矩陣、RREF、核基底、pivots、free_columns、operations。

space_data 對生成矩陣 S 選原始 pivot 欄成 C，解 Cᵀz=0 得 B，再解 Bᵀx=0 得 double_basis。
P=C(CᵀC)⁻¹Cᵀ，Q=B(BᵀB)⁻¹Bᵀ；空基底時 Gram 為0×0，P為零矩陣。
所有來源例子採實 Euclidean inner product。Gram–Schmidt 保留未單位化的正交基底，所有數值仍是精確有理數。

## 涵蓋

11道原題57、58、59、60、61、63、64、65、67、72、73。
主資料包括非獨立生成集合、唯一正交分解與移動分量、斜補空間、矩形四空間、雙重正交補、正交基底尾段、逐步Gram–Schmidt、Gram方程、投影重複、自伴內積、兩個互補投影、分塊Gram、最近距離、基底更換、一般矩陣是否為正交投影、反射。
另有零生成集合、空基底、整個空間、零矩陣、滿欄秩矩陣、0步投影、0維分塊，以及4組 seed100 新例。

## 來源

20261117-eightieth-la-exercise-7-3-2021-author-source-checkpoint.json/.md 已落盤，原 a80d5dcd2bd64045855f61c6045dc786 actual0。
13 PDF全文/native、13 PPT／86 OMML／45 embedded PNG、100 ASR全讀。
30 原幀作者原尺寸讀過，採26；官方頁採8。source-selected-assets.json列精確圖說與時間。
原片完整，只有結尾3040.335057–3071.047982的靜音。
Q67(b)另補內積自伴說明；Q73補 M=[C B] 的分塊 Gram 化簡。

## 已執行 Notebook 與全部改參

Notebook：notebooks/20261117-orthogonal-complement2021.ipynb
41 cells／20 code cells／18 PNG；18 控制／45 參數。
原整本執行 6ac1c9ed0ff24b35bb71fdda79bff7ee，actual exit0，觀察 a0748114e4c346e8ba10da03adbd0609。
原作者改參 d0ae8ef3a4d14022b74a88cd95043902，actual exit0，觀察 c1104591c6ab4295affd71c369faff29。
兩者 cell errors/stderr 均空；程序的 IPKernelApp 啟停訊息另保留在原輸出。

- main/calculations.json：32 packets／1527 arrays／7968 values／69 RREF／90 rowops。
- notebook-seed101/calculations.json：32 packets／1535 arrays／8038 values／69 RREF／94 rowops。
- notebook-seed101/editable-controls.json：18 packets／809 arrays／3875 values／36 RREF／38 rowops。
- author-controls/editable-controls.json：18 packets／799 arrays／3509 values／36 RREF／33 rowops。
以上四個資料夾都在 experiments/output/orthogonal-complement-exercises-2021/，共100 packets／4670 arrays／23390 values／210 RREF／255 rowops。

控制設定 .qa/20261117-eightieth-la-exercise-7-3-2021-notebook-spec.json，每個 controls item 內有 parameters、defaults、author_changes、code。
18 控制依序 complement, span, decomposition, uniqueness, oblique, four_spaces, double, orthogonal_tail, gram_schmidt, gram_formula, repeat, self_adjoint, products, block, nearest, basis_change, matrix_test, reflection。
實驗格為 cell5、7、9…39；setup 是 cell1，完整 baseline 是 cell3。做參數互審時沿用保存 baseline。
sources/notes/20261117-eightieth-la-exercise-7-3-2021-notebook-controls-index.json 列完整欄位與格號。
Notebook 預設圖及作者改參圖的索引分別是 20261117-eightieth-la-exercise-7-3-2021-notebook-run.json、20261117-eightieth-la-exercise-7-3-2021-author-controls.json。

## 作圖與正文

experiments/orthogonal_complement2021_figures.py 產出26張主圖。
原完成程序 f54d14ec8a1c46aba55710617f5e3591 actual0；只補完先前未畫的22張，原已完成4張保留。
manifest 在 main/figures/manifest.json，網頁圖在 assets/diagrams/orthogonal-complement-exercises-2021/。
作者已逐張原尺寸看完26主圖，皆通過。

54主節：.qa/20261117-eightieth-la-exercise-7-3-2021-author-part1.json、part2.json、part3.json（各18節），root已全文審閱通過。
36詳解：.qa/20261117-eightieth-la-exercise-7-3-2021-author-practice1.json、practice2.json（各18題）。
組裝後會有26原幀＋8官方頁＋26計算圖，共60圖，所有圖各用一次。


## 最終作者交接

# 正交補習題作者交接

完整稿：sources/notes/20261117-eightieth-la-exercise-7-3-2021-lesson.json
預覽：sources/notes/20261117-eightieth-la-exercise-7-3-2021-draft.html
Notebook：notebooks/20261117-orthogonal-complement2021.ipynb

## 內容

54 主節、6 組練習，共 36 題完整解答與 24 題選擇題。60 張圖包括 26 張原影片幀、8 張官方頁面與 26 張實算圖。
Notebook 41 格、20 格程式已實際執行，18 張輸出圖；18 個實驗的 45 個參數全部另改新值執行。

正文依次完整證明正交補封閉、span 的正交補、正交分解存在與唯一、維度公式、四個基本空間、雙重正交補、基底尾段、Gram 方程、投影平方與對稱、互補投影乘積與總和。
第73題的原片尾端問題，補上 M=[C B] 的分塊 Gram 直接化簡；另以最近點、基底更換、矩陣辨認、反射與最短解接到可算例子。
W={0}、W=R^n、空基底與矩形矩陣的環境空間均保留完整條件。

## 實算與原程序

四套保存資料共 100 packets、4,670 arrays、23,390 個精確值，210 次 RREF、255 個列運算步驟。
練習另存 28 組數值題、152 arrays、649 個精確值；393 值直接與題解期望值比較。其餘題目為完整證明。
兩段刊出程式從正文／第36題 HTML 抽出實際執行，stdout 與答案一致。
所有原程序及 actual exit0 證據見 sources/notes/20261117-eightieth-la-exercise-7-3-2021-handoff.json。
主資料沿用 main／seed101，不重建已完成資料。

## 來源與原尺寸審讀

原片 CsW2uE8pc-I 完整3071.047982秒、100 ASR cues已讀。唯一長靜音是3040.335057秒至片尾，沒有片中缺音。
13 PDF、13 PPT、86 OMML、45內嵌PNG與所有文字完整閱讀，無實質speaker notes。
作者已看30張原生影片幀並採26張；13張官方原頁、45張PPT內嵌圖、26主圖、18預設Notebook圖及18改參圖，全數原尺寸看過。
完整來源可標 source_read_complete=true，既有來源ID la2023-7-3-written／la2023-7-3-pptx 保留，實際年份為2021。

## 驗證與交接

KaTeX 1,147 式／158 display，零錯誤、零警告。
Root 已全文讀完54主節、36詳解與24MC；最後60張圖說及4筆來源已送root核讀。
唯一圖面局部修改是零步數的投影圖，橫軸只列0次；保留原數值，只重畫作者控制11並同步Notebook內嵌來源，原d27387ac385d4d2ba17c81c27c554475 actual0，新圖已親讀。
首圖 eager/high、程式區鍵盤focus、現成ready先備課程ID與內頁路由均已檢查。
作者沒有未解項目；/root/resume54_peer 正在獨立覆算與圖文互審。正式課表／catalog／routes／content由root整合。
