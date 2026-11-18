# 第 83 批 native 圖面互審

狀態：**passed**。87 張均逐張以原尺寸開啟閱讀。

## main

- experiments/output/cycle-detection2023/main/figures/01-deadlock.png：箭頭、節點與矩陣值清楚，圖說吻合。
- experiments/output/cycle-detection2023/main/figures/02-deadlock-cancel.png：箭頭、節點與矩陣值清楚，圖說吻合。
- experiments/output/cycle-detection2023/main/figures/03-first-edge.png：箭頭、節點與矩陣值清楚，圖說吻合。
- experiments/output/cycle-detection2023/main/figures/04-five-draws.png：同種子、重複邊與期望曲線圖說吻合，表格完整可讀。
- experiments/output/cycle-detection2023/main/figures/05-controlled-draws.png：同種子、重複邊與期望曲線圖說吻合，表格完整可讀。
- experiments/output/cycle-detection2023/main/figures/06-expected-edges.png：同種子、重複邊與期望曲線圖說吻合，表格完整可讀。
- experiments/output/cycle-detection2023/main/figures/07-directed-capacity.png：容量、抽樣尺寸與種子對照均吻合，箭頭和表格無遮擋。
- experiments/output/cycle-detection2023/main/figures/08-shared-dimensions.png：容量、抽樣尺寸與種子對照均吻合，箭頭和表格無遮擋。
- experiments/output/cycle-detection2023/main/figures/09-redraw-dimensions.png：容量、抽樣尺寸與種子對照均吻合，箭頭和表格無遮擋。
- experiments/output/cycle-detection2023/main/figures/10-seed-map.png：容量、抽樣尺寸與種子對照均吻合，箭頭和表格無遮擋。
- experiments/output/cycle-detection2023/main/figures/11-input-interfaces.png：5×6 incidence / 6×6 adjacency arrows agree with 2→3→5→2 cycle; all four results True; labels and tables clear.
- experiments/output/cycle-detection2023/main/figures/12-duplicate-rows.png：Second queue state retains two 0→3 rows with distinct original-edge coefficient vectors; step counts and endpoint table readable.
- experiments/output/cycle-detection2023/main/figures/13-stub-results.png：Constant False correctly yields AC for three acyclic fixtures and Bug for two cycles; truth/return/confusion tables agree.
- experiments/output/cycle-detection2023/main/figures/14-dfs-results.png：Shared DFS returns all five fixture truths; all AC and confusion diagonal clear.
- experiments/output/cycle-detection2023/main/figures/15-timing-scope.png：Call-order timeline separates generation/conversion before timing; reference graph building/find_cycle, student calls and per-fixture output inside; legend leaves all data visible.
- experiments/output/cycle-detection2023/main/figures/16-print-versus-return.png：Print-only implementation returns None on all five fixtures; table consistently shows five Bug results.
- experiments/output/cycle-detection2023/main/figures/17-shared-budget.png：Shared 300-second scenario shows cumulative 35,80,130,170,220,310 and final 0 score; previous five sum to 40. Legend does not cover bars.
- experiments/output/cycle-detection2023/main/figures/18-csr-memory.png：CSR component widths and byte totals B168004/A108004 match independent formulas; dense 144000000/1152000000 values and decimal KB units readable.
- experiments/output/cycle-detection2023/main/figures/19-retained-output.png：Downloaded official P1/P2 retained execution counts 23/24 and ten Bug each remain distinct from video five AC/five Bug and 0.132039 seconds.

## notebook

- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-005-01.png：Two-process wait/resource graphs and identity powers readable, direction matches original case.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-007-01.png：Seed0 five-draw comparison shows 2021 three edges vs 2023 four; fifth 0→3 duplicate and graph arrows agree.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-009-01.png：Seven scripted endpoint draws yield six nonself attempts and four unique directed edges; two opposite-edge pairs clear.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-011-01.png：Four-node expectation uses integer draw ticks0–8 and visibly increasing duplicate expectation; distinct-edge curve below draws after first.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-013-01.png：All six directed nonself edges and 3×3 off-diagonal-one matrix visible; reverse directions occupy separate positions.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-015-01.png：Original dimension loop shows 1775/6849 repeated ten times; two randint calls and zero-based indices match source.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-017-01.png：Redraw dimensions graph and table show five distinct draw pairs; requested and retained series coincide with displayed table.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-019-01.png：Student-ID table shows 8201054 then seeds82010541/42 and ten graphs each; plotted retained counts correspond to independent draws.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-021-01.png：Both interface matrices and arrows agree with 2→3→5→2; four True results visible with no clipping.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-023-01.png：Diamond DAG step2 duplicate 0→3 endpoints retain distinct nonnegative original-edge rows; termination remains acyclic.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-025-01.png：Actual official P1 judge with shared DFS returns five AC; confusion matrix3 false/2 true correctly on diagonal.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-027-01.png：Five small cases finish by220 seconds, final by310; shared300 budget and40/50score consistently plotted.
- sources/notes/20261117-eightythird-la-cycle-detection2023-notebook-images/cell-029-01.png：Sparse component sizes and byte table match independent values; both dense-size estimates readable.

## peer_control

- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/01-deadlock-01.png：新參數圖形、箭頭與數字完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/02-generator-01.png：新參數圖形、箭頭與數字完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/03-scripted-01.png：新參數圖形、箭頭與數字完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/05-capacity-01.png：新參數數字、曲線、表格與標題完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/06-dimensions-02.png：SIZE=0 明列未呼叫產圖，空表顯示沒有項目。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/07-batch-01.png：新參數數字、曲線、表格與標題完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/08-seeds-01.png：新參數數字、曲線、表格與標題完整可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/09-interface-01.png：空邊集合、None 回傳與小數預算邊界的圖表吻合實算，可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/11-judge-01.png：空邊集合、None 回傳與小數預算邊界的圖表吻合實算，可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/12-grading-01.png：空邊集合、None 回傳與小數預算邊界的圖表吻合實算，可讀。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/13-memory-01.png：零條邊仍顯示 CSR indptr 4/24 bytes；數值表與長條正確。
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/04-expectation-01.png：Final source: ATTEMPTS=0 now has only integer x tick 0 on both panels; zero-value markers visible.
- sources/notes/20261117-eightythird-la-cycle-detection2023-peer-control-images/10-queue-01.png：Final zero-step case: only x=0/y=3 integer ticks; original three endpoints and identity coefficients remain readable.

## official_pdf

- assets/slides/la2023-la-2023-hw1/p01.png：2023 HW1 Cycle Detection cover, dated2023.09.22; two TA names/IDs visible.
- assets/slides/la2023-la-2023-hw1/p02.png：Outline covers graph/cycle/deadlock, P1/P2, Python tips and submission.
- assets/slides/la2023-la-2023-hw1/p03.png：Task introduction divider.
- assets/slides/la2023-la-2023-hw1/p04.png：Directed-vs-undirected examples; task explicitly concerns directed cycles.
- assets/slides/la2023-la-2023-hw1/p05.png：Directed cycle4→6→7→5→4 in eight-node example; red edge list matches arrows.
- assets/slides/la2023-la-2023-hw1/p06.png：Resource allocation/wait diagram R1→P1→R2→P2→R1; body supplies single-instance/hold-and-wait assumptions.
- assets/slides/la2023-la-2023-hw1/p07.png：Problem1 divider.
- assets/slides/la2023-la-2023-hw1/p08.png：Incidence row=edge, column=node, source−1/destination+1; ten rows×eight columns, final four highlighted cycle edges.
- assets/slides/la2023-la-2023-hw1/p09.png：Original row-dependence claim is strengthened in lesson to nonzero nonnegative circulation; row example edges2→1,1→0,0→2,1→3 tracked through additions.
- assets/slides/la2023-la-2023-hw1/p10.png：Termination page shows zero-row success and one-row stopping hint; lesson gives precise at-most-one/observational-window handling.
- assets/slides/la2023-la-2023-hw1/p11.png：Official P1 stub returns False; five-edge hint incidence matrix5×6 is visible.
- assets/slides/la2023-la-2023-hw1/p12.png：Problem2 divider.
- assets/slides/la2023-la-2023-hw1/p13.png：Adjacency8×8 with source row/destination column; ten original edges mapped correctly.
- assets/slides/la2023-la-2023-hw1/p14.png：A² expansion highlights 2→1→0; four-node A source differs from P1 row-add example and matches new body.
- assets/slides/la2023-la-2023-hw1/p15.png：A,A²,A³ shown with A³ diagonal1,1,1,0 and final row0,0,1,0; source P2 column2 reading confirmed.
- assets/slides/la2023-la-2023-hw1/p16.png：P2 stub6×6 adjacency hint and returnFalse; source matrices align with5-edge interface example.
- assets/slides/la2023-la-2023-hw1/p17.png：Implementation asks two Boolean functions and permits scipy.sparse/NumPy; study text accurately explains sparse read costs.
- assets/slides/la2023-la-2023-hw1/p18.png：Python tips divider.
- assets/slides/la2023-la-2023-hw1/p19.png：Original List() typo explicitly corrected to list()/[]; alias and slicing examples visible (A/B share appended−17, C shallow copy appended123).
- assets/slides/la2023-la-2023-hw1/p20.png：NumPy/CSR table includes shape,argmax,where andmin; np.where(...)[0] gives row-index component for2D; source table visually read.
- assets/slides/la2023-la-2023-hw1/p21.png：NumPy/CSR diagonal,addition,first-row slice,vstack andmatrix dot APIs visually read; these operations underlie retained P1/P2 examples.
- assets/slides/la2023-la-2023-hw1/p22.png：Assignment workflow copyColab/finish two functions/change seed andsizes; saved output containsAC0,2,3,4,6 andBug1,5,7,8,9,0.132039sec.
- assets/slides/la2023-la-2023-hw1/p23.png：Each problem50%=5×8+10; ranges1000≤nodes/edges≤6000 then10000≤…≤12000; no selfloops; groups consecutive;5min perproblem.
- assets/slides/la2023-la-2023-hw1/p24.png：Historical2023 submission requires whole {studentID}_HW1.ipynb toNTUCool; slide screenshot showsFile→Download→ipynb.
- assets/slides/la2023-la-2023-hw1/p25.png：Historical deadline2023/10/4 23:59, late0.8/day up to3days, wrongformat0.9 andplagiarism rules; source archive only.
- assets/slides/la2023-la-2023-hw1/p26.png：Q&A divider; full spokenQ&A additionally read from96-cueASR.

## video_frame

- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t780000.png：Resource/process rectangles/circles and four allocation/wait arrows support both caption andalt.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t924000.png：Incidence10×8 and highlighted bottomfourrows match caption/alt; source−1 andtarget+1 visible.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1050000.png：All three matrices and yellow appended shortcut rows visible; caption explicitly supplies directed nonnegative-circulation condition.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1188000.png：Termination text complete; caption accurately separates shown rule fromlaterQ&A successor handling.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1356000.png：Eight-node adjacency andten-edge list align;caption directionrow i→column j correct.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1506000.png：A³ diagonal(1,1,1,0) andfinalrow(0,0,1,0) visible; revisedalt correctly saysnode2column.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1644000.png：P2template showsTODO,6×6hint andreturnFalse,caption accurate.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1920000.png：At1920 code firstbranch visibly appends tobothrec andgraph_list; break aligned in nonselfbranch; screenconnecting status notmisrepresentedasexecution.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1932000.png：Caption now explicitly slices from index2, matching int(seed[2:]); final selected-assets fresh-read and author process379595c3bf434ac588109e7bdaadfd4e actual0 confirmed. Native get_p1/get_p2 code readable.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t1956000.png：student_id=b08201054 andrightparameterform visible withP2template below; captionexecution-order guidance consistent.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2004000.png：SavedAC0,2,3,4,6/Bug1,5,7,8,9 and0.132039sec exactly visible;caption doesnotclaimnewexecution.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2118000.png：Visiblegen_graph_list haswhile/ranges1000–2000,5000–8000 butnoinitialassignments;caption accurately refers tocompleteofficialcodeinbody.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2196000.png：sets parameter selected;five-edge5×6hint andreturnFalse visible. Original wrappedfinalzero issourceformatting;cleanbodymatrixverified.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2286000.png：Gradepage shows5×8+10 perproblem50%,consecutivegroups andfive-minute perproblem cap;captionaccurate.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2448000.png：Submission slide clearly requireswholeipynb withstudentID_HW1filename; menuillustrationiscorrectlydescribed.
- sources/frames/la-cycle-detection2023/xlBaEkP8wiY/t2898000.png：Highlighted0.132039seconds plus5AC/5Bug andjudgeURL downloader visible;captionconveysretainedoutputandjudgetimingreference.

