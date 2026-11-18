# 第 61 批 Cycle Detection：互審入口

- BASE：20261116-sixtyfirst-cycle-detection2021
- lesson：cycle-detection-homework-2021
- course row：la2021-fall-t12-r003
- task_id：0d38fd0995c84251a2830debf2cb5fc6
- 正式草稿：sources/notes/20261116-sixtyfirst-cycle-detection2021-lesson.json
- 正文 62 節；另 10 節收 60 題完整解答，24 MC；64 張唯一圖（26 原幀、14 官方頁、24 計算圖）。
- 來源與 source exact 已完整完成；沿用保存檔，不重抓影片或重跑 ASR。
- 使用 .qa/torch-env/Scripts/python.exe；NumPy、SciPy 1.18.1、SymPy、Matplotlib、nbclient 均在此環境。

## 來源

完整來源包 sources/notes/20261116-sixtyfirst-cycle-detection2021-peer-source-preparation.json/.md。
精算 sources/notes/20261116-sixtyfirst-cycle-detection2021-source-exact-checks.json：
25 組，全部 4,165 張 1–4 節點無自環有向圖，官方 P1 列附加／刪除與 P2 冪次，和獨立拓樸判定一致。原程序 3c7001f0e115455fbeacea466abfaaa7 actual exit 0。這一輪已充分，不重跑全枚舉。

原影片 jGXVBxb-Y-U 約 2244.905215 秒，76 段 ASR 0–2244.88 全讀。
34 頁 PDF/PPT、原 Notebook 28 cells /15 code、36 行 judge、6 頁 UCI 補充皆已全讀。
採用原幀與官方頁／圖說見 BASE-selected-assets.json。
原始作業保存在 sources/notebooks/la2021-cycle-detection-official.ipynb。

## 保存數據

所有資料位於 experiments/output/cycle-detection-homework-2021/：

| Packet | NPZ | metadata | arrays | values |
| --- | --- | --- | ---: | ---: |
| 作者 main | main/arrays.npz | main/results.json | 421 | 62758 |
| Notebook seed81 | notebook-seed81/arrays.npz | notebook-seed81/results.json | 421 | 62758 |
| Notebook 22 控制預設 | notebook-seed81/custom.npz | notebook-seed81/custom.json | 272 | 61177 |
| 作者實改 22 控制 | author-controls/custom.npz | author-controls/custom.json | 267 | 10026 |
| 新練習精算 | practice/arrays.npz | sources/notes/BASE-author-practice-checks.json | 329 | 3358 |

合計 1710 arrays / 200077 values。
main 34 cases =26 主例 +8 fresh，seed81 同範圍另一個 seed。
請逐項讀保存資料，用獨立實作重算；不要重跑作者 build 或整本預設 Notebook。

Core：experiments/cycle_detection2021.py
圖：experiments/cycle_detection2021_figures.py
main 原程序 da81c31dd0eb4bad9ced660f1bb39c61 actual 0。

JSON cases 每項含 name、kind、parameters、array_keys；exact_arrays 逐鍵存 shape 與十進位整數字串，NPZ 是方便畫圖的浮點版本。timing 的實測秒數列在 float_keys，其餘是整數／布林結果。非常大的矩陣冪要以 exact_arrays 為精確答案，再與 NPZ 浮點視圖比較。不要要求另一輪 wall clock time 相同。

主要功能：
representation：B 為 edge×node，A 為 source-row/destination-column；CSR data/indices/indptr、degree、rank。
p1_trace：state_000... 保存每輪整個佇列；queue_lengths/selected_edges/matched_counts/added_counts；coefficients 是找到零列的非負原邊係數，balance=B.T@c；witness 是 DFS 的閉合節點列。
powers：精確整數與 Boolean 每次冪、diagonals/traces/nnz、first_detected（0 表示設定區間內未找到）、detected_in_window 與 graph_has_cycle 分開。
circulation：反轉三角形的最後邊後得到 DAG，相依係數必須帶負號。
original_generator_case：忠實重現首邊漏存與重複邊消耗抽樣名額；seed0,n4,m5 得3邊。
generated：明確 n、精確 m、seed、dag；合法邊不重複抽取。
isolated_case：明確 n 與 max(endpoint)+1 對照。
dag_order：Kahn 的 order、remaining 與 degree_history；有環時只取出局部次序。
relabeled：order 給新序號對應舊節點；P=I[order]，Anew=PAP.T，Bnew=BP.T。
closure：長度 1..n 與含 I 的可達閉包。
overflow：兩層 width 的三步計數，width16 得256、uint8得0；closed 增加回邊。
ring_overflow：layers 層、每層 width 點且相鄰層完全連接；預設4×5，A^5 對角256，uint8整張零。
sparse_storage：只建立稀疏資料；稠密大小為 n² × itemsize 的估算。
helpers：list alias、shallow copy、二維 where 的兩軸。
benchmark：同一批圖的 P1、Boolean P2、迭代 DFS 中位時間。

## Notebook 與 56 個參數

notebooks/20261116-cycle-detection2021.ipynb：47 cells /23 code，22 輸出圖。
整本原程序 f58da62e9ceb459c8e693ac5c0bbd57b actual 0，10.827 秒。
BASE-notebook-run.json 列圖徑；BASE-notebook-text.json 列文字輸出。
初始化嵌入 CORE_SOURCE、FIGURE_SOURCE；只在 setup build seed81 一次。
要實際改參數時，可沿用 .qa/BASE-author-controls.py 的初始化方式：從保存 Notebook 執行嵌入 source，跳過已完成的 build 呼叫，另設 peer 專屬 OUTPUT，執行實際程式格。修改自己的 metadata 時依 array_keys 刪除，不用前綴模糊刪除。
圖由 draw(number, case_dict) 直接取該格數據；get_case(data,prefix) 處理固定 main 的前綴。

| cell index | 控制 | 參數 |
| ---: | --- | --- |
| 3 | representation | N, EDGES |
| 5 | p1_steps | N, EDGES, ORDER |
| 7 | p1_queue | N, EDGES, ORDER |
| 9 | circulation | REVERSE, SCALE |
| 11 | p2_steps | N, EDGES, MAX_POWER |
| 13 | eight_diagonals | N, EDGES, MAX_POWER |
| 15 | count_or_bool | N, EDGES, MAX_POWER |
| 17 | final_power | N, EDGES, MAX_POWER |
| 19 | long_cycle | N, MAX_POWER |
| 21 | topological | N, EDGES |
| 23 | closure | N, EDGES |
| 25 | generator | N, M, SEED |
| 27 | fresh_graph | N, M, SEED, DAG |
| 29 | isolates | N, EDGES |
| 31 | relabel | N, EDGES, ORDER |
| 33 | overflow | WIDTH, CLOSED |
| 35 | ring_overflow | WIDTH, LAYERS |
| 37 | storage | N, REACH |
| 39 | python_helpers | VALUE |
| 41 | timing | SIZES, REPEATS, CLOSED |
| 43 | self_loop | N, EDGES, ORDER |
| 45 | empty | N, EDGES, MAX_POWER |

作者已實改全部56個assignment並執行22格，原5214cec182544655b21d22fc671697a8 actual0。BASE-author-controls.json 每格參數、stdout、圖與耗時均存。自環、空圖、搜尋窗口尚未到最短環長、原產生器、Boolean/uint8 都有可讀輸出。peer 仍需自己改一次並驗算，但不擴充無關測試層。

## 文字、圖與練習

採用圖 assets/diagrams/cycle-detection-homework-2021/manifest.json 全24張。
圖4已把過寬的四個狀態改成2×2；圖23修正 axes flatten。
原24張生成曾在第23張停止，後以原 e3a2e8f19c264010b2b9ea50e824b7b9 完成23/24；圖4更新在 f58da62e9ceb459c8e693ac5c0bbd57b 先執行、再建立執行Notebook。所有預設數據未因畫圖重跑。

60 題全解：BASE-practice.json；24 MC：BASE-mc.json。
新題精算原 46bd4cff1a84475097b42edfef2b27d2 actual0，41groups/329arrays/3358values。
該程序也從正文 HTML 抽出五個完整函數，實際執行 p1_has_cycle、p2_has_cycle、exact_edges、graph_matrices、cycle_by_indegree。
測空圖、空邊圖、自環、二環、DAG、四點三環；所有答案一致。

P1/P2 原例第四條邊不同：P1 是1→3，P2是3→1。
P1每輪只刪首列，保留其他舊列；DAG三角形 r01+r12−r02=0 是負係數反例。
P1完整性和終止性分別用壓縮環與有限分枝的行走樹說明。
P2每個 k=1..n 都檢查，不檢查 I。三環＋孤立點 n4：A³有對角，A⁴對角零。
有向環與非零非負 circulation 的雙向證明已完整寫入。
只在「允許變號的加權矩陣」新題29展示 W²=0 但圖有環，與非負圖的判準分開。

最後組裝原6462e18cd0ec4b73b72bde46fa632e34 actual0。
KaTeX 原a247edfe36c74e6da58adb055bcc92be actual0，487式、0錯0警告。
結構QA原70e9f03de3e94ee2b0b8384b6c984e46 actual0。
原始兩個 HTML entity 在TeX裡已改成 gt/lt 指令，已同步練習原稿與正式稿；數值未變。

正式 UI、catalog、routes、docs 留由 root 整合；本作者只寫第61批專屬檔。
