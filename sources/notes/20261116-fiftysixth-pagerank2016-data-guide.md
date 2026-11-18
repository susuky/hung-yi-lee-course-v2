# PageRank 2016：運算與互審入口

## 已完成的運算

- 主程式：experiments/pagerank2016.py。
- 主資料：experiments/output/pagerank-2016/main/arrays.npz 與 results.json。
- 原始主運算程序：1f2c6c0a307d4744899991d5e8397de0，作者已讀 actual exit 0。
- 主資料 seed 56，930 arrays、50,733 values，含 8 張新生成連結圖。
- Notebook：notebooks/20261116-pagerank2016.ipynb。
- 原始整本執行程序：80150640ff6a4c65a335ad6853bc57a3，作者已讀 actual exit 0。
- Notebook 共 47 cells、23 code cells 全部執行、21 PNG、0 error。
- Notebook 基準資料：experiments/output/pagerank-2016/notebook-seed76/arrays.npz 與 results.json；seed 76，930 arrays、50,733 values，另有 8 張新生成連結圖。
- Notebook 控制資料：同目錄 custom-arrays.npz 與 custom-results.json；21 controls，473 arrays、24,841 values。
- 繪圖程式：experiments/pagerank2016_figures.py。
- 24 張主圖：assets/figures/pagerank-2016/manifest.json。
- Notebook 輸出與原尺寸圖：sources/notes/20261116-fiftysixth-pagerank2016-notebook-run.json、-notebook-text.json、-notebook-images/。
- 固定與新圖都已有保存資料。互審請讀取後獨立重算，不呼叫 build 重做作者資料。

## 原始來源

來源總表：sources/notes/20261116-fiftysixth-pagerank2016-peer-source-preparation.json/.md。
原課精算：sources/notes/20261116-fiftysixth-pagerank2016-source-exact-checks.json，47 組、119 值。
作者來源閱讀：sources/notes/20261116-fiftysixth-pagerank2016-author-source-reading.json。
26 張採用原片幀：sources/notes/20261116-fiftysixth-pagerank2016-source-assets.json，已複製到 assets/frames/legacy-la2016-spring-t01-r029-1/，原尺寸 1024×768。

錄影共 2648.192 秒，283 秒之後原站與官方下載都是近靜音。講義依 19 頁 PDF/PPT、原影片畫面與官方參考文章補全推導；可聽口述只有前 10 cues。另有 PPT 內嵌 129.335 秒 PageRank／工具列 Q&A，6 cues 全部已讀，時間基準獨立。PPT 18、19 是補充頁，沒有出現在錄影中。

## 記號

A[i,j] 代表從來源頁 j 移到目的頁 i；所有機率向量都是欄向量。
m 是「跳轉」機率，沿連結的機率為 1-m。
raw 可以含全零欄；repaired() 把每個全零欄換成 w。
程式欄位 S 是修正出口後的連結矩陣；正文稱 H，以保留原課 S=全 1 矩陣/n 的記號。
M=(1-m)H+m v 1ᵀ；v、w 與起點非負且總和為 1。
stationary_system_rank 是 rank(M-I)，不是 rank(M)。

## 儲存結構

Store.put(prefix, values, exact=False) 把每個名稱存成 prefix_key。精確矩陣同時存在 results.json 的 exact_arrays（有理數字串，二維）與 NPZ 的浮點陣列。所有浮點鍵列在 float_keys。

results.json 的 cases 列出各案例的 kind 和輸入參數。14 組 exact_* 為原課四頁、加入跳轉、五頁分群、dangling 修正、偏好、兩頁週期、不可對角化及參考文章五頁、六頁等。主要浮點 prefixes：
base、damped、cycle、cycle_damped、b5、b5damped、repaired、personalized、zerov、non_diag、ref5raw、ref5、ref6raw、ref6、flow、family、dangling、nilpotent、twostarts、groups、sweep、stop、sparse、storage、permute、series、fresh1 至 fresh8。

analyze 保存 raw、S、M、v、w、dangling、m、x0、steps、history、mass、minimum、column_sums、residuals、eigenvalues、incoming_count、outgoing_count、stationary_system_rank。有唯一固定分布時另存 q、errors、stationary_residual；m>0 時再存 error_bound、universal_bound、posterior_bound、next_error_bound、contraction。eigenvalues 用兩欄存實部與虛部。

exact_case 保存有理矩陣、rref、rank、basis、特徵多項式係數、前四個狀態，以及唯一時的 q。raw_trace 保留未修正矩陣造成的總量流失，非負 Perron 向量只在譜半徑大於門檻時保存。nilpotent 的譜半徑為 0。

sparse_case 保存帶權邊輸入、來源／目的／權重陣列，以及逐邊累加和稠密乘法的整段結果。fresh cases 也都保存完整參數與原圖，不需要重新抽樣。

## Notebook 21 controls

|cell|control|kind|主要可改參數|
|---:|---|---|---|
|5|links|edges_analyze|n、edges、m|
|7|flow|flow|x0|
|9|original_iteration|analyze|x0、steps，原圖 m=0|
|11|teleport_matrix|analyze|m|
|13|cycle|analyze|x0、steps，兩頁 m=0|
|15|stationary_family|family|alpha|
|17|group_starts|two_starts|m、p、q、steps|
|19|dangling_raw|raw_trace|x0、steps|
|21|dangling_repair|analyze|w、v、m|
|23|damping_sweep|damping_sweep|values|
|25|contraction|two_starts|m、p、q、steps|
|27|stopping|stopping|m、tolerance、x0|
|29|personalization|personalization_comparison|m、v|
|31|zero_preference|analyze|m、v、x0、steps|
|33|sparse|sparse_case|n、links_per_page、seed、dangling_every、m、steps|
|35|storage|storage_counts|page_counts、links_per_page|
|37|new_link|reference_linkweight|extra_weight、m|
|39|new_page|reference_comparison|m|
|41|non_diagonalizable|analyze|m、x0、steps|
|43|permutation|permuted|order、m|
|45|series|finite_series|m、terms、v|

custom-results.json 每個 control 保存 kind、parameters、array_keys。remember 只刪除該 control 自己上一回記錄的 array_keys，因此個別重跑保留其他控制的資料。personalization 用 chosen_、uniform_ 子前綴；new_page 用 five_、six_、five_raw_、six_raw_ 子前綴，其餘直接存各函式回傳值。

cell 33 的左圖依 sparse control 保存資料繪製；右圖的數字個數依同一個 links_per_page 與固定 [1000,10000,1000000] 重新估算。cell 35 可以另外改頁面數，兩格設定各自獨立。
extra_weight>=0；機率分布非負且總和 1。zero_preference、stopping、finite_series 使用 0<m<=1。其他 m 範圍由所在案例決定；原課 A4 的 m=0 有唯一解，B5 的 m=0 有一族固定分布。

## 圖像局部修正

主圖 10 右邊圖例與長條重疊，已移到圖外下方。主圖 23 的第六頁註記移除，數值留在正文。Notebook cell 27 的達標文字改成「達到設定精度」，cell 33 的儲存估算跟隨 links_per_page。
局部刷新程序 338864acf1904b74a81fe24f18d29f51 已親讀 actual exit 0；只刷新 main 10/23 與 Notebook 17/27/33/39，重用原 main 與 seed76。原 custom 檔案保持在原處；刷新產物另存 .qa/20261116-fiftysixth-pagerank2016-legend-refresh-data/。
原局部刷新已 actual exit 0，main10/23 與四格 Notebook 的最終原尺寸圖已讀。

## 可直接核對的數字

- 原四頁固定比例 (12,4,9,6)/31，rank(A)=4，rank(A-I)=3。
- m=.15、均勻跳轉：[319839/868772, 30800/217193, 250173/868772, 43890/217193]。
- B5 加入均勻跳轉：[1/5,1/5,57/200,57/200,3/100]。
- dangling 原圖從均勻起點第一步總和 3/4；修正後且 m=.15 的 q=[22020,17600,35739,25080]/100439。
- v=(.7,.1,.1,.1) 的 q 約 [0.41246219,0.13186429,0.26776692,0.18790661]。
- A=I3、v=e1、m>0：q=e1，即使 M 有零元素也唯一且收斂。
- N3 的 -1/2 是代數重數 2、幾何重數 1；m=.15 時變成 -17/40，q=[1/3,40/171,74/171]。
- B5、m=.15、x0=e1、tol=1e-8：停止 k=130，residual/m=8.633180466806797e-9，實際 L1 誤差=1.068022309480554e-9。
- 有限路徑和保留 T 項，少掉的總量及 L1 誤差均為 (1-m)^T。

## 最後作者交接

主稿、36 全解與 24 MC 已組裝；handoff.json/.md、author-qa、author-math-qa、author-source-review 已保存。Notebook45 的窄範圍 log 刻度另以原程序 4c30711ae1ea46e8964c117076dd2fb4 成功局部刷新（actual exit 0），PNG 仍為 cell-045-01.png。原 whole Notebook 與 main/seed76/custom 保存資料繼續沿用。HTML 已使用 lt/gt 比較符號，Q29/MC17/18/19 的前提已補齊。
