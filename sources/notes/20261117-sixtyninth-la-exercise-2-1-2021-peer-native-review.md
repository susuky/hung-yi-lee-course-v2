# 第 69 篇原尺寸圖面互審：通過

共 77 張，均實際開啟原尺寸圖片。

## pdf

- assets/slides/la2021-2-1/page-001.webp： 封面 2-1。
- assets/slides/la2021-2-1/page-002.webp： 第58題 A=diag(-1,-1), B=diag(1,-1)，明問 BA 的幾何意義；對 y 軸反射。
- assets/slides/la2021-2-1/page-003.webp： 第60題每欄 a_jj b_jj e_j，對角線允許零。
- assets/slides/la2021-2-1/page-004.webp： 59 下三角 i<j 為零；61 上三角 i>j 為零；對角線不受零限制。
- assets/slides/la2021-2-1/page-005.webp： 逐列確認 A=[[1,-1,2,-1],[-2,1,-1,3],[-1,-1,4,3],[-5,3,-4,7]]；B須4×2、rank2、AB=0。
- assets/slides/la2021-2-1/page-006.webp： 63求 AB=0, BA非零；n>=2才有構造。64詢問rank AB與BA，來源措辭proven/disprove，反例即可否定。
- assets/slides/la2021-2-1/page-007.webp： 65矩形 A(m×n),B(n×m)，trace AB=trace BA；PPT note只寫tricky。
- assets/slides/la2021-2-1/page-008.webp： 66原題明確只要求 E_rs B，右乘BE為教材延伸。
- assets/slides/la2021-2-1/page-009.webp： 68 A、B同尺寸對稱；AB對稱 iff AB=BA，並要求2×2不可交換反例。

## frames

- assets/frames/matrix-products-exercises-2021/t096000.png： A=-I 原式與(-a,-b)手寫均可辨；半圈箭頭完整。
- assets/frames/matrix-products-exercises-2021/t144000.png： 上左 B(a,b)=(a,-b)已寫；下方仍是旋轉舊圖，圖說明示讀上方。
- assets/frames/matrix-products-exercises-2021/t180000.png： B上下鏡射圖已替換，端點(a,b)、(a,-b)清楚。
- assets/frames/matrix-products-exercises-2021/t258000.png： 箭頭右往左先A後B，原題BA圈起，合成C括號完整。
- assets/frames/matrix-products-exercises-2021/t288000.png： 兩個方塊各有中間方向箭頭，B反射圖在左，A旋轉在右。
- assets/frames/matrix-products-exercises-2021/t318000.png： 完整串接圖新增y reflection字樣，和BA幾何意義一致。
- assets/frames/matrix-products-exercises-2021/t438000.png： 對角A、B已寫，下方結果僅左括號未填，圖說精準。
- assets/frames/matrix-products-exercises-2021/t462000.png： 乘積對角逐項a_ii b_ii全部填出，非對角兩塊0。
- assets/frames/matrix-products-exercises-2021/t540000.png： i<j圈起，第一圖右上0；對角線分界完整。
- assets/frames/matrix-products-exercises-2021/t552000.png： 左下區域斜線填滿，右上0；第二矩陣才起筆，圖說僅說第一個。
- assets/frames/matrix-products-exercises-2021/t588000.png： 下三角 A、B、AB 三圖完成，允許區斜線與右上0相符。
- assets/frames/matrix-products-exercises-2021/t642000.png： 下半上三角三圖完成，左下0；上下對照清楚，未將口述左右滑誤帶入圖說。

## main

- experiments/output/matrix-products-exercises-2021/main/figures/01-entry.png： 四個乘積項表與總和清楚，c22抵消成零；無遮擋。
- experiments/output/matrix-products-exercises-2021/main/figures/02-source58.png： 修後圖例在圖外，上方兩順序標題清楚，三向量端點均可見。
- experiments/output/matrix-products-exercises-2021/main/figures/03-order.png： 最新圖例不遮(-2,1)/(-1,2)端點，旋轉伸縮順序差可見。
- experiments/output/matrix-products-exercises-2021/main/figures/04-rotation45.png： 45度與30度軸兩種路徑三色端點分開，刻度/座標標籤完整。
- experiments/output/matrix-products-exercises-2021/main/figures/05-diagonal.png： 對角底色和第二對角零清楚，乘積6/0/-5吻合。
- experiments/output/matrix-products-exercises-2021/main/figures/06-scaling.png： 左右縮放與雙側表完整，整欄零和負數均可讀。
- experiments/output/matrix-products-exercises-2021/main/figures/07-lower.png： 右上零、允許k熱圖對應j≤k≤i；刻度與標題完整。
- experiments/output/matrix-products-exercises-2021/main/figures/08-upper.png： 左下零、熱圖對應i≤k≤j，(1,3)=17可讀。
- experiments/output/matrix-products-exercises-2021/main/figures/09-mixed.png： 乘積兩側非零及逐項表完整，c22=7清楚。
- experiments/output/matrix-products-exercises-2021/main/figures/10-strict.png： rank4到0各點/刻度可讀，N⁴零矩陣完整。
- experiments/output/matrix-products-exercises-2021/main/figures/11-source62.png： RREF與兩核方向表完整，B=NC rank2/AB零圖清楚。
- experiments/output/matrix-products-exercises-2021/main/figures/12-kernel-mixed.png： 新B四列3,0/4,5/1,2/1,-1可讀，rank2與零乘積正確。
- experiments/output/matrix-products-exercises-2021/main/figures/13-kernel-singular.png： B兩欄倍數、rank1標題與AB零表可讀。
- experiments/output/matrix-products-exercises-2021/main/figures/14-source63.png： 二維AB零/BA非零與rank0、1各自明示。
- experiments/output/matrix-products-exercises-2021/main/figures/15-zero3.png： 三維補零反例完整，AB零及BA第二列首項1可見。
- experiments/output/matrix-products-exercises-2021/main/figures/16-trace.png： 對角線底色清楚，2×2/3×3尺寸與共同跡2完整。
- experiments/output/matrix-products-exercises-2021/main/figures/17-trace-cycle.png： ABC/BCA/CAB跡1、BAC跡0，四矩陣與對角強調清楚；修後caption應說交換A/B。
- experiments/output/matrix-products-exercises-2021/main/figures/18-unit.png： E13左乘搬第3列→1，右乘搬第1欄→3，對應格數字清楚。
- experiments/output/matrix-products-exercises-2021/main/figures/19-unit-connect.png： 中間2與2相連，右表E13的1位置清楚。
- experiments/output/matrix-products-exercises-2021/main/figures/20-unit-miss.png： 中間2與3不連，右表全零；標題和格表一致。
- experiments/output/matrix-products-exercises-2021/main/figures/21-symmetric.png： 六表顯示轉置=BA與反對稱交換子，數值對照清楚。
- experiments/output/matrix-products-exercises-2021/main/figures/22-polynomial.png： B=A²+I 與AB/零交換子四表完整，對稱性可逐格檢查。

## notebook

- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-005-08.png： 四格逐項乘法輸出完整，標題與總和可讀。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-007-15.png： 180度旋轉/反射箭頭與圖外圖例全部可讀。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-009-07.png： 修後兩順序終點分開，圖例不遮端點。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-011-06.png： 對角線三表與零位置可讀。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-013-08.png： 四表縮放結果與倍數標題無裁切。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-015-08.png： 三角表與熱圖的座標/中間k完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-017-04.png： 冪次rank折線每點與y標籤完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-019-27.png： 四列RREF/核/B/AB數表完整，標題未截斷。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-021-09.png： rank0與1兩乘積及原因子完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-023-06.png： 三維嵌入例AB全零、BA非零位置與rank完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-025-08.png： 矩形乘積兩跡2，三表對角底色與標題清楚。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-027-04.png： 三個循環1與非循環0標題、四矩陣均完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-029-10.png： 左右搬列欄標籤清楚，選取方向與數表相符。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-031-08.png： 接點2/2，E13結果清楚。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-033-11.png： 六表轉置/交換子正負號、標題完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-035-06.png： 同一 A 的多項式 B 及 AB、交換子零矩陣四欄完整；數字與對角底色清楚。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-notebook-images/cell-037-10.png： 新整數矩陣的 A、B、AB 與逐項乘積表全部可讀；負號、總和及各列標頭無裁切。

## peer_controls

- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-01-08.png： 1×2 乘 2×1 的分數輸入與單一輸出 -4 清楚；逐項乘積 2、-6 與總和吻合。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-02-15.png： 60 度旋轉與 -15 度軸反射兩條路徑分開，圖外圖例和三支箭頭清楚；水平與垂直座標完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-03-06.png： 剪切順序的兩張向量圖可讀，圖外圖例不遮箭頭；右側 x 與 Bx 的重合符合輸入。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-04-06.png： 零與分數對角元素的三矩陣清楚，2/3×6=4 且零位置保留。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-05-08.png： 3×2 矩陣左右縮放、零列與負分數正確；四個表格邊界完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-06-08.png： 改為上三角後乘積與結構可非零位置同步，九個乘積位置與 k 軸完整可讀。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-07-04.png： 零矩陣、MAX_POWER=1 的秩曲線保留 k=0、1 兩點；右側另顯示 N 的維度次方 N²，標題及刻度完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-08-17.png： 2×3 矩陣的一維核、3×2 的 B=NC 與 AB=0 形狀正確；RREF 與核基底分開標示。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-09-09.png： A=0 的兩側乘積皆零，AB 與 BA 的 rank=0 標題符合改參結果。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-10-06.png： 最小 N=2 的 AB=0、BA 非零例，四矩陣與 rank=0/1 標題完整。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-11-08.png： 1×3 與 3×1 的跡比較顯示共同乘積、1×1 AB 與 3×3 BA；跡 -8 與底色清楚。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-12-02.png： 最終局部刷新已實看：1×2 的 A 標成輸入 A，沒有對角強調；ABC、BCA、CAB 分別為 1×1、2×2、3×3，跡皆 6。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-13-10.png： 4×4 矩陣單位 E(3,2) 左搬第 2 列至第 3 列、右搬第 3 欄至第 2 欄，標題方向與數字吻合。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-14-08.png： E24 E31 的中間索引不接，三個 4×4 矩陣與零結果清楚；標題明寫 4 與 3。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-15-11.png： 3×3 對稱因子、非對稱 AB、BA 與反對稱交換子六表排列完整，負號及非零對稱位置易讀。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-16-06.png： 三次多項式含分數係數，B 的 17/2、AB 的 61/2 均清楚；零交換子與可交換敘述符合結果。
- sources/notes/20261117-sixtyninth-la-exercise-2-1-2021-peer-control-images/control-17-10.png： 3×1 乘 1×4 的新種子資料正確展開為 3×4；十二列乘積表全數可讀，只有 k=1 欄符合 inner=1。
