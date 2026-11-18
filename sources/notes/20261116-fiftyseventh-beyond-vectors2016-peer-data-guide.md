# 第57講：獨立互審資料入口

BASE: 20261116-fiftyseventh-beyond-vectors2016  
Lesson: beyond-vectors-2016  
Windows task: 0d38fd0995c84251a2830debf2cb5fc6

## 已完成的實際執行

- core: experiments/beyond_vectors2016.py
- 主資料: experiments/output/beyond-vectors-2016/main/calculations.json
- main summary: 同資料夾 summary.json
- main 原 process 25645770a0874c63bf4cb6e132196633，actual exit 0。418 arrays、112266 values、347 exact arrays、66 expressions、48 checks、5 RREF、16 row operations、19 fresh cases。
- 初次原 3e166f4f2a4b4e949ba7f3557f1dddee 的數值已完成，儲存摘要時對 list 使用 get 而 exit1；現已以 dict 過濾修正並完整重跑上述 main。
- figures: experiments/beyond_vectors2016_figures.py
- 31圖: assets/diagrams/beyond-vectors-2016/manifest.json；plot-data.json 保存53組曲線採樣。
- figures 原 process a2d41139a8034873ac2d69e6a65f8f3c，actual exit0；作者已逐張native看完31圖。
- Notebook: notebooks/beyond-vectors-2016.ipynb
- 生成來源: .qa/20261116-fiftyseventh-beyond-vectors2016-notebook-spec.json、同BASE-notebook.py
- Notebook 原 process 5c3c58a508d54223b6cdb0465ff27841，actual exit0；47格、23code、21PNG、0 error。seed83。
- Notebook 主資料: experiments/output/beyond-vectors-2016/notebook-seed83/calculations.json
- 可改參數格資料: 同資料夾 notebook-custom.json
- 圖輸出索引: sources/notes/20261116-fiftyseventh-beyond-vectors2016-notebook-execution.json

## 資料結構

calculations.json 的 arrays 每組有 shape、values、exact（精確組才有）、description。exact 是逐列攤平的字串陣列；純量 shape=[]，exact 仍是長度1陣列。零項 Fourier 的空係數矩陣為0×0。expressions 同時存 sympy 與 latex；解析時以 x=Symbol("x",real=True) 指定同一個符號。

details 有各RREF的 pivots/operations/snapshots、Gram–Schmidt的每個投影分子分母、投影條件、Fourier第一峰與fresh_cases。每步列運算另有對應 arrays。共有19fresh：8微分、6對稱/反對稱分解、5多項式投影。

notebook-custom.json 的 cases[tag] 有 controls、arrays、expressions、details、checks。各case的array鍵可相同，需保留case作用域。數值曲線和畫圖網格皆在保存資料中。

## 數學核對重點

- 原多項式 p1=x²−3x+2、p2=3x²−5x、p3=2x−3，3p1−p2+2p3=0。係數矩陣RREF第三欄為(-3/2,1/2,0)。
- 指數獨立的取值矩陣 [[1,1,1],[1,2,3],[1,4,9]] 行列式2。
- 轉置固定逐列攤平；矩形反向是K(n,m)，方陣才有同一K平方I。
- D(P2)=[[0,1,0],[0,0,2],[0,0,0]]；階乘基底(1,x,x²/2)的非零上方元素變成1。
- exp(ax)cos(bx)、exp(ax)sin(bx)的微分矩陣[[a,b],[-b,a]]，b非零；原a=b=1。原反導exp(x)sin(x)→exp(x)(sinx−cosx)/2。
- 對稱/反對稱分解：(A±Aᵀ)/2；Frobenius正交。原A=[[1,2],[3,4]]的長度平方30=59/2+1/2。
- p39採樣是整數−10至10，共21點。P20滿欄秩，P21有核。sin(pi*x)在21點都為0。
- [-1,1] Gram [[2,0,2/3],[0,2/3,0],[2/3,0,2/5]]；21點Gram [[21,0,770],[0,770,0],[770,0,50666]]。
- GS原例1,x,x²−1/3，長度平方2,2/3,8/45；兩套區間做到5次。
- x³→3x/5；x⁴→6x²/7−3/35；|x|→3/16+15x²/16，誤差1/96。
- 實Fourier常數項內積平方2pi，其他sin/cos為pi。訊號1+3cosx−4sinx+2cos2x−sin3x，長度平方32pi。
- 幅相固定Acos(nt)+Bsin(nt)=Rcos(nt−phi)，phi=atan2(B,A)。來源投影片有交換，6551–6611秒口述當場更正。
- 方波最高奇數m的第一峰在pi/(m+1)，overshoot以跳躍高度2為分母。
- 三角波為|t|在[-pi,pi]週期延拓，DC=pi/2、a_n=2*((−1)^n−1)/(pi*n²)。
- DFT實係數：rfft/N，內部cos=2real、sin=−2imag；DC及偶數N的Nyquist不乘2。
- 8點sin t與−sin7t取值相同。
- 函數積分內積採C[-1,1]；L2以幾乎處處相等的等價類理解。Fourier無窮展開以均方極限描述。

## Notebook 參數格

cell1 SEED；cell3整套執行。cell5矩陣線性組合、7任意可逆基底、9多次微分（含0和超次數）、11定義域陪域、13速率可重複的指數組、15指數三角（b=0拒絕）、17矩形轉置、19對稱分解、21正定內積、23採樣節點/次數/正權重、25GS次數0..8與區間、27多項式投影、29abs/exp投影、31Fourier有限組合（可空頻率）、33四象限與零幅相、35三種波形最高頻率0..201、37Gibbs正頻率、39奇/偶採樣數DFT、41alias、43題號1..19、45最佳誤差擾動方向。

請用獨立算法核對保存資料與實際改參數執行；不必重跑已知失敗的完整來源流程。

## 原始來源

46頁PDF/PPT及13非空notes、834候選/28接觸表、33採用原幀已讀。ASR130cue已全部讀，原c0202965f9b04dcda3308717a6b9b916 actual0。
官方原單聲道音軌約47–91分鐘近乎靜音；精確範圍見BASE-audio-coverage.json。此段依原影片視覺、官方PDF/PPT/notes完整承接，未補造口述。
原課第6章Vector Spaces對應雪花封面；水滴封面交換第6、7章（114–199秒）。
舊課表的reference鏈已完整讀，指向Tomáš Bořil Fourier Series3D；原作者說明其展示DFT/FFT。來源與native閱讀記錄見BASE-author-source-reading.json。

## 完整作者交接

- 狀態：author_handoff_ready。
- 正式 draft：sources/notes/20261116-fiftyseventh-beyond-vectors2016-lesson.json；87節（81主節＋6練習節）、64圖（33原幀＋31計算圖）。
- 正文四份：sources/notes/20261116-fiftyseventh-beyond-vectors2016-part1.json 至 -part4.json。
- 36全解：sources/notes/20261116-fiftyseventh-beyond-vectors2016-practice.json；已統一 question／answer 欄位。
- 24選擇題：sources/notes/20261116-fiftyseventh-beyond-vectors2016-mc.json；正解位置分布6／6／6／6。
- 原稿：.qa/20261116-fiftyseventh-beyond-vectors2016-author-part1.json 至 -author-part4.json；-author-practice1.json、-author-practice2.json、-author-mc.json。
- 全解精算：experiments/beyond_vectors2016_practice.py；結果 experiments/output/beyond-vectors-2016/main/practice-calculations.json；50組精確比較、138個純量全數通過，原process 66610db68218432e83d95955082a5d88 actual exit 0。
- Notebook：notebooks/beyond-vectors-2016.ipynb；47格／23執行程式格／21PNG。全部21張輸出已native看完。
- 圖片清單：sources/notes/20261116-fiftyseventh-beyond-vectors2016-selected-assets.json；全部64張作者已native看完。
- QA：sources/notes/20261116-fiftyseventh-beyond-vectors2016-author-qa.json；1158式（186 display）KaTeX成功、64圖檔與44個本地連結有效、沒有Notebook錯誤。原process 58087dacd49a44a7a78965a6c3a3ee07 actual exit 0。
- 組裝：.qa/20261116-fiftyseventh-beyond-vectors2016-assemble.py，原process e3e7d51836794bc09ee295c26755af90 actual exit 0。
- Handoff：sources/notes/20261116-fiftyseventh-beyond-vectors2016-handoff.json，保存所有來源、計算、作圖、Notebook的原process實際結束證據。
- 原片46:58–1:31:27近無聲；speech coverage維持partial。全130段可得ASR已讀，其餘內容以原幀、46頁PDF/PPT與13個非空備註完成。
- Root已逐式讀完81主節，提出的零向量證明巢狀math已改好。獨立peer可直接開始完整數值、變參數執行、圖說與60題互審。
