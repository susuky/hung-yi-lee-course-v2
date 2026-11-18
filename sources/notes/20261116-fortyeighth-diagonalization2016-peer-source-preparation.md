# 對角化2016：來源閱讀與作者交接

結果：來源準備通過。課表 la2016-spring-t01-r020，2016/04/28，影片 legacy-la2016-spring-t01-r020-1，講義 ID diagonalization-2016。

## 已讀來源

- 官方 PDF 20頁與 PPTX 20頁全文、全部5則備註；第4、8、11、16頁為實質內容，第17頁是數字備註。
- 原片2419.52秒，1024×768，19章；79段本地ASR從0到2419.52秒全文已讀。
- 每8秒抽取的304張候選幀、11張接觸表已完整檢視。
- 原尺寸PDF已讀第3、5、6、9、10、11、12、13、14、15、16、17、18頁。
- 原尺寸原幀已讀168、464、680、840、984、1168、1256、1464、1704、2056、2144、2248、2368秒。
- 87組SymPy精確計算通過，報告：20261116-fortyeighth-diagonalization2016-peer-source-calculations.json。

## 直接沿用的檔案

PDF：sources/pdf/la2016-diagonalization-v2.pdf  
PPTX：sources/pptx/la2016-diagonalization-v2.pptx  
全文：sources/text/la2016-diagonalization-v2.json 與 la2016-diagonalization-v2-pptx.json  
原片：sources/video/legacy-la2016-spring-t01-r020-1.mp4  
ASR：sources/transcripts/legacy-la2016-spring-t01-r020-1.local-asr-medium.json  
候選幀：sources/frames/diagonalization2016/legacy-la2016-spring-t01-r020-1/t{毫秒，至少6位}.png  
接觸表：sources/notes/20261116-fortyeighth-diagonalization2016-contacts/contact-01.jpg 至 contact-11.jpg

既有 diagonalization 講義使用2021年的兩支影片及la2021來源。本次2016影片與來源ID未出現在既有正式講義或production紀錄。

## 內容主線

先從 P 的各欄解釋 AP=PD，再把「湊齊n個獨立特徵向量」接到可逆P。D的次序要與P的欄位配對。相同特徵空間可換另一組基底，P與D的表示因此有選擇空間。

原片的非零冪零矩陣 N=[[0,1],[0,0]] 是第一個反例。由 N²=0 推到 D²=0，再利用D是對角矩陣得D=0，最後與N非零矛盾。這是原課例子。

不同特徵值的獨立性證明，要先選「第一個相依的前綴」。原片1045.23秒有說前面向量獨立；正文要交代為何可以這樣選。各特徵空間的整組基底合併時，補上完整證明：把零關係按特徵值分組，逐一作用其他 (A−λI) 因子的乘積，隔離每一組，再用組內基底的獨立性。

完整判準是：特徵多項式在所選數域分解成一次因子，且每個根的幾何重數等於代數重數。用 sum g ≤ sum m ≤ n 說明。沿用 det(A−tI) 慣例時，完整因式分解保留 (-1)^n。原尺寸畫面顯示 g≤m；ASR多處漏掉等號或弄錯下標，據畫面寫正確式子。

## 三階原例

M=[[-1,0,0],[0,1,2],[0,2,1]]。  
P=[[0,1,0],[1,0,1],[1,0,-1]]，D=diag(3,-1,-1)，det(P)=2。  
P逆=[[0,1/2,1/2],[1,0,0],[0,1/2,-1/2]]。  
MP=PD與PDP逆=M均已精確核對。可從特徵基底的座標走完作用前後，再換欄序、縮放或混合重根空間內的基底。

## Study／FB 原例

採欄機率，列表示To、欄表示From：

T=[[17/20,3/100],[3/20,97/100]]。  
λ=41/50、1；Q=[[-1,1],[1,5]]，Q逆=[[-5/6,1/6],[1/6,1/6]]。  
r=(41/50)^m 時，T^m=(1/6)[[1+5r,1-r],[5-5r,5+r]]。

由讀書開始，第二步是(727/1000,273/1000)。一般起點若讀書機率為s，第m步讀書機率是1/6+(s−1/6)(41/50)^m。長期比例是(1/6,5/6)。起點是機率向量時總和為1；一般向量保留原總量。

由全讀書起步，總變差距離是(5/6)(41/50)^m，首次小於0.01為m=23。第22步約0.0105858，第23步約0.00868035。可讓讀者自己改起始比例、步數與跳轉率，對照直接連乘與對角化結果。

## 第16頁備註的補充例

PPT連到David E. Speyer於2011/01/13在MathOverflow給出的矩陣：

Tdef=(1/12)[[5,5,2],[3,3,6],[4,4,4]]。

它是正的雙隨機矩陣，特徵多項式 t²(1−t)，λ=0的幾何重數1、代數重數2，所以無法對角化；直接平方卻得到全元素1/3的矩陣。令Π=ones/3、N=Tdef−Π，可以算出N²=0且ΠN=NΠ=0，因此第二步以後固定為Π。保留原作者出處，再展示本講義的精確計算。

原始回答：https://mathoverflow.net/questions/51887/non-diagonalizable-doubly-stochastic-matrices

## 官方功課

官方problem.pdf第6頁，§5.3：19、49、51、55、61、75、85、86、88、89；各節所有True–False題。課本是Spence、Insel、Friedberg，Elementary Linear Algebra: A Matrix Approach，第2版，2008。

PDF最後的Homework頁沒有題目；影片最後一章是學術演講公告。題號以上述官方題目表為準。

課表：https://speech.ee.ntu.edu.tw/~hylee/la/2016-spring.php  
PDF：https://speech.ee.ntu.edu.tw/~tlkagk/courses/LA_2016/Lecture/diagonalization%20(v2).pdf  
題目表：https://speech.ee.ntu.edu.tw/~tlkagk/courses/LA_2016/Lecture/problem.pdf

待做：正文、計算圖、已執行Notebook、練習詳解、互審、正式整合與瀏覽器驗收。
