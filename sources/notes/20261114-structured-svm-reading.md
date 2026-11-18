# Structured SVM 完整來源閱讀
日期：2026-11-14。作者：root。lesson：structured-svm-2016。

## 已讀來源
- 原片 sources/video/YjvGVVrCrhQ.mp4：960×720，7904.304762秒，240915886 bytes。
- 完整 ASR sources/transcripts/YjvGVVrCrhQ.asr.json：medium CUDA float16，batch8，271段；0.85–7896.27秒全部讀完，分1–40、41–80、81–120、121–160、161–200、201–240、241–271讀取。末段是課堂結語。
- 官方PDF sources/pdf/ml2016-structured-svm.pdf：74頁全文已讀，sources/text/ml2016-structured-svm.json；分1–25、26–50、51–74讀取。頁面已渲染 assets/slides/ml2016-structured-svm/page-NNN.webp。
- 官方2016課表第25列 ml2016-fall-t01-r025，material_id ml2016-structured-svm。課表日期2016/12/12，YouTube上架2016/12/10；錄音開頭公告11月作業、片尾提及2015論文。正文按官方課表年份編排，不把上架日當授課日。

## 內容位置與需要精確處理的地方
- 0:00–1:26作業公告，1:26起structured framework；6:13起linear joint features；8:02起inference與其task dependence。
- 14:40起可分與perceptron；19:50起更新數證明。單位分隔向量定義δ，w·d≤0包含平手；34:54–35:24老師明確補充cos只得到lower bound，實際角度可震盪。所有特徵×2讓R、δ同倍，(R/δ)²不變。
- 38:17起nonseparable、40:11起max score minus gold score；44:07起分段線性／梯度。補一個w=0使未加margin的loss為0但平手預測錯誤的手算。
- 50:39起不同程度的錯誤；54:59起1−IoU。ASR第116段的低overlap描述語句矛盾，以官方第31頁公式及原幀核對，交集少時Δ接近1。
- 56:02 margin-rescaling；1:00:04新loss-augmented oracle；1:02:32起error upper bound，第34–36頁。slack rescaling包含1，兩個oracle可能挑到不同候選。
- 1:11:39 regularization；第39頁更新未展開λ與抽樣N。講義固定J=.5||w||²+(C/N)Σℓ，uniform SGD使用w+Cg；與投影片λΣℓ對照C=Nλ。
- 1:14:04 max→slack約束；1:16:09–1:18:12等價需目標函數壓低slack；1:21:27 gold constraint導出ξ≥0。
- 1:29:30起QP／cutting plane；第50–58頁。最違反以raw violation Δ−ξ−w·d定義，非除以法向量長度的幾何距離。
- 1:47:20起兩筆資料的working-set例子；1:47:49老師補充ξ≥0從空working set開始也要保留。
- 1:54:47起學生問答與threshold：超過ε才加入。完整oracle且每筆max violation≤ε時，可把每筆slack加ε得到full feasible點；平均loss慣例的objective上界差≤Cε。
- 1:58:32起multi-class block features；2:03:32 cost-sensitive Δ；2:04:58 binary。若由兩組w1,w2改成u=w1−w2，最小正則項為||u||²/4；本文會解釋常數與C的換算。
- 2:07:25起固定DNN features→joint training→nonlinear scorer。保留結構hinge，參數共同學習後以梯度實作；固定φ時的convex QP條件明寫。

## 製作中
72個語意定位候選原幀正在由既有extract_keyframes抽出。尚未完成原尺寸視覺檢視、實驗、正文、互審與UI；source_read可complete，整片status仍in_progress。


## 原尺寸關鍵幀核對補充

82張語意候選已抽取；57張原尺寸逐張查看，選用56張（排除6225秒的換頁空白，改用6200秒完整違反量推導）。

6830秒的六個分數0.97、1.25、−0.99、1.55、1.01、−1.10都屬於第一張訓練圖x1的六個候選；最大值1.55才是這一輪新增的x1候選。左右兩欄不是兩筆不同訓練資料。x2只在底部列argmax式，右上working set顯示其新增框。

14個Notebook程式格逐格實跑完成，沒有error；兩張實算圖均已開啟查看。
