# 第二批完成文字

## README 四篇入口

| 講義 | 讀完可以跟著做什麼 | 節／題 |
|---|---|---:|
| [Structured Perceptron：把每次猜錯變成權重更新](index.html#/lesson/structured-perceptron-2016) | 跑完五次權重更新，親算可分條件、更新次數上界與特徵縮放 | 24／24 |
| [Structured SVM：把答案拉開距離，逐輪找出最難的候選](index.html#/lesson/structured-svm-2016) | 從三個候選框算 hinge 與梯度，再跑 cutting plane、序列訓練與 Viterbi | 42／44 |
| [RNN 與 LSTM：前面的資訊留在哪裡？](index.html#/lesson/rnn) | 算共享參數、雙向狀態、切段與 padding，再逐步比較 LSTM 和 GRU | 21／35 |
| [GPT-3：把範例放進輸入，模型怎麼接著做？](index.html#/lesson/gpt3-in-context-learning-supplement-2020) | 重算候選答案機率、示範歧義與 K 的選擇，追到 Image GPT 的像素接續 | 26／34 |

2016 結構化學習可照「[SVM](index.html#/lesson/support-vector-machines-2016) → [結構化預測](index.html#/lesson/structured-prediction-2016) → [Structured Perceptron](index.html#/lesson/structured-perceptron-2016) → [Structured SVM](index.html#/lesson/structured-svm-2016)」讀。從單一分類一路走到整串標籤，會沿用同一個問題：怎麼評分、怎麼找答案，猜錯時又該更新哪裡。

這兩批共新增七篇講義，補強 Attention 基礎、Attention 應用與 RNN 三篇；新增214節、265題，正文採用240張原片關鍵幀、6張官方投影片圖與11張實算圖。九份Notebook的86個程式格均已執行並保存輸出，可從各篇的跟做入口開啟。

## 2026-11-13 20:15 UTC — Structured Learning、RNN 與 GPT-3 完成

本批三篇新講義及RNN補充已完成；新增100節、130題，正文採用113張原片關鍵幀、6張官方PDF圖與6張實算圖。四份Notebook共42個code cells已實跑並保存輸出，內容互審通過。

Strict build 2026-11-13T20:12:58+00:00 exit 0、warnings=[]。全站此時為 **228 ready／0 draft，7,839節、8,657題**；309／824支影片complete、11支in_progress、504支pending。課表161 complete、329 partial、1198 pending，共1,688列；24門課、887份教材。6,455張不同原片幀＋1,425張其他圖＝7,880張不同圖／7,909次引用。全站數量包含其他對話同步完成的內容，保存於sources/notes/20261114-two-batch-published-counts.json。

### 本批內容

- Structured Perceptron：24節24題，19張原幀、4張官方PDF圖、2張實算圖，Notebook 9個code cells。五次更新、角度變化與特徵縮放使用同一組數字；原片止於證明預告，完整證明接官方投影片19–25頁。
- Structured SVM：42節44題，56張原幀、2張實算圖，Notebook 14個code cells。親算三候選框的loss-augmented inference、margin／slack rescaling與SGD；一維cutting plane由w=0走到0.5、0.8，再接序列訓練、Viterbi、多類與二類SVM及神經網路分數。
- RNN：新增8節28題與19張英文原片幀；全篇21節35題，Notebook 9個code cells。補共享參數、Elman／Jordan、雙向狀態、切段與padding、實際sigmoid閘門及LSTM／GRU參數數量。
- GPT-3：26節34題，19張原幀、2張官方PDF圖、2張實算圖，Notebook 10個code cells。完整答案機率與長度正規化會選出不同候選；新聞真假判讀、SuperGLUE dev／test、TuringAdvice 2020版本與ImageGPT色碼皆已對讀。

與上一批BERT、PLM TA、SVM、結構化預測和兩篇Attention補充合計，本次對話新增七篇、補強三篇，214節265題、240張原片幀＋6張官方PDF圖＋11張實算圖，共257張不同新增圖片；九份Notebook、86個code cells已實跑。分項統計保存在sources/notes/20261114-two-batch-delivery-counts.json，只計此兩批的獨立作者稿新增量。

四支完成來源為YjvGVVrCrhQ、HfPw40JPays、Jjy6ER0bHv8、DOG1L9lvsDY。2016r024、2016r025與2017r021三列依實際連結完成。2017r021保留原站「Linear Dimension Reduction」題名並說明實際指向Structured Learning 2；共用影片只算一支。GPT-3所屬2022r008及DLHLP2020r016列沿用原partial進度。README新增四篇入口與2016結構化學習閱讀順序。

### 閱讀介面

sources/notes/20261114-second-batch-browser-review.json保存四篇共八個桌面／手機scope。Windows browser-tools／headless Chrome實測桌面1280×900，手機用同源iframe的390×844 CSS viewport；每種尺寸163張正文圖片皆成功載入且有寬高。KaTeX錯誤、display與inline公式溢位、整頁溢位、無法聚焦的橫捲區全為0。

RNN三步推導中545px長公式已拆成兩行，350px可用寬度重新驗收通過。三篇首張圖移除lazy載入；GPT-3目錄跳轉、圖片開關、對應原片秒數與第一題答案解析已實際操作。十張截圖逐張檢視；四篇本機連結無缺檔、四本Notebook入口存在。暫時iframe導覽造成的一次測試例外與AdGuard九次外部請求封鎖均保留在QA紀錄。

本次只關閉自己的tab 1，保留另一個對話的tab 0與共用browser provider。預覽process 8ef3ca381aea406180c8de90b4695ea1仍running，供另一root驗收；輸出已讀到cursor 59095，HTTP 404／500為0。開啟講義.cmd實際以start開啟同資料夾index.html。

### 對讀紀錄

- Perceptron：sources/notes/structured-perceptron2016-20261114-reading.md、sources/notes/20261114-structured-perceptron-peer-english.md。
- Structured SVM：sources/notes/20261114-structured-svm-reading.md、sources/notes/20261114-structured-svm-peer-foundations.md。
- RNN：sources/notes/20261114-rnn-english2016-reading-review.md、sources/notes/20261114-rnn-english2016-peer-foundations.md。
- GPT-3：sources/notes/20261114-gpt3-supplement-reading-review.md、sources/notes/20261114-gpt3-peer-english.md。

沿Windows task 0d38fd0995c84251a2830debf2cb5fc6、cwd .、C:\Users\hpisj\learn_cs\李弘毅class接續。其他對話的作者稿與在製紀錄保留。未commit或push。

