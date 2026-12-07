# AdaGrad 與 RMSprop：9 分鐘原課的可重算講義

對應李弘毅 2015/05/08「Motivation of Adagrad and RMSprop」。

## 離線閱讀

解壓縮後，開啟 lesson.html 閱讀完整圖文與 22 題解析。原課關鍵幀、公式字型、官方 PDF／PPTX 和錄影都在包內；段落中的影片連結可跳到對應秒數。

## 開始執行

1. 解壓縮，保留資料夾結構。
2. 安裝 requirements.txt 中的套件，使用 Python 3 核心開啟 notebooks/20261121-adagrad-rmsprop2015.ipynb。
3. 選 Run All，產生六組表格、六張圖與完整更新紀錄。
4. 改 PARAMS 那一格後再次 Run All。新圖與軌跡寫在 notebook-output，預設 results.json 保留原結果。

也可在解壓縮目錄執行：python assets/labs/adagrad-rmsprop2015/adagrad_rmsprop_examples.py。這會重新產生預設 results.json 與六張 PNG。

## 這六組算例接起來的事情

- 同一條正曲率拋物線：距離 = 梯度大小 / 曲率。用三個位置把正負方向也算出來。
- 兩個參數：曲率 2 與 40。梯度 6、20 對應的距離是 3、0.5；跨方向要一起看曲率。
- 梯度統計：同樣的探測距離，RMS 梯度與曲率成比例。改變探測距離後，歷史尺度也會變。
- 四次更新：梯度 4、2、−1、1；逐步列出平方狀態、分母、係數與真正位移。
- 歷史淡出：先八次梯度 20，再八次梯度 1。AdaGrad 保留平方和；RMSprop 的舊貢獻每步乘 α。
- 真正迭代：每一步從目前 w 重新算梯度，四個設定各更新 200 次，保留全部狀態與曲線。

## 預設結果

目標 L(w1,w2)=w1²+20w2²，起點 (3,0.5)。下表列出第 200 次更新後的 loss。

| 方法 | 學習率 | 最後 loss |
| --- | --- | --- |
| SGD | 0.02 | 7.290137594e−7 |
| AdaGrad | 0.2 | 0.008980580697 |
| RMSprop | 0.1 | 0.052280107015 |
| RMSprop＋衰減 | 0.1/√t | 0.012467119491 |

固定 RMSprop 在谷底兩側來回；衰減後擺幅變小，寬方向的前進也較慢。看 loss 時一起看各座標軌跡。

手算表的兩個累積初值為 0，epsilon=0。200 步實驗將 epsilon=1e−8 加在根號外；RMSprop 的 α=0.9。每一步都先更新平方狀態，再計算這一步位移。

## 檔案

lesson.html 與 lesson.json 是完整講義；實驗檔在 assets/labs/adagrad-rmsprop2015。

- notebooks/20261121-adagrad-rmsprop2015.ipynb：已執行的 30 格 Notebook，15 格程式、6 張內嵌圖。
- adagrad_rmsprop_examples.py：全部計算與繪圖，無需下載資料。
- results.json：六組輸入、中間量與四方法的完整 800 次更新。
- 01–06 PNG：由相同數值產生的圖。
- official-tricky-gradient-v2.pdf：8 頁官稿；原錄影講至第 7 頁，第 8 頁為 Thanks。
- full-transcript.json：兩段 OpenAI Audio API gpt-transcribe 原音轉錄，保留 5 秒交疊。
- source-reading.json、coverage.json、figures.json：來源閱讀與原片段落對照。
- independent-*.json：獨立內容、固定數值與完整更新覆核。
- notebook-execution.json、modified-notebook-execution.json：預設及改參數後的執行紀錄。

六組數值另以 Fraction／Decimal 80 位獨立重算；四方法 200 步的所有狀態、梯度、分母、位移和 loss 皆逐筆核對。Notebook 另實際改過曲率、起點、梯度串、α、歷史長度與步數，圖題和軸限會隨計算更新。

## 對照原始來源

[官方課表](https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLSD15.html)

[2015/05/08 官方播放器](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2015/NN%20Lecture/tricky%20gradient%20(v2).fsp/index.html)

[AdaGrad 原論文](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)：講義使用第 1–7 頁的動機、更新式與稀疏特徵背景。

[Hinton Lecture 6](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)：RMSprop 的 mini-batch 動機和平方移動平均在第 27–29 頁。

官稿第 2、4 頁把距離寫成 |x0−b/(2a)|；按同頁的谷底 −b/(2a) 代入，正確為 |x0+b/(2a)|。Notebook 與講義沿這個正確關係推導，原圖保留供對照。
