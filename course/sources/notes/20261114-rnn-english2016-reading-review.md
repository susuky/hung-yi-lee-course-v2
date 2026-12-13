# 英文 RNN Part I：來源閱讀與補充講義

- 來源：https://www.youtube.com/watch?v=Jjy6ER0bHv8
- 標題：ML Lecture 21-1: Recurrent Neural Network (Part I) English version
- metadata 上傳日期：2021-02-17
- 教學內容對應 ML 2016 RNN (v2) 投影片前31頁。
- 補充稿：sources/notes/20261114-rnn-english2016-additions.json
- 狀態：8節、28題、19張原片幀與已執行 Notebook 已完成，接獨立互審及主代理整合。

## 完整來源

創作者字幕 sources/transcripts/Jjy6ER0bHv8.en-US.json，679段（index 0–678），00:00.256–46:22.463，已分0–229、230–459、460–678三段全部閱讀。VTT保留在同目錄。原片 sources/video/Jjy6ER0bHv8.mp4 已取得。

官方 PDF：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/RNN%20(v2).pdf
既有檔 sources/pdf/ml2020-rnn-v2.pdf，文字 sources/text/ml2020-rnn-v2.json。本次逐頁核對第1–31頁；後面的 Part II 已由原正式講義引用。本次補充以英文 Part I 為範圍。

## 內容取捨

原正式 rnn 已有13節，含RNN三步例、LSTM手工例、BPTT、CTC、seq2seq與structured output。本次補充8節，分別算開：

1. 時間展開時的共用權重與中間狀態，24參數和3／30步比較。
2. 同一序列切段、獨立句子重設，以及padding造成的狀態改變。
3. Elman回傳h與Jordan回傳y的數值差異。
4. 反向狀態對齊位置，改未來輸入後中間表示如何改變。
5. 連續gate、獨立i／f，以及固定forget gate的留存比例。
6. 官方九步加總例，用實際sigmoid計算微小寫入與流失。
7. 二維c／h逐元素計算、跨時間兩條路與peephole。
8. SimpleRNN／GRU／LSTM在相同d、H、bias規則下的參數數量。

## 來源校正

- 2054秒附近字幕把清除指令寫成310；原片2085秒及PDF25顯示 [3,−1,0]。正文保留負號。
- 2747.9秒口述GRU「少三分之一參數」。按同d、H、每組一個bias，GRU有三組轉換、LSTM四組，減少比例是25%；LSTM比GRU多三分之一則是反向比較。正文把分母算出來。
- 1249–1268秒口語把SimpleRNN說成每步清掉記憶。正文依遞迴式說明新狀態由舊狀態與新輸入重算，並用跨步例子呈現歷史如何延續。
- 860秒附近的Jordan性能說法依原課歸屬；補充用回傳值與維度解釋，沒有把「較好」寫成通用排名。
- 課堂手工LSTM採線性候選與讀出；常見tanh版在相鄰正文說清楚，數值不混用。
- upload year取metadata的2021；課程投影片歸於2016。

## 原片幀驗收

sources/frames/Jjy6ER0bHv8.json 有29張候選，全部以960×720原尺寸逐張查看。

採用19張：
480、525、585、720、815、855、985、1440、1568、1685、1795、1958、2000、2050、2085、2230、2548、2618、2645秒。

其餘10張：
70（slot filling導入與原稿重複）、200（輸入編碼與本次新增主題不重疊）、280（Taipei例已在原稿）、380（基本記憶圖重複）、1155（三gate導入重複）、1528（與1440同一更新式）、1920（寫入3但讀出動畫未完成，採1958）、2288（與2230相同）、2398（四組向量動畫僅完成兩組）、2738（結尾meme，教學資訊由正文參數表提供）。

圖旁保留繁中alt、因果圖說與原片秒數。圖像連結指向原尺寸資產，圖說另附時間連結。

## 可重跑計算

- experiments/20261114-rnn-english2016.py
- notebooks/20261114-rnn-english2016.ipynb
- experiments/output/20261114-rnn-english2016/results.json

Notebook共9個code cells，用Python標準庫在同一namespace順序執行，實際stdout已存入各cell。2026-11-14執行exit 0，全9格完成。

已讀全部執行輸出：
- 單層24參數，新增2維層後34。
- h從[16,16]接兩個零輸入會成[32,32]、[64,64]；有效步mask維持[16,16]。
- 雙向[1,2,3]中間表示[2.5,3.5]；最後改9後是[2.5,6.5]。
- 九步實際sigmoid第一次讀出6.999500632，最後讀出5.999773011，最大c差異0.000499368。
- 二維c=[2.2,−0.4]，h≈[0.097574313,−0.341954066]。
- d10/H20/單bias：SimpleRNN620、GRU1860、LSTM2480。

## Modern Web Guidance

本次在寫HTML前，執行 search「accessible responsive images」，retrieve html、responsive-table，完整讀取555行指南。
- html：「specify width and height on all img tags」規則用於19張圖，全部保留960×720與loading=lazy。
- responsive-table：「Add a tabindex="0" attribute to the container」用於數值表，配合region、aria-label及th scope。
- 沿用既有table-scroll，不新增CSS或互動元件。公式採短行；瀏覽器寬度驗收交由主代理合併後處理。

## 獨立互審結案

foundations_2016 已逐張核對19張採用原幀，讀完8節28題與Python/results，重跑9個Notebook cells。依審稿意見，把tanh修改指示寫到manual_lstm中實際的number與o * state兩處。審查通過，紀錄見 sources/notes/20261114-rnn-english2016-peer-foundations.md。既有KaTeX helper驗證6個新增公式，0錯誤；圖片屬性、10表格、全部本機連結、答案索引與插入順序通過。正式頁面驗收由主代理接續。
