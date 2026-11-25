# SeqRQ-AE：兩套可以直接改的計算

打開 seqrq-default.ipynb 或 seqrq-custom.ipynb，執行全部儲存格。程式、輸入與公式對應都在 Notebook 裡；改完前面的 CONFIG 後，後面的數表和三張圖會重新計算。

default 以 A B 作為辨識目標，聯合訓練跑 24 輪；custom 在 CTC 題改成 A A，聯合訓練則換一組聲學資料、權重和初值，跑 28 輪。重複音素需要 blank 分隔，兩本放在一起看很容易看出差別。

## 每題在算什麼

| 題組 | 從哪裡改輸入 | 會得到什麼 |
| --- | --- | --- |
| Q01 | hidden、codebook、hop_ms、window_ms | 所有距離、精確同距、最近碼、run 平均、輸出段數與時間尺度 |
| Q02 | hidden、codebook、target | 未平方距離的 softmax、全部有效 CTC 路徑、α／β、後驗與 H／E 梯度 |
| Q03 | parameters、unpaired_frames、queries、temperature、position_scale、learning_rate | 22 參數的小型 attention 重建模型，一次完整 ST 更新 |
| Q04 | 同上，另加 paired_frames、paired_target、兩個 λ、updates | 三條路徑的分項梯度、全部 24／28 輪參數與 loss |
| Q05 | probabilities、beam_sizes | 每條路徑、每個序列的精確機率，以及 prefix beam 每輪剪枝 |
| Q06 | 參考／預測音素、PER／MOS 表、人工錯誤計數、時長 | 編輯距離 DP、完整對齊、指標差值、區間端點與時長比 |

NumPy、Matplotlib 與 IPython 是這兩本使用的套件。每本有 10 個程式儲存格、3 張實際輸出的圖。完整未四捨五入結果會寫到 notebook-output/seqrq-default 或 notebook-output/seqrq-custom。

## 22 個參數怎麼排

CONFIG 裡 Q03、Q04 的 parameters 是一個長度 22 的向量。矩陣依 row-major 排列。

| 範圍（0 起算） | 參數 | 大小 |
| --- | --- | --- |
| 0–3 | encoder A | 2×2 |
| 4–5 | encoder bias | 2 |
| 6–11 | 碼本 E，順序 blank／A／B | 3×2 |
| 12–15 | query W | 2×2 |
| 16–19 | decoder D | 2×2 |
| 20–21 | decoder bias | 2 |

輸入向量以列儲存；column 方程為 h=A x+b_A。decoder 的 query 輸入 R 和位置偏移固定，只有 W 會更新。固定位置加入 key，context 仍加權原本的碼向量。每條重建路徑的 MSE 對該路徑全部輸出座標平均。

一次 SGD 更新採「參數新值＝舊值−學習率×總梯度」。總梯度等於重建梯度＋λ₁×CTC 梯度＋λ₂×TTS 梯度，每一輪都重新前向計算。

## 對照論文時，留意這幾個計算選擇

原典 Eq. (4) 的機率使用負歐氏距離，沒有把 norm 再平方。Q01 用距離平方比較 argmin；Q02／Q04 在算機率時取回平方根。

Eq. (3) 的 straight-through 是 h+e−sg(h)，所以 encoder 與所選碼本都收到梯度。run 平均讓每幀拿到 g/n，而共享碼本把同一段各幀的貢獻加回 g。

CTC 先合併連續重複標籤，再移除 blank。Q02 的 beta 從下一幀開始算；末幀最後兩個合法終止狀態設為 1。完整方程、邊界與索引約定都在 [seqrq-equations.md](seqrq-equations.md)。

Q03／Q04 是二維教學模型，用來攤開原片的共享表示與梯度計算；原實驗的網路使用七層卷積、兩層 LSTM、Tacotron 2、CBHG 與 Griffin–Lim。Q06 預設實驗表取自原典，custom 的表格是明列的改參數練習。

## 三張圖的讀法

量化圖連接每個 h 與選中的碼。最後一幀的 A、B 距離相同，兩本都按最小索引選 A。

CTC 圖左是逐幀 p，右是給定整句目標後的 γ。custom 目標為 A A，中間幀的 blank 後驗特別高，因為它要把兩個 A 隔開。

訓練圖列出每一輪的總 loss、三個加權分項、目標序列機率，以及更新前後的 attention。這張教學 attention 熱圖的橫軸是 code segment，縱軸是 output frame，座標名稱都印在圖上。原論文 Figure 3 的橫軸則是 decoder output step，縱軸是 decoder input position。

## 來源與音檔

- [原影片：Tao Tu 的 ICASSP 2020 報告](https://www.youtube.com/watch?v=cnZdfLSqwiE)
- [原典 arXiv v2](https://arxiv.org/pdf/1910.12729v2)
- [離線原典 PDF](../../../sources/papers/20261123-unpaired-codeswitch-full-seqrq-icassp-v2.pdf)
- [官方展示頁](https://ttaoretw.github.io/SeqRQ-AE/demo.html)
- [四十段官方音檔的離線展示](../../../sources/web/20261123-unpaired-codeswitch-full-seqrq-demo-local.html)

官方展示頁的原始實驗區與高音質區各自列了設定。高音質區增加標點碼、改每步輸出幀數並使用 WaveNet；它的 loss 名稱與 λ₂ 註記和原論文 Eq. (7) 有差異，正文保留兩處描述方便對照。
