# Cascaded PIT：六組可改參數計算的精確定義

輸入位於 cascaded_pit/inputs-{default,custom}.json，輸出為同目錄的
results-{default,custom}.json。所有索引從 0 開始。
主來源是 Yang et al., arXiv:1910.12706v1，第 1–4 頁。
P01–P05 是把原文概念展開的教學資料；P06 使用原文表格與原圖標示值。

## P01：完整列舉配對與 MSE 梯度

每例有 N 位來源、F 個時間座標。predicted[k,f] 是輸出通道 k，
sources[j,f] 是來源 j。每一個排列 π 的意思是：通道 k 對來源 π[k]。

- 成本矩陣 C[k,j] = sum_f (y[k,f]-s[j,f])² / F。
- 配對 loss Lπ = sum_k C[k,π[k]] / N。
- 每個配對都列出完整梯度 dLπ/dy[k,f] = 2(y[k,f]-s[π[k],f])/(N F)。
- 教學例以 (round(Lπ,12), π 的字典順序) 選擇最小值。
  原始 loss 與梯度保持未四捨五入值；排序時才用這個明訂的鍵。
- 把輸出通道倒序再完整列舉一次，最小 loss 保持相同，配對跟著改。
- T 筆各含 N 個來源的資料，有 (N!)^T 個完整配對配置。
  計算 PIT 時仍可逐筆找 N! 個候選。

default 的兩來源／三來源例各有 2／6 個排列，custom 更換預測向量。

## P02：原文 Eq.1 的投影形式、SDR improvement 與梯度

輸入的每條訊號均已是零平均值；程式直接使用這些座標，未再減去平均。
對每個來源 s 與預測 y，定義

~~~
a = s·y, E = s·s, H = y·y, D = E H - a²
q = a/E
target = q s
residual = y - q s
ratio = a²/D = ||target||²/||residual||²
score = 10 log10(ratio)
~~~

這就是原文標成 SDR 的 Eq.1。這組輸入皆有 E>0、a≠0、D>0。
完整輸出列出四種通道／來源配對、全部向量與能量。
配對以平均 score 最大為準，同分規則為
(-round(mean_score,12), permutation)。

對選中配對的單一分數：

~~~
d score/dy = 10/ln(10) × [2s/a - (2E y - 2a s)/D]
~~~

loss 是負的兩個配對分數平均，所以各通道梯度是 -g_score/N。
混合訊號 x = sum_j s_j，每一來源分別以 x 算基準。
通道 k 的 improvement 為 score(sπ[k],yk)-score(sπ[k],x)；
最後平均兩通道的 improvement。
以正、負兩個非零常數乘上預測，再算所有投影數量與梯度，
檢查比例不變；負比例的梯度也會跟著反向縮放。

P06 保留原表的 SI-SNRi 與 SDRi 兩欄，沒有合併名稱。

## P03：能量排序與有配對限制的聚類

能量例已提供每格是否保留的 active_masks，1 是有效格。
先平方訊號，再只將有效格相加，除以有效格數。
平均有效能量較大者分給通道 0；能量同分按來源索引。
這組明訂的有效格展示原文「移除靜音後算平均能量」的操作。

聚類例每一混合句都有兩個二維 embedding，須分到不同群。
距離明訂為平方歐氏距離：

~~~
d[j,k] = ||embedding[j]-centroid[k]||²
A = d[0,0]+d[1,1]
B = d[0,1]+d[1,0]
~~~

若 round(A,12) < round(B,12)，群 0／1 分別接來源 0／1；
其餘情況接來源 1／0。原文用嚴格小於、otherwise 交換，
這個教學規則保留同分時交換的選擇，並把數值相等鍵明列。
每輪先讓全部句子配好，再取各群成員平均值更新 centroid。
若配對與上一輪相同，記錄該輪後結束；最多用輸入指定的輪數。

每輪輸出所有距離、兩個成本、兩群完整成員、新舊 centroid，
以及更新 centroid 前／後的 SSE。另列無限制的最近群分配，
方便看出同一混合句的兩個 embedding 若都接近群 0，限制如何介入。

## P04：兩種標籤統計與最小值函數的轉折

labels_by_epoch[e,i] 是第 e 輪第 i 筆配對，0=原順序，1=交換。

- adjacent switches：逐筆比較本輪與上一輪，差異數除以句子數。
  第一輪沒有前一輪，輸出 null。
- reference differences：逐筆比較本輪與指定的固定參考輪。
- 另列全部 epoch 對 epoch 的 Hamming 差異矩陣。

轉折小例令預測為 [t,-t]、兩個來源標量為 [1,-1]。
MSE 取兩通道平均：

~~~
Lidentity=(t-1)², dLidentity/dt=2(t-1)
Lswapped =(t+1)², dLswapped/dt =2(t+1)
LPIT=min(Lidentity,Lswapped)
~~~

相等時按 P01 字典順序選 identity。t=0 列出的 -2 是選中分支的梯度；
左右導數分別為 +2／-2，因此最小值函數在該點沒有普通導數。
其他列的 gradient 是其所在地區選中分支的真正導數。

## P05：完整 18 參數三階段訓練

四筆資料每筆有兩個來源、每個來源兩個座標。輸入是來源逐格相加：
X[i,:] = sources[i,0,:] + sources[i,1,:]。

全部是橫列資料：

~~~
A = X W1 + b1       W1:2×2, b1:2
H = tanh(A)         H:4×2
Z = H W2 + b2       W2:2×4, b2:4
Y = reshape Z to 4×2×2
~~~

總參數 4+2+8+4=18。對每筆列出兩個 MSE 候選，選擇規則同 P01。
設定固定配對時，訓練用固定配對，同時另外記錄當前動態 PIT 最小值。
令 Sπ 是依訓練配對排好的全部來源：

~~~
J = sum((Y-Sπ)²)/16
gY = 2(Y-Sπ)/16
gZ = reshape(gY,4×4)
gW2 = Hᵀ gZ
gb2 = sum_rows(gZ)
gH = gZ W2ᵀ
gA = gH * (1-H²)
gW1 = Xᵀ gA
gb1 = sum_rows(gA)
gX = gA W1ᵀ
~~~

每次全批次普通 GD：parameter_new = parameter - learning_rate*gradient。
每一步完整保留更新前後全部數量、四筆對共享參數的梯度貢獻、
18 個梯度、18 個更新後參數，以及當前選中配對。
求梯度時保持該步選中的配對；這就是分段目標的梯度。

階段與基準流程：

1. stage1：由 initial_A 開始做 PIT。第 label_snapshot_step 次更新後，
   再用當前模型走一次所有資料，保存 argmin 配對。
2. stage2：明確重設為 initial_B；只用保存的配對訓練。
3. stage3：接續 stage2 的全部最終參數，恢復 PIT。
4. continuous-PIT：由同一份 initial_A 開始，跑三階段加總的更新數，
   全程使用 PIT。它與三階段有相同的總更新預算。

default 各階段 4/4/4 步、在 stage1 第 2 步後保存標籤，η=.25。
custom 各階段 3/5/3 步、第 1 步後保存標籤，η=.4，
另外改 initial_B 的 W1/b2。

這四筆 MSE 訓練資料的連續 PIT loss 較低；兩個設定都保留實際結果。
讀原論文的 WSJ0-2mix 結果時，使用 P06 的 SDRi 表格與訓練設定。

## P06：完整原表與明確的差值

Table 1 八列保留 valid SDRi、test SDRi、與第三階段最終配對的不同百分比。
default 以原 PIT 列作差，custom 改以 L=80 固定配對列作差。
Table 2 六列保留參數百萬數、SI-SNRi、SDRi、Prob-PIT 星號，
並以最後一列分別減去其餘列的兩種分數。

Fig.2 的 11 個柱值按 L=[1,10,...,100]：
1848,692,453,395,206,100,113,62,0,63,47。
右軸 2000=10% 可反推 T=20000；輸出將這項推得的分母明寫在鍵名。
只轉錄原圖有明標數字的分數：
L=40:17.56/17.23；L=80:17.66/17.36；L=100:17.31/16.93。
未標示的曲線點保留在原圖中。

本文 Table 1 用較多位數的 17.74，Table 2 以一位小數列 17.7。
第二階段 test 對 PIT 的增加=17.36−15.82=1.54 dB，
第三階段總增加=17.74−15.82=1.92 dB，
第三階段增量=17.74−17.36=.38 dB，
第三階段 valid 總增加=17.99−16.17=1.82 dB。
