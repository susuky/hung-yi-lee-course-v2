# SeqRQ-AE：六組可重算例題的完整方程

影片：`cnZdfLSqwiE`。原典：*Towards Unsupervised Speech Recognition and Synthesis with Quantized Speech Representation Learning*，arXiv:1910.12729v2，PDF 第 2–4 頁。

每組有 `default` 與 `custom` 兩套輸入。所有輸入列在同目錄 `seqrq-config-default.json`、`seqrq-config-custom.json`；完整中間量與更新列在對應的 `seqrq-results-*.json`。六組的純計算入口是 `seqrq_calculations.run_all(config)`。矩陣內的向量以列儲存；下文若寫成 column 方程，程式採其轉置後的列形式。

## Q01：最近碼本、合併與時間尺度

標籤順序固定為 `0=blank, 1=A, 2=B`。對每個輸入列 \(h_t\)，計算

\[
d_{tk}^2=\sum_j(h_{tj}-e_{kj})^2,\qquad v_t=\arg\min_k d_{tk}^2.
\]

本題以輸入 JSON 中明列的十進位值建立精確 Fraction，再計算距離平方、比較和同距判定。最短距離有多個碼時選最小索引。輸出同時列出 \(d_{tk}^2\) 與其平方根。兩套輸入的最後一幀都有 A、B 同距，均選 A。

把連續且相同的 \(v_t\) 合成一個 run；各 run 的量化向量取平均：

\[
q_s=\frac1{n_s}\sum_{t\in R_s}e_{v_t}=e_{k_s}.
\]

接著移除 blank run。`A,A,blank,A` 會得到 `A,A`；blank 的存在會隔開前後兩次 A。輸出列出每個 run 的幀索引、長度、碼、平均向量與保留狀態。

本題的分析視窗為 50 ms、hop 為 12.5 ms，因此特徵幀率為 \(1000/12.5=80\) fps。T 個未 padding 視窗的首末中心相隔 \((T-1)\times12.5\) ms，聯集覆蓋 \(50+(T-1)\times12.5\) ms。這兩個時間量分別計算。輸出長度比為保留 run 數除以 T。原論文碼本為 \(40\times64=2560\) 個純 embedding 參數。

## Q02：用未平方的距離建立 CTC 機率

原典第 3 頁 Eq. (4) 使用歐氏距離本身：

\[
d_{tk}=\sqrt{\sum_j(h_{tj}-e_{kj})^2},\qquad
p_t(k)=\frac{\exp(-d_{tk})}{\sum_r\exp(-d_{tr})}.
\]

每條路徑 \(\pi\in\{0,1,2\}^T\) 的機率為 \(\prod_t p_t(\pi_t)\)。\(B(\pi)\) 的操作順序是合併連續重複標籤，再去掉 blank。目標 y 的機率和損失為

\[
Z=P(y\mid H)=\sum_{\pi:B(\pi)=y}\prod_t p_t(\pi_t),\qquad
L_{\rm CTC}=-\log Z.
\]

default 的目標為 `A,B`、T=4，共 81 條路徑，其中 15 條有效；custom 的目標為 `A,A`、T=5，共 243 條路徑，也有 15 條有效。完整輸出保留每條有效路徑的機率與條件機率 \(P(\pi\mid y,H)\)。

### Forward / backward 的索引約定

目標展開為 \(z=(0,y_0,0,y_1,\ldots,0)\)，共有 S 個狀態。t、s 都從 0 起算。\(\alpha_{t,s}\) 包含目前第 t 幀的機率，初始化

\[
\alpha_{0,0}=p_0(0),\quad \alpha_{0,1}=p_0(y_0),
\]

其餘初值為 0。合法前驅為 s 本身、s−1，以及在 \(z_s\ne0\) 且 \(z_s\ne z_{s-2}\) 時的 s−2，超出範圍項省略：

\[
\alpha_{t,s}=p_t(z_s)\sum_{u\in\operatorname{pred}(s)}\alpha_{t-1,u}.
\]

\(Z=\alpha_{T-1,S-1}+\alpha_{T-1,S-2}\)。\(\beta_{t,s}\) 從下一幀開始計算，所以末幀的兩個終止狀態設成 1，其餘為 0。反向遞推為

\[
\beta_{t,s}=\sum_{u\in\operatorname{succ}(s)}p_{t+1}(z_u)\beta_{t+1,u}.
\]

succ 與上述合法前驅對應，最多為 s、s+1、s+2。狀態與標籤後驗機率為

\[
\xi_{t,s}=\frac{\alpha_{t,s}\beta_{t,s}}Z,\qquad
\gamma_{t,k}=\sum_{s:z_s=k}\xi_{t,s}.
\]

每一幀的 \(\sum_k\gamma_{t,k}=1\)。令 logits \(a_{tk}=-d_{tk}\)，可得

\[
\frac{\partial L}{\partial a_{tk}}=p_t(k)-\gamma_{t,k},\qquad
\frac{\partial L}{\partial d_{tk}}=\gamma_{t,k}-p_t(k).
\]

兩套輸入的所有距離均大於 0。鏈式法則給出

\[
g_{tk}=(\gamma_{t,k}-p_t(k))\frac{h_t-e_k}{d_{tk}},\quad
\frac{\partial L}{\partial h_t}=\sum_k g_{tk},\quad
\frac{\partial L}{\partial e_k}=-\sum_t g_{tk}.
\]

## Q03：一個 run 裡，每幀收到多少重建梯度

用 22 個可訓練純量做一個完整的小模型。encoder 為 \(h_t=A x_t+b_A\)。A、query matrix W、decoder matrix D 都是 2×2，\(b_A,b_D\) 各有 2 個元素，碼本 E 有 3×2 個元素。

參數向量順序為 A 的 row-major 4 個元素、\(b_A\) 的 2 個、E 的 row-major 6 個、W 的 row-major 4 個、D 的 row-major 4 個、\(b_D\) 的 2 個。實際標籤完整列在 `parameter_labels`。

### 論文 Eq. (3) 的 straight-through

\[
\bar h_t=h_t+e_{v_t}-\operatorname{sg}(h_t).
\]

前向值等於所選的 \(e_{v_t}\)；反向時 \(\partial\bar h_t/\partial h_t=I\)，對所選碼本也有 \(\partial\bar h_t/\partial e_{v_t}=I\)。每個 run 的平均為 \(q_s=n_s^{-1}\sum_{t\in R_s}\bar h_t\)，所以若 decoder 傳回 \(g_s=\partial L/\partial q_s\)，該 run 每一幀的 encoder 梯度是 \(g_s/n_s\)，共享碼本總共收到 \(g_s\)。相同碼出現在不同 run 時再把各 run 貢獻相加。blank run 不送入 decoder。

### 題目使用的兩維 attention decoder

這個可手算模型把原論文的 seq2seq decoder 縮成 attention 加線性輸出；原實驗使用 Tacotron 2、CBHG 和 Griffin–Lim。題目保留「短碼序列生成較長的聲學序列」與共享參數的計算關係。

每個輸出位置有固定 query 輸入 \(r_t=(1,\tau_t)\)。設輸入碼序列有 S 個向量，固定位置偏移為

\[
o_s=(\rho[-1+2s/(S-1)],0)\quad(S>1),\qquad o_0=(0,0)\quad(S=1).
\]

\(\rho\) 是 JSON 的 `position_scale`。這個位置量讓 decoder 分得出內容相同、位置不同的兩個碼。令 \(u_t=W r_t\)、\(k_s=q_s+o_s\)，attention 溫度為 JSON 的 `temperature`，記作 \(\theta\)：

\[
a_{ts}=u_t^\top k_s/\theta,\quad
w_{ts}=\operatorname{softmax}_s(a_{ts}),\quad
c_t=\sum_s w_{ts}q_s,\quad
\hat x_t=D c_t+b_D.
\]

固定 query、位置偏移與溫度均不更新。MSE 對全部 T×2 個輸出座標平均：

\[
L_{\rm recon}=\frac1{2T}\sum_t\|\hat x_t-x_t\|^2.
\]

以列矩陣表示，令 \(\Delta=2(\hat X-X)/(2T)\)，可依序重建全部梯度：

\[
G_D=\Delta^\top C,\quad g_{b_D}=\sum_t\Delta_t,\quad G_C=\Delta D,
\]

\[
G_w=G_CQ^\top,\qquad
(G_a)_{ts}=w_{ts}\left[(G_w)_{ts}-\sum_j w_{tj}(G_w)_{tj}\right],
\]

\[
G_U=G_aK/\theta,\quad G_W=G_U^\top R,\quad
G_Q=w^\top G_C+G_a^\top U/\theta.
\]

\(G_Q\) 的第一項來自 context，第二項來自 attention score。位置偏移為常數，\(G_K\) 全部傳回 Q。把 \(G_Q\) 按 run 長度分給 H，再得

\[
G_A=G_H^\top X,\qquad g_{b_A}=\sum_t(G_H)_t.
\]

全部 22 個參數同時採 SGD：\(\vartheta^{(1)}=\vartheta^{(0)}-\eta g\)。default \(\eta=.02\)，custom \(\eta=.015\)。更新後重新做最近碼、run 和完整前向計算；結果同時保留更新前後損失。

## Q04：三種資料路徑一起更新 24／28 輪

三條路徑共用 A、E、W、D 及各 bias：

1. unpaired X 走 encoder → 最近碼 → run mean → decoder，得到 \(L_{\rm recon}\)。
2. paired Y 走 encoder → 負歐氏距離 softmax → CTC，目標為已知音素序列，得到 \(L_{\rm CTC}\)。
3. 已知音素序列直接查 E，送入同一個 decoder，重建 paired Y，得到 \(L_{\rm TTS}\)。

兩種 MSE 都各自對該路徑的全部輸出座標平均，CTC 則對單一句子的有效路徑求和後取負對數。聯合目標和梯度為

\[
L=L_{\rm recon}+\lambda_1L_{\rm CTC}+\lambda_2L_{\rm TTS},\qquad
g=g_{\rm recon}+\lambda_1g_{\rm CTC}+\lambda_2g_{\rm TTS}.
\]

CTC 的 encoder 梯度以 paired Y 計算；它的 W、D、\(b_D\) 梯度為 0。TTS 直接查碼本，所以 A、\(b_A\) 梯度為 0；相同音素若重複出現，E 的梯度按所有出現位置相加。

default：\((\lambda_1,\lambda_2)=(.5,.5)\)，\(\eta=.03\)，24 次更新。這一組 loss 權重採原文設定。

custom：\((\lambda_1,\lambda_2)=(.4,.6)\)，\(\eta=.025\)，28 次更新，屬改參數練習。兩組每輪均計算全量三個 loss，再同時更新全部 22 參數。沒有 momentum、額外正則項或另外的 VQ commitment loss。每輪保留更新前後全部參數、全部 22 維總梯度、三個未加權分項梯度、三個 loss、總 loss、碼索引與目標序列機率。

## Q05：逐幀最大值與序列機率

本題輸入 p 已是每幀總和 1 的機率表；用 Fraction 精確讀取十進位。greedy 每幀挑最大值，同分取最小標籤索引，經 B 合併得到輸出。完整枚舉把每條路徑的乘積按 B 的結果分組加總。

prefix beam 為每個 prefix l 保存兩個量：\(p_b(l)\) 是以 blank 結尾的機率，\(p_n(l)\) 是以非 blank 結尾的機率。初值 \(p_b(\emptyset)=1\)，其餘為 0。每讀一幀，各 active prefix 的更新如下。

- blank：\(p_b'(l)\mathrel{+}=[p_b(l)+p_n(l)]p_t(0)\)。
- k 與 l 的最後標籤不同，或 l 為空：\(p_n'(l+k)\mathrel{+}=[p_b(l)+p_n(l)]p_t(k)\)。
- k 等於 l 的最後標籤：\(p_n'(l)\mathrel{+}=p_n(l)p_t(k)\)，連續同碼合併；另外 \(p_n'(l+k)\mathrel{+}=p_b(l)p_t(k)\)，因為 blank 把兩次 k 隔開。

合併所有來源 prefix 的貢獻後，依總機率由大到小保留前 B 個；完全同分採 prefix tuple 字典序。零機率且不可達的 prefix 不保留。保留下來的機率不重新正規化；每輪輸出 expanded、retained 與本輪 discarded mass。B=`null` 時保留所有可達 prefix，應與完整路徑枚舉逐序列精確相等。

default：beam 寬度 1、2、3、全部；custom：1、2、4、全部。各組逐幀所有展開 prefix 的 blank／nonblank 機率與精確分數都會輸出。

## Q06：從音素錯誤讀到原論文結果

音素例子是完整列出的教學序列。編輯距離的刪除、插入、替換成本都是 1，對角相同標籤成本為 0。動態規劃邊界為 \(D_{i,0}=i,D_{0,j}=j\)，遞推為

\[
D_{ij}=\min\{D_{i-1,j-1}+\mathbf1[r_{i-1}\ne h_{j-1}],\ D_{i-1,j}+1,\ D_{i,j-1}+1\}.
\]

回溯遇到同分時依序採 match、substitute、delete、insert。PER 分母是 reference 長度：\(\mathrm{PER}=100(S+D+I)/N\)。保留完整 DP 表、對齊欄與每種操作計數。

default 的 PER／MOS 表採原典第 4 頁 Table 1、Table 2 及人工檢查計數；custom 的表格數字採該題明列的改參數練習輸入。以下小數運算均從十進位 Fraction 起算：

\[
\text{下降百分點}=\mathrm{PER}_{\rm before}-\mathrm{PER}_{\rm ours},\quad
\text{相對錯誤下降}=\frac{\mathrm{PER}_{\rm before}-\mathrm{PER}_{\rm ours}}{\mathrm{PER}_{\rm before}}.
\]

MOS 95% CI 的左右端點由原表的 mean ± half-width 直接相加減。原文檢查 100 段輸出的錯誤數按明列模型計算比例，不套成 word error rate。時長比為 unpaired 分鐘／paired 分鐘；若把兩份時長相加，paired 份額為 paired／(unpaired+paired)。

## 可重算與複核

本地作者檢查以有效 CTC 路徑完整枚舉建立 scalar loss，再用 complex-step 比對 4,870 個解析梯度座標，包含 Q04 全部 52 輪更新及三個分項。ST 檢查固定該輪的 hard assignment、run 與 \(H_0\)，對 \(H+E[v]-H_0\) 擾動，符合 Eq. (3) 的局部微分。最大絕對差為 \(6.67\times10^{-16}\) 以下。另以精確分數逐序列比對無剪枝 prefix beam 與枚舉結果。作者檢查詳表位於 `sources/notes/20261123-unpaired-codeswitch-full-seqrq-author-equation-check.json`；獨立審查另附正式報告。
