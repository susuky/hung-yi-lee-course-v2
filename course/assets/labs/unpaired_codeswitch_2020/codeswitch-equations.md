# Code-switch language model：六組雙參數算例

原典：Chuang、Sung、Lee，*Training a Code-Switching Language Model with Monolingual Data*，arXiv:1911.06003v1（2019-11-14）與 v2（2020-05-21）。兩版五頁已逐頁讀完；本文、式子及三表相同，首頁作者大小寫與版本日期不同。

## 共通約定

- `codeswitch-config-default.json` 和 `codeswitch-config-custom.json` 是兩套完整輸入。除 `source_tables` 明標原論文表格的資料，其餘都是教學用數字。
- 所有索引從 0 起；更新編號與名次從 1 起。向量的數學方向一律是 column；JSON 中的一列保存一個向量。詞嵌入矩陣每列是一個詞。
- `W` 是輸出詞向量，`X` 是輸入詞向量。兩者各自更新。`Wx`、`Wh` 的第一維依序是 input、forget、candidate、output 四個 gate。
- 使用自然對數。softmax 對所有詞共同正規化。訓練採完整 batch、固定學習率 SGD；本算例原樣保存全部更新。
- 教學共變異數採 population 定義 `1/n`。原論文沒有寫出共變異數估計分母與 regularizer 權重；以下分母、權重、兩維 LSTM 與 SGD 都由題面明列。原實驗是 300 維 input projection、300 cells、單層 LSTM、dropout 0.3、Adam 初始學習率 0.001。
- 每列 L2 正規化是在 forward 由 raw `W` 算出，梯度通過正規化函數回到 raw `W`；SGD 更新 raw `W`，下一次 forward 重新正規化。

## C01：詞向量長度如何改變 next-word 機率

給定題面的 `W`、`h`、真值索引 `y`，分別用 raw 與逐列正規化版本：

\[
U_j=\frac{W_j}{r_j},\quad r_j=\sqrt{W_j^TW_j},\qquad
z_j=U_j^Th,\quad p_j=\frac{e^{z_j}}{\sum_m e^{z_m}},\quad L=-\ln p_y.
\]

raw 版本把 `U` 換成 `W`。固定 `h` 更新一次 `W`；另外完整列出 `h` 的梯度供理解。

\[
g_z=p-e_y,\quad \nabla_U L=g_zh^T,\quad \nabla_hL=U^Tg_z,
\qquad
\nabla_{W_j}L=\frac{g_{U_j}-U_j(U_j^Tg_{U_j})}{r_j}.
\]

兩套輸入的第 0、2 列都同方向、不同長度，正規化後兩列完全相同。對同一個 `h`，這兩個詞得到相同 logit 與相同機率。中文語言質量是 `p0+p1`，英文是 `p2+p3`。

## C02：完整的兩維 Gaussian SKLD

對 `A` 的 n 列、`B` 的 m 列分別取：

\[
\mu_A=\frac1n\sum_i a_i,\quad
S=\frac1n\sum_i(a_i-\mu_A)(a_i-\mu_A)^T.
\]

`B` 同理得到 `mu_B,T`。令 `d=mu_A-mu_B`、`P=S^{-1}`、`Q=T^{-1}`、維度 `z=2`。

\[
KL(A\Vert B)=\tfrac12[\operatorname{tr}(QS)+d^TQd-z+\ln(\det T/\det S)],
\]
\[
KL(B\Vert A)=\tfrac12[\operatorname{tr}(PT)+d^TPd-z-\ln(\det T/\det S)],
\]
\[
L_{SKLD}=KL(A\Vert B)+KL(B\Vert A)
=\tfrac12[\operatorname{tr}(PT+QS)+d^T(P+Q)d-2z].
\]

兩個方向是相加；式子前方的 `1/2` 來自 Gaussian KL 本身。正反方向的 log-determinant 項相消。題面輸入的兩個 covariance 都是正定矩陣。

\[
g_{\mu_A}=(P+Q)d,\quad g_{\mu_B}=-(P+Q)d,
\]
\[
G_S=\tfrac12[-PTP+Q-Pdd^TP],\qquad
G_T=\tfrac12[P-QSQ-Qdd^TQ],
\]
\[
g_{a_i}=g_{\mu_A}/n+(2/n)G_S(a_i-\mu_A),\quad
g_{b_i}=g_{\mu_B}/m+(2/m)G_T(b_i-\mu_B).
\]

所有 row 各做一次 `a_new=a_old-eta*g_a`，再重新算完整 SKLD。`gradient_covariance_A/B` 是對 covariance 的矩陣梯度；raw rows 的梯度已包含均值與 covariance 兩條路徑。

## C03：Cosine distance 與 normalization 的反向傳播

先列出 raw rows 的兩個均值與 CD，再將所有 rows 正規化，對正規化後的兩群均值計算訓練目標。令 `a=mean(U_A)`、`b=mean(U_B)`、`s=(a·b)/(||a||||b||)`：

\[
L_{CD}=1-s,\qquad
g_a=-\frac b{\|a\|\|b\|}+s\frac a{\|a\|^2},\qquad
g_b=-\frac a{\|a\|\|b\|}+s\frac b{\|b\|^2}.
\]

每群平均分回各列：`g_UAi=g_a/n`、`g_UBi=g_b/m`，再經 C01 的 normalization Jacobian 回到 raw rows。對每列有 `W_j·g_Wj=0`；這是當下的一階切向梯度。更新後的 raw row 長度由數值表完整列出，下一次 forward 再算 unit row。

## C04：72 個參數的兩維 LSTM，完整 24／28 次更新

詞彙八個：`我、喝、熱、茶、I、drink、hot、tea`。訓練兩句 `[0,1,2,3]` 與 `[4,5,6,7]`；每句以前三個詞依序預測後三個詞，一個 batch 共六個 target。每句開始 `h_-1=c_-1=0`。`X` 為 8×2；四組 `Wx` 與 `Wh` 均為 2×2；四個 bias 均為兩維；輸出 `W` 為 8×2，共 72 個 trainable scalars。所有初值都在 JSON。

第 t 步使用 `x_t=X[input_index]`：

\[
i_t=\sigma(W^x_i x_t+W^h_i h_{t-1}+b_i),\quad
f_t=\sigma(W^x_f x_t+W^h_f h_{t-1}+b_f),
\]
\[
g_t=\tanh(W^x_gx_t+W^h_gh_{t-1}+b_g),\quad
o_t=\sigma(W^x_ox_t+W^h_oh_{t-1}+b_o),
\]
\[
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\quad
h_t=o_t\odot\tanh(c_t),\quad p_t=\operatorname{softmax}(Uh_t).
\]

`U` 是 raw `W` 逐列 unit normalization。前四列估一個 Gaussian、後四列估一個 Gaussian；population covariance 和 SKLD 都沿 C02 定義。

\[
L_{CE}=-\frac16\sum_t\ln p_t[y_t],\qquad
L=L_{CE}+\lambda L_{SKLD}(U_{0:4},U_{4:8}).
\]

default：`eta=.15, lambda=.02, updates=24`；custom：`eta=.12, lambda=.03, updates=28`。一個 batch 的 SKLD 加一次。forward 沒有 dropout，全部參數以同一個更新前狀態的梯度同步做 SGD。

反傳按每句的時間倒序做。每一步先將下一步傳回的 `dh_next,dc_next` 加入：

\[
g_{z_t}=(p_t-e_{y_t})/6,\quad
G_U\mathrel{+}=g_{z_t}h_t^T,\quad
d h_t=U^Tg_{z_t}+d h_{next},
\]
\[
d c_t=d h_t\odot o_t\odot(1-\tanh^2c_t)+d c_{next},
\]
\[
d i_t=d c_t\odot g_t,\quad d f_t=d c_t\odot c_{t-1},\quad
d g_t=d c_t\odot i_t,\quad d o_t=d h_t\odot\tanh c_t.
\]

將 `di,df,do` 分別乘 gate sigmoid 的 `gate*(1-gate)`，將 `dg` 乘 `1-g²`，得到四組 preactivation gradient `da_k`。接著：

\[
G_{W^x_k}\mathrel{+}=da_kx_t^T,\quad
G_{W^h_k}\mathrel{+}=da_kh_{t-1}^T,\quad G_{b_k}\mathrel{+}=da_k,
\]
\[
dx_t=\sum_k(W^x_k)^Tda_k,\quad
dh_{next}=\sum_k(W^h_k)^Tda_k,\quad dc_{next}=dc_t\odot f_t.
\]

`dx_t` 累加到輸入矩陣當下那個詞的列。最後在 `G_U` 加上 `lambda*gradient_SKLD`，再經 normalization Jacobian 得到 raw `G_W`。兩句的 gate／輸入參數梯度共同累加。JSON 完整保存每一輪的更新前參數、每一幀 forward／backward、全部梯度與更新後參數。

混語檢查句為 `[0,1,6,7]` 和 `[4,5,2,3]`，不進入訓練 loss；各句初始 state 清零。普通 PPL 用六個 target，CSP-PPL 只取 `input` 與 `target` 語言不同的兩個位置。這組教學模型用來把梯度與更新展開；原論文的實驗數值另見 C05 的 `source_tables`。

## C05：五種 PPL、切換位置與原表逐欄比較

題面直接給每個真值詞的條件機率。每句第 0 詞視為接在 BOS 後，計入句子 PPL；BOS 沒有語言標籤，因此第 0 詞不計為切換位置。其他位置 `lang[t] != lang[t-1]` 就進入 CSP mask。

\[
NLL_S=-\sum_{t\in S}\ln p_t,\quad H_S=NLL_S/|S|,\quad PPL_S=e^{H_S}.
\]

`ZH`、`EN` 取對應單語句的所有詞；`CS-PPL` 取混語句的所有詞；`CSP-PPL` 只取語言切換位置；`Overall` 取全部句子的全部詞。各組先加 NLL、再除 token 數，最後取 exp。

早停示例以 validation Overall PPL 嚴格下降為改善，連續十個 epoch 未改善就停止；保留歷來最小值的 checkpoint。示例數列在設定檔中，原論文的規則是 validation overall PPL 十個 epoch 未下降。

Table 1 的 18×5 原值與 Table 2 的 3×4 原值逐格保存。所有 PPL 欄位越低越好。每一對比較都列 `change=after-before` 與 `relative_reduction_percent=100*(before-after)/before`；負 reduction 代表該欄升高。圖 2 的 1102／877／750 來自三次實驗中的其中一次；表 1 是三次平均。

## C06：全部候選的 cosine 排序、MRR 與 P@10

12 個中文詞與 12 個英文詞按相同索引構成真值對。aligned case 的兩群向量相同。permuted case 固定英文詞標籤，將英文詞向量依題面 `permutation` 重排。向量集合、均值與 covariance 完全相同；某個詞對到哪個向量會改變。

對每個 query，將另一語言的 12 個候選按 cosine 由大到小排。同分時取候選原索引較小者。輸入小數按精確十進位 Fraction 比較 `dot/sqrt(candidate_norm²)`：同號時比較交叉平方，負數比較方向反轉。因此完全同距的名次由明列規則決定。

\[
RR_i=1/r_i,\quad MRR=\frac1{12}\sum_iRR_i,\qquad
P@10=\frac1{12}\sum_i\mathbf1[r_i\le10].
\]

兩個方向各有 12 張完整排名表與一張 12×12 cosine matrix。P@10 計算的是有多少 query 的正確翻譯進入前十名。若所有真值都排第一，MRR=1。均值／covariance 的完全相等另外用 Fraction 列出；固定詞標籤後的翻譯名次，透過全部候選排序直接看出來。

原論文翻譯評估篩頻率大於 80 的詞，各語言約 200 個詞，使用 55 組翻譯詞對；表 2 是三次實驗平均。教學詞與手填向量只用來把每一個排名步驟展開。
