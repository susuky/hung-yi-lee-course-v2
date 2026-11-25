# Moshi／Audio Language Models：八組可重算範例

`moshi-config-default.json` 與 `moshi-config-custom.json` 是兩套完整輸入，所有初始矩陣、標籤與超參數均明列。計算入口為 `moshi_calculations.calculate(config)`。除 M01 的文獻規格、M05 的資料量及提示時間、M08 的 default 原表值外，向量、機率、參數、活躍時間及更新步數都是講義設定的教學數值。每個題組獨立，M03 的 token ID 不會當作 M04 的三類標籤。

## M01：速率、模型呼叫次數與延遲

對長度 $T$ 秒、取樣率 $f_s$、總 hop $H$、每幀 $Q$ 個碼本、每碼本 $N$ 個代碼：

$$f_r=f_s/H,\quad b=\lceil\log_2N\rceil,\quad R_{token}=Qf_r,\quad R_{bit}=bQf_r.$$

本題片段尾端補足一幀，所以幀數 $S=\lceil Tf_r\rceil$；token 數 $SQ$、payload $SQb$。固定寬度 payload 不加入封裝或傳輸開銷。`strides` 的乘積是等效 hop；Mimi 的 `[4,5,6,8,2]` 是論文架構，其他單一數值只表示此題採用的等效 hop。

Mimi：24,000 Hz／1920 = 12.5 Hz；8 本、2048 個代碼，本題每碼11 bit，因此100 token/s、1100 bit/s。一幀80 ms，聲學碼本相對語意碼本延遲 $\tau$ 幀時，完整一幀可解碼的模型延遲為 $(1+\tau)80$ ms。此式計的是 codec 幀與排程，論文另外報告實際執行約200 ms。

Moshi 同時有兩條聲音串流，各 $Q=8$ 本，加自己的文字，總計17條。$S$ 次 Temporal 呼叫對應 $16S$ 個聲音訓練目標與 $S$ 個文字目標。一般互動推論抽樣自己的 $9S$ 個 token，對方 $8S$ 個碼由實際收音提供。投影片100次→12.5次的比較是單一聲音8碼本的 flatten 與 Temporal；17條全部訓練目標另列。

來源：SPEAR-TTS PDF p8；MusicLM v1 p4；Moshi 2024-09-18 pp10–11,14,17。

## M02：Mimi 分開的語意與聲學量化，以及 cosine 蒸餾

每列 $x_i\in\mathbb R^2$。兩個固定線性投影 $z_i^s=P_sx_i$、$z_i^a=P_ax_i$。語意分支單一 VQ；聲學分支從自己的 $z_i^a$ 開始做兩層 RVQ。每次找平方歐氏距離最小的代碼，同距選最小的0起始索引。十進位輸入以有理數計算投影、距離、殘差與選碼，最後轉浮點輸出。

聲學第 $l$ 層 $q_i^{a,l}=C_l[k_l]$，殘差 $r_i^{l+1}=r_i^l-q_i^{a,l}$；$q_i^a=\sum_lq_i^{a,l}$。本題解碼器兩分支皆取恆等映射，$\hat x_i=q_i^s+q_i^a$，重建損失 $L_r=\frac1{nd}\sum_i\|\hat x_i-x_i\|^2$，$\partial L_r/\partial\hat x_i=2(\hat x_i-x_i)/(nd)$。實際 Mimi 是兩個分支各投影回 decoder 維度後相加，本題的2維投影與碼本皆為教學設定。

固定已選定的 $q_i^s$，待學蒸餾投影 $u_i=Wq_i^s$，老師向量 $t_i$。令 $c_i=\frac{u_i^Tt_i}{\|u_i\|\|t_i\|}$、$L_d=\frac1n\sum_i(1-c_i)$：

$$g_i=\frac{\partial L_d}{\partial u_i}=\frac1n\left(-\frac{t_i}{\|u_i\|\|t_i\|}+c_i\frac{u_i}{\|u_i\|^2}\right),\quad \nabla_WL_d=\sum_i g_i(q_i^s)^T,\quad \nabla_{q_i^s}L_d=W^Tg_i.$$

總損失 $L_r+\lambda L_d$，分別列出對兩個分支輸出及 $W$ 的梯度。這裡微分的自變數是量化後向量及投影，最近鄰離散索引固定；題目沒有把 argmin 當成連續可微函數。

來源：Moshi PDF pp10–12，Figure 2。語意 VQ 與聲學 RVQ 各自接收 encoder 的線性投影；聲學第一層輸入不扣掉語意碼。

## M03：文字對齊、聲學延遲與重疊說話

本題用 $Q=3$，得到 $2Q+1=7$ 條，便於逐格閱讀；真實 Moshi 的 $Q=8$ 見 M01。所有時間與深度索引0起算。文字開始幀為 $i=\lfloor t_{seconds}f_r\rfloor$。EPAD 放在 $i-1$，只有該位置仍是 PAD 時才放；文字子詞依序從 $i$ 開始。若詞從第0幀開始，第0幀先放 EPAD，首子詞移到第1幀。本題輸入沒有跨詞子詞碰撞。

排程第 $s$ 步依序放：文字 $W_s$、自己語意 $A_{s,0}$、自己聲學 $A_{s-\tau,1..Q-1}$、對方語意 $A'_{s,0}$、對方聲學 $A'_{s-\tau,1..Q-1}$。$s-\tau<0$ 用 START；原片結束後再跑 $\tau$ 步取回末尾延遲聲學碼，沒有新的語意位置用 FLUSH 標示，尾端補跑時文字欄用 PAD。START／FLUSH 是本題表格標記。

一般互動推論的抽樣深度為0..Q，強制輸入真實對方碼的深度為Q+1..2Q。PAD 是文字時間空位；音訊安靜時仍有正常音訊代碼。`user_active`、`own_active` 是額外給定的教學活躍標記，不由 token ID 判定。逐幀歸為 user_only、own_only、overlap、silence，每類秒數=幀數/$f_r$。重疊率分別除總幀數及至少一方說話的聯集幀數。ASR/TTS 2秒的文字／音訊相對超前等於25幀。

來源：Moshi pp14–17。講義以此明列的0起始索引計算；原文 Eq6 用1起始索引，自己的音訊範圍2..Q+1，對方Q+2..2Q+1。p17 文字敘述多移一格，依 Eq6 與每方Q個碼整理。p16 的時間轉幀需以秒乘 Hz。

## M04：一個可完整手算的時序／深度模型

固定三個2維 token embedding，3個時間步，每步5條串流：text、own_semantic、own_acoustic、user_semantic、user_acoustic。每方兩個碼本是教學縮小設定。所有當步深度輸入使用真實前綴（teacher forcing）。51個待學參數依 `parameter_labels` 排列：$A$ 2×2、$b$ 2維，接著每深度 $W_k$ 3×2 與 $c_k$ 3維。

$$r_t=r_{init}+\sum_{u<t}\sum_{k=0}^4 E[y_{u,k}],\quad h_t=\tanh(Ar_t+b),\quad d_{t,k}=h_t+\sum_{j<k}E[y_{t,j}]+o_k,$$
$$z_{t,k}=W_kd_{t,k}+c_k,\quad p_{t,k}=\operatorname{softmax}(z_{t,k}),\quad L=\frac1T\sum_t\sum_k w_k[-\log p_{t,k,y_{t,k}}].$$

文字權重1；其餘 $[100,1,100,1]/202$，重現論文「語意比聲學重100倍，全部音訊權重正規化後再加文字」的結構。真實8碼本時音訊分母為 $2\times100+14\times1=214$。本題固定 embedding、offset、條件向量；只更新上述51參數，Temporal 的完整因果 Transformer 以明列的累積前綴與 tanh 投影示範。

$$\delta_{t,k}=\frac{w_k}{T}(p_{t,k}-\operatorname{onehot}(y_{t,k})),\quad \nabla W_k=\sum_t\delta_{t,k}d_{t,k}^T,\quad \nabla c_k=\sum_t\delta_{t,k},$$
$$g_t=(\sum_kW_k^T\delta_{t,k})\odot(1-h_t^2),\quad\nabla A=\sum_tg_tr_t^T,\quad\nabla b=\sum_tg_t.$$

同一步用更新前參數算全部梯度，再同步 $\theta\leftarrow\theta-\eta\nabla L$。default24步、custom28步，每步保存更新前後全部51參數、梯度、損失；開始及結束15格的前向與各 logits 梯度全部列出。

來源：Moshi pp13–17,21，分層與損失 Eq7；本題網路與數據是縮小教學設定。

## M05：AudioLM 的機率分解與 SPEAR-TTS 提示

教學序列的語意、粗聲學、細聲學各有已給定的條件機率。採

$$P(S,C,F)=P(S)P(C\mid S)P(F\mid C).$$

每階段產品為該階段 token 機率連乘，NLL逐項為 $-\log p$，總 NLL 相加，perplexity 為 $\exp(\text{平均NLL})$。全部階段的乘積亦等於 $\exp(-\text{總NLL})$。最後細聲學給定粗聲學即可的條件獨立假設明列在 SingSong p3 的 AudioLM 說明。

SPEAR 提示順序為「提示語意、目標語意、提示聲學、目標聲學」。前三段是輸入，最後一段由模型生成。用25Hz語意與50Hz×3碼本聲學計算3秒提示、7秒目標的 token 長度，尚未刪掉連續重複語意。另給一條短序列做連續重複刪除並列 run 長度；此操作把相鄰相同值合併，不移除非相鄰的同值。

資料量比值 $60000/(15/60)=240000$ 是 VALL-E 與 SPEAR 的平行資料時數比；同表另列 SPEAR 的60,000小時未標註預訓練、551小時回譯資料。說話者機率的教學熵 $H=-\sum_jp_j\log_2p_j$ 用來解釋多次抽樣聲音一致性的方向，輸入為本題假設分布。

來源：SPEAR-TTS pp4–8,10；SingSong p3；影片 AudioLM 的3秒→7秒接續。

## M06：MuLan 的配對梯度，保留原文分母

三組2維音樂／文字特徵 $X,Y$，兩個2×2待學矩陣 $W_a,W_t$，$a_i=W_ax_i/\|W_ax_i\|$、$t_i=W_ty_i/\|W_ty_i\|$，$S_{ij}=a_i^Tt_j$，$H_{ij}=\exp(S_{ij}/\tau)$。

MuLan ISMIR p3 印出的分母排除正配對，本題照該式展開，並將 batch 的總和除以 $B=3$，方便看平均每組損失：

$$D_i=\sum_{j\ne i}(H_{ij}+H_{ji}),\quad L=\frac1B\sum_i[\log D_i-S_{ii}/\tau].$$

因此損失可以為負；這個分母寫法的比值沒有機率上界1。原文總和另以 `published_sum_*_loss` 輸出。溫度在原模型可以學，本題固定為 config 的值。

$$G_{ii}=-1/(B\tau),\quad G_{ij}=\frac{H_{ij}}{B\tau}(1/D_i+1/D_j),\ j\ne i.$$

令 $g_{a_i}=\sum_jG_{ij}t_j$、$g_{t_i}=\sum_jG_{ji}a_j$。對未正規化投影 $u$ 與其單位向量 $v$：$g_u=(g_v-v(v^Tg_v))/\|u\|$。再以外積累加 $\nabla W_a=\sum_i g_{u_i}x_i^T$、$\nabla W_t=\sum_i g_{v_i^{raw}}y_i^T$。同步梯度下降24／28步，保存全部8參數與梯度，以及初末每個 cosine、指數、分母、逐組損失與檢索排序。

來源：MuLan ISMIR2022 PDF pp2–4；MusicLM v1 pp3–5。

## M07：從成對偏好到生成策略

三個候選的2維固定特徵 $f_i$，線性獎勵 $r_i=\theta^Tf_i$。每筆偏好 $(w,l)$，$\Delta=r_w-r_l$，$P(w\succ l)=\sigma(\Delta)$。平均 Bradley–Terry 損失：

$$L_R=\frac1N\sum_{(w,l)}\log(1+e^{-\Delta}),\quad \nabla_\theta L_R=\frac1N\sum_{(w,l)}(\sigma(\Delta)-1)(f_w-f_l).$$

以24／28步同步梯度下降更新兩參數，接著固定學得的三個獎勵。策略 $p=\operatorname{softmax}(z)$，參考策略 $q=\operatorname{softmax}(z_{ref})$，用三個候選精確求期望：

$$R=\sum_i p_ir_i,\quad K=\sum_i p_i\log(p_i/q_i),\quad J=(1-\alpha)R-\alpha K.$$
$$\frac{\partial J}{\partial z_i}=p_i\left[(1-\alpha)(r_i-R)-\alpha(\log(p_i/q_i)-K)\right].$$

策略做梯度上升 $z\leftarrow z+\eta\nabla J$ 共24／28步。最適分布另可直接算 $p_i^*\propto q_i\exp((1-\alpha)r_i/\alpha)$。default $\alpha=.2$，custom $.3$，是本題設定。原實驗的 $\alpha=.001$，用抽樣序列 REINFORCE 與學得的 value baseline；本題有限三個候選全部加總，讓更新能逐項核算。KL 依上式含 $p_i$ 權重；原論文 p4 印出的展開式省略此權重，本題明定採用機率分布的 KL。

另重算兩個原實驗處理：品質 MOS 1..5→$(MOS-1)/4$；30秒音樂切三段各10秒，MuLan 三分數取平均。每次更新保存完整參數、梯度、目標值；reward與policy初末所有中間項全部輸出。

來源：MusicRL ICML2024 pp4–6,16。

## M08：原表數字要用哪個分母與方向

原圖 win/tie/loss 先照錄，$p_{all}=win/(win+tie+loss)$，$p_{decisive}=win/(win+loss)$。百分比已四捨五入，計算結果亦是原圖數值的重算。每指標列 $\Delta=b-a$、相對變化 $(b-a)/a$；愈高愈好的改善=$\Delta$，愈低愈好的改善=$-\Delta$，相對改善再除原值。

default 原值來源：MusicRL p2 Figure1六組偏好；SPEAR p10 Table5、p11 Table7；SingSong p6 Table1；Moshi p24 Table4、p29 Table8。MOS、cosine、MUSHRA、ViSQOL 與 QA accuracy 各保留量尺，題內分開計算。custom 的所有比較值都是另設教學數值，標籤已改為教學組。
