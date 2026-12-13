# 語音表示：10 組可改參數的計算

輸入在 `inputs-representations-default.json` 與 `inputs-representations-custom.json`。每個結果保留完整 input。所有陣列索引由 0 起算，log 為自然對數；平手最近鄰取較小索引。這些小網路與訊號是講義定義的教學例。原模型的架構、訓練資料與實驗表另由各節的原論文入口對照。

## R01：每層卷積保留幾格

使用無 padding、dilation=1 的一維卷積。長度遞迴 `L_new=floor((L-k)/s)+1`；有效 stride `j_new=j*s`；感受野 `r_new=r+(k-1)*j`，初始 j=r=1。每個輸出中心第一格為 `(r-1)/2`，之後相隔 j 個樣本。名目幀率為 sample_rate/j；實際這一段有幾格依每層邊界計算。CPC 五層與 wav2vec 2.0 七層設定沿原論文。

## R02：CPC 的兩個未來步

每個 head：`v=W h`、候選列矩陣 Z、`s=Z v`、`p=softmax(s)`、`L_k=-ln p_positive`。總 loss 為兩個 head 的平均。每個 head 的 `d_scores=(p-onehot)/2`，所以 `d_v=Z.T d_scores`、`d_W=d_v h.T`、`d_h=W.T d_v`、`d_Z=d_scores v.T`。共享 h 的梯度將兩個 head 相加。所有 updated 欄採一次普通 GD，步長在輸入中。

## R03：cosine 與多樣性

`sim_i=(c dot q_i)/(|c||q_i|)`；`s_i=sim_i/temperature`，對指定正例取 CE。梯度直接微分兩個向量的長度，沒有把 normalization 當常數。

碼本 logits 的形狀 N×G×V，先沿 V 做 softmax，再沿 N 平均成 `pbar_gv`。沿 wav2vec 2.0 正式論文 Eq.4，`L_div=sum(pbar*ln pbar)/(G*V)`，總 `L=L_contrastive+diversity_weight*L_div`。兩個輸入分支在這個算例獨立提供，因此 context/targets 只收到 contrastive 梯度、code_logits 只收到加權 diversity 梯度。`d_pbar=(ln pbar+1)/(GV)`，均值傳回時除 N，再穿過 softmax Jacobian。均勻使用時最小 diversity loss 為 `-ln(V)/V`。論文程式所用 perplexity 版本是另一定義；此例直接算印出的 Eq.4。

## R04：換 teacher 後重新產標籤

第一輪與第二輪的 features、初始 centers、迭代數均在題內。每輪先列每點到每中心的平方距離、選最近中心、按所屬點平均更新中心；若某類沒有點便保留原中心。做完指定輪數後，以最後中心再分配一次最終 labels。學生以第二輪 labels 為目標，只在 masked_positions 做平均 CE；其他位置 logits 的梯度為零。兩輪 ID 各屬自己的碼本。

## R05：WavLM 的能量與局部疊音

先用完整長度 L 計算 `E_primary=mean(x²)`、`E_secondary=mean(n²)`；比例 `a=sqrt(E_primary/(10^(dB/10)*E_secondary))`。只在半開區間 `[start,end)` 加 `a*n`，其餘保持 x。程式另算該區間的實際兩來源能量比；不同片段能量分布會使它與指定完整訊號能量比不同。pseudo-label 始終是題內給定的 clean_labels。

## R06：BEST-RQ 固定 target

frames 每列投影成 `x A.T`，逐列 L2 normalize。codebook 也逐列 L2 normalize，按平方距離最小的列作 label。教師的 A/C 固定。題內另給遮蔽後 encoder 的 context h；訓練頭為 `s=hW+b`，只在 masked_positions 算平均 CE。`dW=h.T ds`、`db=sum(ds)`、`dh=ds W.T`。回傳 A/C 的零梯度是固定參數設定，不是最近鄰的普通導數。

## R07：SUPERB 的層權重

`a=softmax(layer_logits)`；每時間 `r_t=sum_l a_l H_lt`；此題的 utterance pooling 取時間平均，`u=mean_t r_t`。二類頭 `s=uW+b`、CE 指定 label。`d_a_l=mean_t(H_lt) dot d_u`，`d_layer_logits_l=a_l*(d_a_l-sum_j a_j d_a_j)`。學習層權重與頭，encoder 的 H 固定。

## R08：講者驗證

分數大於等於 threshold 即接受同講者。FAR=接受的 impostor 數/全部 impostor，FRR=拒絕的 genuine 數/全部 genuine。依所有不同分數由高到低逐一列出，再含全拒/全接受端點。預設與 custom 都有 FAR=FRR 的精確 threshold；若讀者改成沒有交點的分數，輸出相鄰 operating points 隨機混合的線性插值 EER，並明列混合權重。

## R09：CTC 全路徑

blank=0、A=1、B=2。先合併連續相同索引，再移除 blank。枚舉 V^T 條路徑，路徑機率為逐時 softmax 機率的乘積。把 collapse 後等於 target 的機率相加成 P，loss=-ln P。每時每類的 posterior occupancy 由所有正確路徑的機率加總後除 P，`d_logits=p-posterior`。

另走擴展狀態 `[blank,A,blank,B,blank]` forward。每格可從原狀態、前一狀態進入；當新 label 非 blank 且不同於兩格前 label 時，可跨兩格。最後兩個狀態加總作同一個 P。default 27 條、custom 81 條完整列出。

## R10：多語抽樣

資料量 n_l，原比例 `p_l=n_l/sum(n)`。抽樣 `q_l=p_l^alpha/sum(p^alpha)`，預期抽取次數 draws*q_l；q_l/p_l 顯示相對自然抽樣的放大率。此題三種語言是明定的小資料例，方便觀察 alpha；原課 XLS-R 與台語論文的資料量另列來源。

執行：

```bash
python calculations.py --config inputs-representations-default.json --output results-representations-default.json
python calculations.py --config inputs-representations-custom.json --output results-representations-custom.json
```
