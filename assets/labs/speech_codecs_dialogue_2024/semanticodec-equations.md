# SemantiCodec 小實驗的計算約定

`semanticodec-config-default.json` 與 `semanticodec-config-custom.json` 明列所有輸入。`semanticodec_calculations.py` 只用這些值，輸出每個中間步與完整訓練日記。八組小實驗使用縮小的教學數列；原論文表值放在 S08，並各自標明版本。

## S01　遮掉哪些 patch，就算哪些重建誤差

由左到右、由上到下切不重疊的 2×2 patch，每個 patch 按列攤平。`masked_patch_indices` 從 0 起算。損失為遮罩 patch **所有元素**的平方誤差平均，梯度為 `2*(pred-target)/元素數`。512 個 AudioMAE patch 的維度表另依原模型的 1024×128 mel／16×16 patch 算出；K=1、2、4 的位置數為 512/K，每個位置的特徵寬為 768K，語意與聲學各送一個 index。

## S02　雙碼本的一次前傳、commitment 更新與 EMA

每列 Y 對所有語意中心算平方 Euclidean 距離，取第一個最小值。語意中心固定。聲學輸入是 `[Y, Es]`；`Ya=[Y,Es] Wᵀ+b`。Ya 再對聲學碼本取最近中心 Ea。傳輸的 index 是 `[semantic_index, acoustic_index]`，本小例的解碼條件按論文記號排成 `[Es,Ea]`。

本步 encoder 損失明定為 `sum((Ya-stop_gradient(Ea))²)`。因此 `gYa=2(Ya-Ea)`、`gW=gYaᵀ[Y,Es]`、`gb=sum_rows(gYa)`，普通 GD 以 config 的正學習率更新。這一小步專門展開 commitment 項；完整 SemantiCodec 訓練還有擴散重建梯度。

EMA 同時由**更新前** Ya 與選中 index 算出各中心的新指派筆數 n、向量總和 s：`N'=decay*N+(1-decay)*n`、`M'=decay*M+(1-decay)*s`、`book'=M'/N'`。兩套初始 N 都正，M 初值等於 N×原中心。encoder GD 和 EMA 都用同一次舊指派，不在兩步之間重選中心。

## S03　位置、token 與 bit

每秒位置數 `f=50/K`；兩個碼本的總 token rate 是 `2f`。固定長度 index 的 payload rate 為 `f*(log₂Ns+log₂Na)`；所有指定碼本大小皆為 2 的整數次方。本表計 payload，不加檔頭。PCM 基準是 `sample_rate*pcm_bits`。每段 token 數為 `2f*segment_seconds`；重疊與移動距離分別為段長乘 overlap、1-overlap。

## S04　Gaussian posterior 與兩個 KL 方向

令 `α=1-β`、`abar_t=abar_previous*α`。

`v_q=β*(1-abar_previous)/(1-abar_t)`。

`μ_q=sqrt(abar_previous)*β/(1-abar_t)*x0 + sqrt(α)*(1-abar_previous)/(1-abar_t)*zt`。

另用 prior precision `1/(1-abar_previous)` 與 likelihood precision `α/β` 重算均值。各向同性 d 維 Gaussian 的

`KL(N(m1,v1I)||N(m2,v2I)) = .5*[d*(v1/v2-1+ln(v2/v1))+||m1-m2||²/v2]`。

ELBO 使用 q||p；模型均值梯度為 `(μ_p-μ_q)/v_p`。把 likelihood 視為 z_previous 的函數時，重寫成 mean=`zt/sqrt(α)`、variance=`β/α` 的 Normal，前方密度常數為 `α^(-d/2)`。

## S05　v 參數化與完整一次 DDIM 更新

`zt=sqrt(a)*x0+sqrt(1-a)*eps`，`v=sqrt(a)*eps-sqrt(1-a)*x0`。

由指定的預測 v，`x0_hat=sqrt(a)*zt-sqrt(1-a)*v_hat`，`eps_hat=sqrt(1-a)*zt+sqrt(a)*v_hat`。

`z_previous=sqrt(a_previous)*x0_hat+sqrt(1-a_previous-sigma²)*eps_hat+sigma*noise`。

sigma 是反向取樣標準差；config 的 radicand 為正。另列 sigma=0 的確定性一步。v-MSE 平均過本例兩個座標。

## S06　四參數條件 v 模型與 CFG

每列設計矩陣是 `[z, condition, normalized_time, 1]`，參數依序 `w_z,w_condition,w_time,bias`。條件被丟棄的明列訓練列使用 condition=0。這個零值是本小模型的 unconditional 表示。

全批次損失 `sum((Xθ-target)²)/(2N)`，梯度 `Xᵀ(Xθ-target)/N`。普通 GD 預設 24、自訂 32 步，每一步保存更新前參數、預測、誤差、梯度、更新後參數與更新後損失。

以最後參數分別算 conditional/unconditional query；`v_s=v_uncond+s*(v_cond-v_uncond)`。這沿目前官方 `p_sample_ddim` 的實作約定。s=0 為 unconditional，s=1 為 conditional。再依 S05 的 v 轉換算 clean/noise 預測。

## S07　WER 與跨任務平均

標準 Levenshtein 動態規劃，M=0，S/D/I 各 1。回溯同分順序為對角（M/S）、刪除、插入。WER=`(S+D+I)/reference_word_count`。task accuracy=`correct/total`；macro 是每個任務 accuracy 的等權平均，pooled 是所有 correct 加總除所有 total 加總。

## S08　逐項讀原表

每組具名來源對照均算 after-before、相對變化 `(after-before)/before`、倍數 after/before。unit=percent 的差是百分點；unit=score 保留原分數單位。新版 MUSHRA 與早期 v1 各為獨立列，未互相配對成同一次實驗。
