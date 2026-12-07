# Worse WER, Better BLEU：六組可重算例子

這些小矩陣是講義的教學輸入。原研究的 Fisher Spanish 實驗與五張結果表另外完整列出。輸入存在 `worsewer/inputs-default.json` 與 `worsewer/inputs-custom.json`，程式為 `worsewer.py`。

## W01：逐字對齊與 WER

所有 token 已轉小寫、去掉標點。令參考長度為 N、假設長度為 M；插入、刪除、替換各花 1，配對相同字花 0。

`D[i,j]=min(D[i−1,j−1]+1[r_i≠h_j], D[i−1,j]+1, D[i,j−1]+1)`，邊界 `D[i,0]=i, D[0,j]=j`。

同分時依序選對角線、刪除、插入。輸出整張 DP、完整回溯及三種操作數。`WER=(S+D+I)/N`。預設完整重現原片 food／foot 與省略 in、is、really 的兩句；custom 包含插入、刪除與 WER 超過 1 的例子。

## W02：完整 corpus BLEU-4

每句每階 n-gram 都列出假設次數、各參考最大次數及截斷次數，先加總全語料分子分母，再算 `p_n`。每句選與假設長度最接近的參考長度，等距時選較短者。累加候選總長 c 與有效參考總長 r，`BP=exp(min(0,1−r/c))`。四階等權、無平滑，`BLEU=BP·exp(Σ_n log(p_n)/4)`，任何一階 p_n=0 則為 0。百分制另外乘 100。來源為 Papineni et al. (2002), PDF pp.2–5。

## W03：同一個投影頭，CD 與 CS 怎麼更新

此組用直欄向量 s、e、b，`e=A s+b`；固定詞向量 E 的每一列是一個 e_v。所有輸入非零。

`c_v=(e·E_v)/(‖e‖‖E_v‖)`。

`J_v=∂c_v/∂e=E_v/(‖e‖‖E_v‖)−c_v e/‖e‖²`。

CD：`L=1−c_y`，`g_e=−J_y`。

CS：`z_v=c_v/τ`，`p=softmax(z)`，`L=−ln p_y`。

`g_c=(p−onehot(y))/τ`，`g_e=Σ_v g_c[v]J_v`。

兩種方法各自從同一初值出發：`g_A=g_e sᵀ`、`g_b=g_e`、`g_s=Aᵀg_e`。這一步固定 s 與 E，只更新 `A'=A−ηg_A, b'=b−ηg_b`，重算全部輸出與 loss。g_s 列出供讀者看向前一層傳的訊號。

## W04：溫度與正比例放大

固定 cosine，逐 τ 算 logits、機率、目標 loss 與 argmax。對 V 個 cosine 值，每格落於 [−1,1]，在正解為 1、其餘皆 −1 的極端情況，`p_y≤1/[1+(V−1)exp(−2/τ)]`。這個數是個別 cosine 範圍給的上界；實際固定詞表的幾何關係可能使上界達不到。

另外把 e 乘各個正數，再重算 cosine 與機率，展示向量長度消去。預設溫度是教學設定，原 ACL 六頁沒有列出其實驗 τ 的值。

## W05：翻譯端兩路 attention 與共享來源狀態的梯度

教學例把 encoder 狀態 H、來源 decoder 狀態 S 與翻譯 query q 直接當成可更新的變數。H/S 每列是一個直欄向量的轉置；q、輸出 bias b、串接 context u 用直欄表示。

對任一路 memory M：`a=softmax(Mq)`，`c=Mᵀa`。兩路串接 `u=[c_H;c_S]`，`z=Wu+b`，`p=softmax(z)`。

每個 S_m 又與固定 E 算 W03 的 cosine softmax loss。總 loss：`L=α/M Σ_m L_CS,m+β L_target`，本題只有一個 target step。對 target logits，`g_z=β(p−onehot(y))`，`g_W=g_z uᵀ`、`g_b=g_z`、`g_u=Wᵀg_z`。

對某一路的 context 梯度 g_c：`g_logit[i]=a_i(M_i−c)·g_c`；`g_M[i]=a_i g_c+g_logit[i]q`；`g_q=Mᵀg_logit`。

S 的總梯度是翻譯路徑梯度加上 `α/M` 乘來源 CS 梯度，q 的總梯度是兩路 query 梯度相加。一次普通 GD 同時更新 H、S、q、W、b，再列完整 forward、loss 及梯度。固定 E、targets、α、β、τ，無其他正則項。

## W06：Procrustes 對齊與 CSLS 檢索

每列向量先除自己的 L2 norm。只用 `anchor_indices` 的已知配對：`C=X_anchorᵀY_anchor=UΣVᵀ`，行向量映射 `R=UVᵀ`，所有預測為 `XR`。這等價於原文直欄寫法的轉置。輸出 C、奇異值、R、RᵀR、全部映射向量與 anchor 殘差。

對映射後的 source 與全部 target，先算完整 cosine 矩陣。每列取 K 個最大值平均得 r_T；每欄取 K 個最大值平均得 r_S。`CSLS(i,j)=2cos(i,j)−r_T(i)−r_S(j)`。

列出映射前後全部近鄰、兩種排名、各 target 被選為 top1 的次數。所有 K 近鄰選擇與最終排名，先把比較分數四捨五入至小數點後 12 位，再依此分數穩定排序；同分維持原索引順序。原始 cosine、鄰域平均與 CSLS 仍保留浮點值，只有排序 key 使用 12 位值，結果另存兩份 rank-key 矩陣。這讓 SVD 約 10⁻¹⁶ 的殘差維持數學同分的次序。

只在 `evaluation_indices` 列出的三個保留詞算 P@1/P@2，anchor 三詞不進這個分母。來源：Conneau et al., 1710.04087v3 PDF p.3 Eq.2、p.4 Eq.5–6；ACL 2020 PDF p.4 的原研究用最高頻 50 詞訓練、其餘 450 詞檢索。
