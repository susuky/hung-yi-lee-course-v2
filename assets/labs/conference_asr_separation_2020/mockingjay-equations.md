# Mockingjay：六組算例的完整計算約定

資料夾：assets/labs/conference_asr_separation_2020/mockingjay/。inputs-default.json 與 inputs-custom.json 完整列出全部輸入，results-*.json 保存所有中間值。列向量慣例：一筆資料一列；右乘權重。索引從 0 起算，log 為自然對數。這些小矩陣把講義的資訊流展開，原論文的 Base/Large 結果另在 J06 原表中。

## J01：堆疊、三種遮罩分支、舊程式索引

先令 n=floor(T/R)，保留前 nR 格，以原來時間順序 reshape 成 n×(RD)。不足一組的尾格另外列出。selected_stacked 給出已指定的選中格；zero 將整列清零，replace 從未修改的 stacked[replacement_stacked] 取值，keep 保持原列。三份完整結果各列一張表。

機率部分是獨立的理想選取實驗：N 個影格均勻不放回選 k 個，整句只抽一次分支，機率為 p=(.8,.1,.1)。各操作的期望數為 kp。兩個指定位置同時被選中的機率為 k(k−1)/(N(N−1))；已知兩格都入選，兩格皆走清零分支的機率為 .8，若改為每格獨立抽分支才是 .64。操作類別相同的條件機率是 1。這裡的 keep 是抽到保持原樣分支；random donor 恰好值相同仍歸 replace。

舊程式比較使用另一組明列的 scalar 序列 x_i=i+1，長度 legacy_N，C=legacy_C。起點抽取數 floor(N×proportion/C)，有效抽取範圍為 0 到 N−C−2（程式 randperm 的 exclusive upper bound 是 N−C−1）。給定 legacy_starts 與 legacy_donors，逐 offset j=0…C−1，同時對各起點 s+j 寫零或寫入目前序列 donor+j 的值，和舊 mam.py 的迴圈一致。corrupted_indices 是各區間的聯集；loss_mask 僅起點為 1。起點重疊時不重複計被蓋住的格數。

## J02：單頭雙向注意力與 selected-frame L1

固定原始目標 X；將 selected 列清零得到 X_m。輸入 PE 在 JSON 中完整列出，對應二維 sin(t), cos(t)。本例把注意力與重建分支單獨取出，使用一個 residual，供逐格求導。
H0=X_m E+PE，Q=H0 W_Q，K=H0 W_K，V=H0 W_V。
S=Q K^T/sqrt(2)，A=softmax_row(S)，C=A V，
H=H0+C，prediction=H W_R+b。
雙向分支允許全部四格；causal_control 僅允許 j≤i，其他 A_ij=0。兩分支從同一組22參數開始，各自普通 SGD 一步，eta 在輸入中。

L=Σ_(i∈selected,d) |prediction_id−X_id|/(2|selected|)。
本例所有被計分 residual 都非零。g_prediction=sign(residual)/(2|selected|)，其他列為0。
g_R=H^T g_prediction；g_b=Σ_i g_prediction_i；
g_H=g_prediction W_R^T；
g_V=A^T g_H；g_A=g_H V^T；
g_S=A⊙[g_A−row_sum(A⊙g_A)]；
g_Q=g_S K/sqrt(2)；g_K=g_S^T Q/sqrt(2)；
g_WQ=H0^T g_Q，K/V 同理；
g_H0=g_H+g_Q W_Q^T+g_K W_K^T+g_V W_V^T；
g_E=X_m^T g_H0。
另列 g_masked_X=g_H0 E^T；輸入側 X 的 selected 格梯度為0。此 input gradient 把目標固定，目標側導數另列 −g_prediction。每個參數以 θ'=θ−eta g 更新；更新後重新完整 forward。

## J03：跨層 raw／softmax weighted sum

layers 為 L×T×D，此處3×2×2。所有 encoder layers 固定。兩分支開始時使用相同 α=weights。
raw_weights 直接訓練 α；
softmax_weights 訓練 a，初值 a=ln(weights)，α=softmax(a)。
m_t=Σ_l α_l H_lt，z_t=m_t·w+b，p_t=sigmoid(z_t)，
L=mean_t[log(1+exp(z_t))−y_t z_t]。
g_z=(p−y)/T；g_m=g_z w；g_w=m^T g_z；g_b=Σg_z；
g_α,l=Σ_td g_m,td H_ltd。
raw 直接用 g_α 更新；softmax 使用 g_a,l=α_l[g_α,l−Σ_r α_r g_α,r]。
g_H,l=α_l g_m 也列出供鏈式法則閱讀，encoder 本例凍結。
兩支路都同時更新混合參數、w、b，一步後重算全部機率與 loss。舊官方 downstream/model.py 確實提供兩個分支；論文只寫 learnable weighted sum，本例明列選用的參數化。

## J04：縮小的兩階段訓練

用完整可列出的 tanh encoder 觀察預訓練、凍結與微調：
z=XW+b，h=tanh(z)，reconstruction=hD+c。
預訓練用指定 selected 列的 L1 平均，每步更新 W,b,D,c 全部12個參數。X 為已給定的上下文描述向量，target 是另一份固定目標；它們的所有值在題幹列出。
g_prediction 在 selected 列為 sign(error)/(D_out×|selected|)，其餘為0；
g_D=h^Tg_prediction，g_c=Σg_prediction；
g_h=g_prediction D^T，g_z=g_h⊙(1−h²)，g_W=X^Tg_z，g_b=Σg_z。
default4步、custom5步，保留每步所有參數、activation、梯度與更新後 loss。

接著三支路用同一份新 binary head 初值與標籤：
frozen 使用預訓練後 W,b，僅更新 head w,c；
fine_tune 使用相同預訓練後 W,b，更新 W,b,w,c；
from_initial_encoder 使用預訓練前的 W,b，更新 W,b,w,c。
z_t=h_t·w+c，BCE 平均；所有支路同批資料、同 learning rate、同更新次數。default6步、custom7步。encoder 梯度即使凍結也列出其數學值，applied_gradients 的 W,b 明確為0。prediction 以 p≥.5 判1。逐步結果實際說明這組小輸入，不預設哪一支路必勝。

## J05：形狀、encoder參數、MAC與訓練時程

N 個輸入影格，D_in 維；堆疊後 n=floor(N/R)，寬 RD_in。
每層 Transformer：
Q/K/V與attention output共4H² weights、4H biases；
FFN共2HF weights、F+H biases；
兩個 LayerNorm 各 gain+bias，合計4H；
一層總數4H²+2HF+9H+F。
input projection為RD_in H+H，input LayerNorm為2H。
encoder總數=L×每層+projection+input norm；重建 head 與 downstream classifier 另計，此表計 encoder。
attention head寬H/heads；單頭score矩陣n²。
只數矩陣乘法的 multiply-accumulate：
每層4nH²（QKV/O）+2n²H（QK/AV）+2nHF（FFN），乘層數得總量。這個計數不計bias、softmax、LayerNorm與activation。

預訓練原文：總500k步，前7% warmup，peak4e−4。本例選連續分段直線表示：
w=total×warmup_fraction；
step≤w 時 lr=peak×step/w；
step>w 時 lr=peak×(total−step)/(total−w)。
custom改成1000步、10%warmup、peak.01，用來看相同公式。這是本例明列的連續時程約定。

## J06：原圖完整數字與標註預算

輸入 original 保存 p3Table1、p4Table2、p4Fig3的所有數字，以及原片720秒三任務表的一位小數，來源分別標示。
六個標註時數：[360,45,18,3.6,1.8,.36]；
每種方法六點 phone accuracy，另 BaseFT500 只有360h的88.2。
default baseline=Mel，custom=APC。
difference_pp=accuracy−baseline。
relative_error_reduction=(accuracy−baseline)/(100−baseline)，此欄輸出0–1比例。
所有六點 WS−Large、其算術平均、Base>Large的時數、原Table2各方法差值與最優項逐項列出。
跨預算比較使用明列的端點，標註時數比=360/.36=1000；預訓練兩者仍沿原研究360小時無標註語音設定。
