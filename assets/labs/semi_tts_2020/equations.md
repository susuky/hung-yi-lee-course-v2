# 半監督多說話者 TTS：六組計算約定

索引從 0 起算，向量與矩陣完整保存在 inputs-default.json、inputs-custom.json。所有 log 為自然對數。Notebook 使用 NumPy 的 float64；顯示表保留 10 位有效數字，JSON 保存完整計算值。

## T01：距離與機率

原論文 Eq.2 使用 d_tv=||h_t−e_v||₂；作者程式 neg_batch_l2 使用 d_tv=||h_t−e_v||₂²。兩個版本分別計算 z_tv=−τd_tv，P=softmax(z)。指定逐影格目標 y_t 時，L=−(1/T)Σ_t log P_t,y_t，g_z=(P−onehot(y))/T。

平方距離的 g_h,t=−2τΣ_v g_z,tv(h_t−e_v)，g_e,v=2τΣ_t g_z,tv(h_t−e_v)。L2 距離版本把 2(h−e) 改為 (h−e)/||h−e||₂。本例各距離非零。H、E 均以 θ_new=θ−ηg 更新。

## T02：CTC

B(π) 先合併相鄰重複，再移除 blank=0。P(Y|H)=Σ_{B(π)=Y}∏_t P_t,πt。例題用單一序列的 L=−log P(Y|H)，未除目標長度；原碼 torch.nn.CTCLoss() 的預設 mean reduction 會依目標長度正規化，再平均 batch。

擴展標籤為 blank,y₁,blank,...,y_S,blank。α(t,s) 包含當格 emission；β(t,s) 只含其後 emission，最後一格的兩個合法終止狀態設成 1。留在同狀態、前進一狀態皆可；跨兩狀態須新標籤非 blank，且與原標籤不同。state posterior=αβ/P(Y|H)，同符號的狀態相加得到 posterior_t,v。g_z=P−posterior，再沿平方距離回到 H、E。

全部 3⁴=81 路徑與 dynamic program 使用同一個機率定義；自訂版 target=[G,G] 檢查重複音素需要 blank 分隔的情況。

## T03：直通量化與分段

前向 k_t=argmax P_t，z_t=e_kt。梯度規則沿公開程式 z=h+e_k−sg(h)：g_h=g_z，選中的碼本列累加 g_z。argmax ID 固定作路由；這是 ST surrogate 的反向定義。

原碼在 ID 改變或 t−start>max_frames_per_phn 時切分；blank 區段跳過。預設 max=3 時長區段保留四格。Q_j=mean(z_t,t∈segment_j)。g_z,t=g_Q,j/segment_length。decoder P=QW+b，L=mean((P−target)²)，g_P=2(P−target)/元素數；g_W=Qᵀg_P，g_b=Σ_tg_P，g_Q=g_PWᵀ。H、E、W、b 全部更新一次。encoder_gradient_without_identity_st 為移除 encoder 直通項的對照。

## T04：說話者 affine

u=Wγs+bγ，γ=ReLU(u)，β=Wβs+bβ，C=M−β，A=C⊙γ，P=AU+c。L 使用所有輸出元素的平均 MSE。g_P=2(P−target)/元素數，g_U=Aᵀg_P，g_c=Σ_tg_P，g_A=g_PUᵀ。

g_M=g_A⊙γ；g_γ=Σ_tg_A⊙C；g_β=−Σ_tg_A⊙γ；g_u=g_γ⊙1[u>0]。g_Wγ=g_u sᵀ、g_bγ=g_u，g_Wβ=g_βsᵀ、g_bβ=g_β，g_s=Wγᵀg_u+Wβᵀg_β。M 是固定輸入，g_M 供上游使用；其餘七種參數更新一次。

## T05：三目標與逐次更新

小型 encoder H=XWenc+benc。碼本選擇、CTC 和 ST 沿前述規則。decoder P=Q_expanded D+bdec+speaker。Q_expanded 依 duration_index=[0,0,1,1] 展開；原論文完整模型用 Tacotron attention 學習對齊，此題固定對齊以列清全部更新。

配對文字查 E 得 Q_pair；無配對錄音經 encoder、量化、分段得 Q_unpair。L=L_CTC+L_TTS+λL_rec；TTS 與 rec 各自以全部四格、兩維的 MSE 平均。分別算三份參數梯度，再合成 g=g_CTC+g_TTS+λg_rec。四個分支共用同一初值，比較兩個 λ 與重建 encoder 直通路徑的開／關。關閉只把重建對 Wenc、benc 的梯度設零，其他路徑照算。每次更新後重新做 forward，記錄所有參數、梯度、預測與 loss。

頻譜差分另算 L_spec=mean((P−X)²)+w·mean((ΔP−ΔX)²)，ΔP_t=P_{t+1}−P_t。差分梯度正加到後一格、負加到前一格。預設 w=0.5，對應作者 Mel loss；自訂 w=1。

原碼 separate_postnet=True 時，linear spectrogram postnet 從 mel.detach() 開始，linear loss 更新該 postnet；Mel loss 更新前端合成支路。原碼 training loop 以偶數步加入無配對語音，本題每步計算三分量以展示各路徑。

## T06：實驗數值

研究值取 ISCA 正式論文 Table 1 全 14 列。影片全監督 MOS=3.55±0.038 與論文 b2=3.59±0.066 分開保存。MOS 差=new−baseline；CER_drop_pp=baseline_CER−new_CER；relative_CER_reduction=CER_drop_pp/baseline_CER。MOS 區間為原平均±原95%CI；不以區間重疊替代差值檢定。

CER=(替換+刪除+插入)/正確字元數。DP 邊界為 0..N、0..M，內格取刪除、插入、替換／相符的最小成本；回溯優先採對角，再刪除、插入，以固定列出一條最短編輯序列。

SNR=10log10(P_s/P_n)，功率為樣本平方平均。指定 dB 後，原噪音乘 a=sqrt(P_s/(P_n·10^(dB/10)))，混合 x=s+a·n；結果另列實測 SNR。平均每位配對秒數=paired_hours×3600/paired_speakers。
