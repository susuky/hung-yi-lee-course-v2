from worked_common import *

META={
'V01':('IN：把每一列的平均與尺度算出來','instance-normalization','依時間平均、母體變異數與指定ε計算IN；再對每列施加給定正尺度與位移，分別用原ε與ε＝0重算並比較。'),
'V02':('從選碼一路算到換聲輸出','whole-vqvc-path','逐一計算來源、目標所有時間點到每個碼的平方距離，選碼後求C與S。算兩者自重建，再以C來源＋S目標轉換；用明列的線性解碼器產生輸出。'),
'V03':('三層latent loss，分母到底除什麼','losses-and-reductions','列出重建誤差、L1總和與平均；每層先求各時間點的平方向量norm，再沿時間平均。比較兩種重建reduction加上相同latent總和的結果。'),
'V04':('half-STE：把全部參數逐步更新','half-ste-in-code','沿本次官方程式的half-STE規則，同時更新U、碼本E、解碼器W與b。每步列出正規化搜尋碼本、全部距離、所選原始碼、前向結果、完整梯度與更新後參數，最後重新選碼並計算loss。'),
'V05':('三層編碼與解碼：尺寸和計算量一起追','three-resolution-shapes','逐層計算來源／目標形狀、S的形狀及廣播尺寸，再算每層距離數與平方座標差數。沿反方向完成三層上採樣，確認換聲輸出的時間長度。'),
'V06':('一個完整up-conv：三個GBlock、兩次殘差、最後串接','up-conv-details','使用三套明列卷積權重，把C＋S、skip GBlock、加上深層結果、時間重複與殘差GBlock、頻率殘差GBlock依序算完。保留每個卷積乘積、GroupNorm統計量、非線性與最終4×6陣列。'),
'V07':('把完整評估表轉成可比較的差額','content-probe-full-table','保留論文三組評估結果的原值。算20類的隨機參考值、各層C超出參考值的百分點、指定兩碼本的L1與身份分類變化，以及指定MOS兩欄的差額。'),
'V08':('重建都正確，換聲為何還會帶回來源身份','why-skip-can-leak','依明列C、S代數模型，對每個內容、來源身份與α計算自重建與換聲。列出換聲誤差、loss、對α的導數，再按固定分類規則計算淺層與深層probe結果。'),
}

def input_v01(x):
    return paras('陣列橫列是特徵、直欄是時間；索引從0起。')+matrix(x['V'],'V')+fields(x,[('eps','ε'),('affine_scale','各列正尺度a'),('affine_shift','各列位移b')],'IN輸入')

def norm_steps(y,name):
    return heading(name)+matrix(y['input'],'輸入')+pairs([('各列平均μ',y['mean']),('母體變異數',y['variance']),('sqrt(variance＋ε)',y['std_with_eps'])],name+'統計量')+matrix(y['centered'],'V−μ')+matrix(y['normalized'],'正規化結果N')+pairs([('N各列平均',y['normalized_mean']),('N各列母體變異數',y['normalized_variance'])],name+'正規化後統計量')

def steps_v01(x,y):
    return math(r'\mu_d=\frac1T\sum_tV_{dt},\quad \sigma_d^2=\frac1T\sum_t(V_{dt}-\mu_d)^2')+math(r'N_{dt}=\frac{V_{dt}-\mu_d}{\sqrt{\sigma_d^2+\epsilon}}')+norm_steps(y['original'],'1. 原始陣列')+norm_steps(y['affine'],'2. 先算aV＋b，再做IN')+matrix(y['normalized_difference'],'3. 改變前後的N差值')+pairs([('固定ε時最大絕對差',y['max_abs_difference_with_eps']),('ε＝0時最大絕對差',y['max_abs_difference_without_eps'])],'兩種ε的比較')+matrix(y['without_eps_original'],'ε＝0：原始V的結果')+matrix(y['without_eps_affine'],'ε＝0：aV＋b的結果')+paras('位移由減平均消去。ε＝0時，正尺度也由標準差抵消；固定正ε則留下一個可從上表讀出的尺度差。')

def input_v02(x):
    return paras('來源與目標各用自己的整句時間軸做IN。碼本每列是一個二維向量；距離同分時選索引較小的碼。本題線性解碼器明訂為D(Z)＝WZ＋b，讓輸出能逐格計算。')+matrix(x['source'],'來源V')+matrix(x['target'],'目標參考V')+matrix(x['codebook'],'共用碼本E')+matrix(x['decoder_W'],'解碼器W')+pairs([('解碼器b',x['decoder_b']),('ε',x['eps'])],'解碼設定')

def encode_steps(z,label):
    return norm_steps(z,label+' IN')+matrix(z['squared_distances'],label+'：每個時間點到所有碼的平方距離')+pairs([('選中碼索引',z['indices_zero_based'])],label+'選碼')+matrix(z['content'],label+'內容C')+matrix(z['raw_minus_content'],label+'原始V−C')+pairs([('沿時間平均的s',z['speaker'])],label+'說話人向量')+matrix(z['speaker_repeated'],label+'原長度廣播S')+matrix(z['sum_content_speaker'],label+'自重建輸入C＋S')

def steps_v02(x,y):
    return math(r'k_t=\arg\min_k\|N_t-E_k\|_2^2,\quad C_t=E_{k_t},\quad s=\frac1T\sum_t(V_t-C_t)')+encode_steps(y['source'],'1. 來源')+encode_steps(y['target'],'2. 目標')+heading('3. 把目標s放到來源時間軸')+matrix(y['target_speaker_on_source_timeline'],'目標s沿來源時間廣播')+matrix(y['conversion_latent'],'換聲輸入Z＝C來源＋S目標')+matrix(y['source_self_reconstruction'],'來源自重建D(C來源＋S來源)')+matrix(y['target_self_reconstruction'],'目標自重建D(C目標＋S目標)')+matrix(y['converted_decoder_output'],'換聲結果D(Z)')+fields(y,[('source_length','來源時間點'),('target_reference_length','目標參考時間點'),('output_length','換聲輸出時間點')],'輸出長度')+paras('最後一次矩陣乘法的每個輸出是W的一列與Z的一欄做內積，再加對應b。目標參考長度先被S的時間平均消去，輸出保留來源句子的時間位置。')

def input_v03(x):
    s=matrix(x['original'],'原頻譜X')+matrix(x['reconstruction'],'重建頻譜')+pairs([('三層共同權重λ',x['lambda'])],'損失權重')
    for i,(n,c)in enumerate(zip(x['normalized_layers'],x['quantized_layers'])):s+=matrix(n,f'第{i}層N')+matrix(c,f'第{i}層C')
    return s

def steps_v03(x,y):
    s=heading('1. 重建誤差先逐格取絕對值')+matrix(y['reconstruction_error'],'重建−原始')+matrix(y['absolute_error'],'每格絕對誤差')+fields(y,[('L1_sum_single_example','單一樣本L1總和'),('L1_mean_all_entries','所有格子的L1平均')],'兩種重建reduction')
    for i,z in enumerate(y['layers']):s+=heading(f'2.{i+1} 第{i}層latent')+matrix(z['difference'],'N−C')+matrix(z['squared_entries'],'每格平方')+fields(z,[('squared_norm_per_time','每個時間點先沿特徵加總'),('latent_mean_over_time','再沿時間平均'),('mean_over_all_entries','全部純量平方平均')],f'第{i}層分母')
    return s+math(r'L_i=\frac1{T_i}\sum_t\sum_d(N_{i,dt}-C_{i,dt})^2')+fields(y,[('sum_latent_layers','三層latent相加'),('lambda_times_latent','乘上λ'),('paper_norm_total','L1總和＋加權latent'),('mean_reconstruction_total','L1平均＋加權latent')],'3. 總損失')+paras('最後兩列只改重建項的分母，latent沿用同一套時間平均。把每項reduction寫出來，才能逐項對上論文的向量norm與程式的平均設定。')

def input_v04(x):
    s=paras('本例U採「時間×特徵」，E採「碼×特徵」，W採「輸出×特徵」。選碼時把E每列除以自己的norm，前向解碼則取選中碼的原始E值。Y是逐時間的固定目標。')
    for k,label in [('U','初始U'),('codebook','初始碼本E'),('W','初始W'),('b','初始b'),('Y','目標Y')]:s+=matrix(x[k],label)
    return s+fields(x,[('lambda','latent權重λ'),('lr','學習率η'),('steps','同時更新步數')],'更新設定')

def quantizer_trace(z):
    s=matrix(z['normalized_search_codebook'],'搜尋用的單位長度碼本')+matrix(z['squared_distances'],'全部平方距離')+pairs([('選中索引',z['indices_zero_based'])],'本步選碼')+matrix(z['selected_raw_codebook_vectors'],'取出的原始碼Q')+matrix(z['decoder_output'],'預測QWᵀ＋b')+matrix(z['decoder_error'],'預測−Y')+fields(z,[('reconstruction_half_mse','0.5×MSE重建'),('latent_mean_squared_error','mean((Q−U)²)'),('weighted_latent','λ×latent'),('total','總loss')],'本步loss')+matrix(z['decoder_output_gradient'],'gY＝(預測−Y)/(T×O)')+matrix(z['quantizer_output_gradient'],'gQ＝gY W')+matrix(z['selected_embedding_gradient_before_scatter'],'各時間點傳回所選E的梯度，尚未合併重複選碼')+update_table(z['before'],z['gradients'],z['after'],'所有參數的同時更新')
    return s

def steps_v04(x,y):
    count=len(list(flatten(y['training_trace'][0]['before'])))
    s=paras(f'這次共有{count}個可更新純量。重建項使用0.5×所有輸出格子的MSE，latent使用所有U格子的平方差平均。')+math(r'R=\frac1{2TO}\|QW^\top+b-Y\|_F^2,\quad L_{\rm latent}=\frac1{TD}\|Q-U\|_F^2')+math(r'g_U=\tfrac12g_Q+\frac{2\lambda}{TD}(U-Q)')+math(r'g_{E[k_t]}\mathrel{+}=\tfrac12g_{Q,t}+\frac{2\lambda}{TD}(Q_t-U_t)')+math(r'g_W=g_Y^\top Q,\quad g_b=\sum_tg_{Y,t},\quad \theta_{\rm new}=\theta-\eta g_\theta')+paras('解碼重建的梯度經half-STE各分一半；latent在這個平均式之前計算，所以沿U與選中E直接微分。若多個時間點選同一碼，先把它們對該列的梯度加起來，再更新一次。')
    s+=table(['步','選中碼','重建項','latent項','更新前總loss'],[[z['iteration'],vec(z['indices_zero_based']),num(z['reconstruction_half_mse']),num(z['latent_mean_squared_error']),num(z['total'])]for z in y['training_trace']],'每一步loss')
    for i,z in enumerate(y['training_trace']):
        part=quantizer_trace(z)
        s+=(heading('第1步：完整前向、反向與更新')+part)if i==0 else details(f'第{i+1}步：全部距離、梯度與更新',part)
    s+=heading('最後一輪更新後，再做一次前向')
    for k,v in y['final_parameters'].items():s+=matrix(v,'最終'+k)
    return s+pairs([('重新選到的碼',y['final_indices_zero_based']),('最後總loss',y['final_total'])],'最終評估')+matrix(y['final_decoder_output'],'最後解碼輸出')

def input_v05(x):return fields(x,[('mel_bins','輸入mel頻帶'),('source_frames','來源時間點'),('target_frames','目標參考時間點'),('hidden_channels','中間隱藏通道'),('codebook_size','每層碼本大小K'),('levels','層數')],'三層尺寸輸入')+paras('時間卷積kernel＝3、stride＝2、兩側padding各1；另一個stride＝1卷積把輸出特徵數減半。本題各層輸入長度都是偶數。')

def steps_v05(x,y):
    s=math(r'T_{\rm out}=\left\lfloor\frac{T+2-3}{2}\right\rfloor+1,\quad D_{\rm out}=D/2')+table(['層','來源C','目標C','目標S','轉換時S廣播','距離個數T來源K','平方座標差T來源KD'],[[z['layer'],vec(z['source_content_shape']),vec(z['target_content_shape']),vec(z['speaker_vector_shape']),vec(z['speaker_broadcast_for_conversion']),z['source_code_distances'],z['source_squared_coordinate_differences']]for z in y['encoder_layers']],'編碼各層完整尺寸與距離工作量')+table(['解碼層','輸入','時間重複後','頻率串接後'],[[z['layer'],vec(z['input_shape']),vec(z['after_time_upsampling']),vec(z['after_frequency_concatenation'])]for z in y['decoder_layers']],'由深到淺的解碼尺寸')+fields(y,[('source_distance_total','全部距離個數'),('target_reference_deepest_frames','目標參考在最深層的時間點'),('final_conversion_shape','最後換聲輸出')],'最終尺寸')
    return s+paras('每層比較K個碼時，一個距離先沿D個特徵加總，所以「距離個數」與「平方座標差個數」有一個D倍的差距。換聲解碼的時間軸沿來源走，各層目標S先平均再廣播。')

def block_input(a,label):
    s=heading(label)
    for key in ['w1','w2']:
        for o,weight in enumerate(a[key]):s+=matrix(weight,key+f'：輸出通道{o}，橫列輸入通道、直欄kernel位置')
    return s+fields(a,[('b1','第一卷積bias'),('b2','第二卷積bias'),('groups','GroupNorm群數'),('eps','ε'),('gamma','GN各通道γ'),('beta','GN各通道β'),('negative_slope','LeakyReLU負側斜率')],label+'參數')

def input_v06(x):
    s=paras('本例特徵在橫列、時間在直欄，數值陣列把低頻帶放在前面。三個GBlock各用自己的權重。卷積採cross-correlation：kernel依原順序對齊視窗，不反轉；stride＝1、兩側各補一個0。')+matrix(x['content'],'本層C')+pairs([('本層s',x['speaker'])],'本層身份')+matrix(x['previous'],'深層解碼結果')
    for k,n in [('skip_block','Gskip'),('time_residual_block','Gtime'),('frequency_block','Gfreq')]:s+=details(n+'的全部權重',block_input(x[k],n))
    return s

def conv_terms(rows,title):
    s=''
    for z in rows:
        s+=heading('時間位置'+str(z['time']))+matrix(z['window'],'補零後取出的輸入視窗')
        for o,arr in enumerate(z['weighted_terms']):s+=matrix(arr,f'輸出通道{o}：每個輸入通道×kernel的乘積')
        s+=pairs([('各輸出通道先加總，尚未加bias',z['sum_before_bias'])],'卷積乘積加總')
    return details(title,s)

def gblock_steps(z,label):
    return heading(label)+matrix(z['input'],'輸入')+matrix(z['first_conv'],'第一卷積輸出，已加bias')+conv_terms(z['first_conv_terms'],label+'：第一卷積全部乘積')+pairs([('群組平均',z['group_means']),('群組母體變異數',z['group_variances'])],label+' GN統計量')+matrix(z['normalized'],'群組正規化')+matrix(z['after_affine'],'逐通道γN＋β')+matrix(z['after_leaky_relu'],'LeakyReLU後')+matrix(z['second_conv'],'第二卷積輸出，已加bias')+conv_terms(z['second_conv_terms'],label+'：第二卷積全部乘積')

def steps_v06(x,y):
    s=paras('每個GBlock先由2通道卷成4通道。GroupNorm分兩組，每組2通道，統計量涵蓋同組所有時間位置。接著套逐通道γ、β，負值乘0.01，最後再卷回2通道。')+math(r'A=C+s,\quad D=G_{\rm skip}(A)+P')+math(r'T=\operatorname{repeat}_2(D),\quad R=T+G_{\rm time}(T)')+math(r'H=R+G_{\rm freq}(R),\quad Y=\operatorname{concat}(R,H)')+matrix(y['content_plus_speaker'],'1. C＋S')+gblock_steps(y['skip_GBlock'],'2. Gskip')+matrix(y['add_previous_decoder'],'3. 加上深層解碼結果')+matrix(y['time_duplicated'],'4. 每個時間欄重複兩次')+gblock_steps(y['time_residual_GBlock'],'5. Gtime')+matrix(y['time_residual_output'],'6. T＋Gtime(T)')+gblock_steps(y['frequency_GBlock'],'7. Gfreq')+matrix(y['high_band_residual'],'8. R＋Gfreq(R)')+matrix(y['concatenated_low_then_high'],'9. 沿頻率串接[R,H]')+pairs([('輸出尺寸',y['output_shape'])],'最終形狀')
    return s

def input_v07(x):
    return table(['模型','C₀身份%','C₁身份%','C₂身份%','L1'],[[cell(v)for v in r]for r in x['content_table']],'完整內容probe與重建表')+table(['模型','S₀身份%','S₁身份%','S₂身份%'],[[cell(v)for v in r]for r in x['speaker_table']],'完整說話人probe表')+table(['模型','自然度MOS','相似度MOS'],[[cell(v)for v in r]for r in x['mos_table']],'完整主觀評估表')+fields(x,[('classes','平衡類別數'),('compare_codes','小碼本→大碼本'),('mos_proposed','MOS新模型列'),('mos_baseline','MOS比較列')],'比較設定')+paras('U表示unseen，S表示seen；原表沒有的額外層以「—」保留。改參數版更換比較列，論文原數值保持一致。')

def steps_v07(x,y):
    s=table(['模型','隨機參考%','C₀高出百分點','C₁高出百分點','C₂高出百分點','L1'],[[z['model'],num(z['chance_accuracy_percent']),*[num(v)for v in z['content_excess_percentage_points']],num(z['reconstruction_l1'])]for z in y['all_content_comparisons']],'每個C的身份分類與5%參考值')
    s+=fields(y,[('selected_codebooks','這次碼本比較'),('speaker_accuracy_increase_percentage_points','C身份分類：大−小，三層百分點'),('absolute_reconstruction_drop','L1：小−大'),('relative_reconstruction_drop_percent','L1相對下降%，以小碼本L1作分母'),('Q64_vs_INonly_content_reduction_points','C身份分類：IN-only−Q64'),('Q64_vs_INonly_speaker_change_points','S身份分類：Q64−IN-only')],'碼本與分支比較')
    return s+fields(y,[('selected_MOS_comparison','MOS新模型−比較列'),('naturalness_MOS_difference','自然度差，分'),('similarity_MOS_difference','相似度差，分'),('proposed_seen_minus_unseen','Proposed seen−unseen：自然度、相似度')],'主觀評分差額')+paras('所有身份分類差額以百分點計。L1相對下降才額外除以比較起點並乘100；MOS保持五分量表的分數差。')

def input_v08(x):
    return fields(x,[('contents','內容c'),('speaker_ids','平衡來源身份a'),('alphas','α清單')],'代數例輸入')+paras('每個a的目標固定b＝−a，解碼器直接相加兩條路。淺層C＝[c,αa]，深層C＝[c,0]，來源S＝[0,(1−α)a]，目標S＝[0,(1−α)b]。固定probe以身份座標≥0預測＋1，否則預測−1。')

def steps_v08(x,y):
    s=math(r'C+S_a=[c,a],\quad C+S_b=[c,\alpha a+(1-\alpha)b]')+math(r'e=[0,\alpha(a-b)],\quad L_{\rm swap}=\tfrac12\alpha^2(a-b)^2')+math(r'\frac{\partial L_{\rm swap}}{\partial\alpha}=\alpha(a-b)^2,\quad L_{\rm self}=0')
    s+=table(['α','c','a→b','淺層C','深層C','來源S','目標S','自重建','自重建L1'],[[num(z['alpha']),num(z['content']),str(z['source_speaker'])+'→'+str(z['target_speaker']),vec(z['shallow_C']),vec(z['deep_C']),vec(z['source_S']),vec(z['target_S']),vec(z['self_reconstruction']),num(z['self_L1'])]for z in y['per_example']],'每個組合的分支與自重建')
    s+=table(['α','c','a','轉換輸出','目標','誤差','半平方loss','dLswap/dα','dLself/dα','淺層probe','深層probe'],[[num(z['alpha']),num(z['content']),z['source_speaker'],vec(z['conversion']),vec(z['desired_conversion']),vec(z['conversion_error']),num(z['conversion_half_squared_error']),num(z['d_conversion_loss_d_alpha']),num(z['d_self_loss_d_alpha']),z['shallow_fixed_probe_prediction'],z['deep_fixed_probe_prediction']]for z in y['per_example']],'每個組合的換聲、梯度與固定probe')
    return s+table(['α','自重建L1平均','換聲半平方loss平均','淺層probe%','深層probe%'],[[num(z[k])for k in ['alpha','self_L1_mean','conversion_half_squared_error_mean','shallow_fixed_probe_accuracy_percent','deep_fixed_probe_accuracy_percent']]for z in y['per_alpha']],'依α整理')+paras('α提高時，來源身份逐漸移到C，S仍能配合把自己的錄音重建完整。換成另一個人的S後，誤差α(a−b)才顯現。這裡的probe使用題目明訂的規則；V07保留論文實際訓練分類器的結果。')

INPUT={f'V{i:02d}':globals()[f'input_v{i:02d}']for i in range(1,9)}
STEPS={f'V{i:02d}':globals()[f'steps_v{i:02d}']for i in range(1,9)}
