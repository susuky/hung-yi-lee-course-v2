from worked_common import *

META={
'W01':('小型共享flow：正向、逆向與14個參數的更新','inside-flow-transform','兩層flow共用六個coupling參數，各有自己的2×2混合矩陣。逐層算出前向、log determinant、完整高斯NLL與逆運算，再以每向量平均NLL更新全部14個參數。'),
'W02':('樣本分組、即時門檻與真正等待時間','real-time-in-seconds','把同一段樣本排成g8與g20並還原；用論文完整速度表，計算每種模型、CPU／GPU、兩種取樣率的生成時間。再算參數量、記憶體與速度的指定比例。'),
'W03':('一段錄音的每個STFT視窗放在哪裡','baseline-three-windows','使用完整視窗、不做邊界padding或置中。對22.05 kHz、44.1 kHz參數加倍、44.1 kHz參數保留三種設定，列出所有視窗位置、毫秒範圍與頻率格距。'),
'W04':('兩個解析度的頻譜損失，一路微分回波形','log-magnitude-and-mel','用明列波形、periodic Hann與DFT矩陣，計算兩個解析度的SC、log magnitude與小型三角頻帶log項。列出所有頻譜與每一格梯度，最後沿重疊視窗加回原波形。'),
'W05':('flow與後濾器一起學：逐步追兩條梯度','two-gradient-paths','從相同五個參數出發，各跑九步n＝3與n＝1。每步計算資料路徑、反向flow、三tap後濾器與頻譜項；分別列出兩條flow梯度、後濾器梯度、完整更新與最後波形。'),
'W06':('把三張評估表的分數、區間與排名讀清楚','quality-22k-full-table','保留22.05 kHz、44.1 kHz與Tacotron 2三份結果。以平均±半寬算各列區間；排序22.05 kHz的八個生成模型，並計算指定同實驗比較的MOS／MCD差額。'),
}

def input_w01(x):
    s=paras('每筆輸入是二維直行向量；表格一列放一筆樣本。兩層共用p₀…p₅，s＝p₀v₀＋p₁c＋p₂，t＝p₃v₀＋p₄c＋p₅。每層先以W混合，再輸出[v₀,v₁exp(s)＋t]。')+matrix(x['x'],'真實輸入x')+fields(x,[('condition','每筆條件c'),('shared','共用p'),('sigma','高斯σ'),('lr','學習率η'),('steps','更新步數')],'小型flow設定')
    for i,w in enumerate(x['mixing']):s+=matrix(w,f'第{i}層W')
    return s

def flow_forward_steps(z,label):
    s=heading(label)
    for a in z['layers']:
        s+=heading('flow層'+str(a['layer']))+matrix(a['input'],'輸入h')+matrix(a['mixing_matrix'],'混合矩陣W')+matrix(a['mixed'],'混合後v＝Wh')+fields(a,[('log_scale','s'),('shift','t'),('exp_scale','exp(s)'),('determinant','det W'),('log_abs_mixing_determinant','ln|det W|'),('log_abs_layer_determinant','每筆ln|det W|＋s')],'本層縮放與體積')+matrix(a['output'],'本層輸出')
    s+=matrix(z['z'],'最後z')+fields(z,[('gaussian_nll_per_vector','每筆完整高斯NLL'),('total_log_abs_determinant_per_vector','每筆總log determinant'),('nll_per_vector','每筆高斯NLL−log determinant'),('mean_nll_per_vector','按向量平均NLL：訓練目標'),('mean_nll_per_coordinate','另外再除以二維的數值')],'似然完整加總')
    inv=''
    for a in z['inverse_layers']:
        inv+=heading('回走層'+str(a['layer']))+matrix(a['input'],'反向輸入')+fields(a,[('log_scale','由保留座標重算s'),('shift','重算t')],'反向coupling條件')+matrix(a['undo_coupling'],'先還原coupling')+matrix(a['inverse_mixing_matrix'],'再用W逆矩陣')+matrix(a['output'],'本層還原輸出')
    return s+details('依逆序還原兩層',inv)+matrix(z['recovered_x'],'還原的x')+pairs([('最大還原差',z['max_inverse_error'])],'逆運算結果')

def flow_back_steps(g):
    s=''
    for z in g['backward_layers']:
        s+=heading('反向傳播層'+str(z['layer']))+matrix(z['output_gradient'],'接到的輸出梯度')+fields(z,[('log_scale_gradient','gs：含−1/B'),('shift_gradient','gt'),('shared_parameter_contribution','本層對共用六參數的貢獻')],'coupling梯度')+matrix(z['mixed_gradient'],'gv')+matrix(z['mixing_gradient'],'gW：含−W⁻ᵀ')+matrix(z['input_gradient'],'傳回上一層的梯度')
    return s+fields(g,[('shared','兩層累積後的共用梯度')],'共用參數相加')+matrix(g['input'],'對初始x的梯度')

def steps_w01(x,y):
    b=len(x['x'])
    s=paras(f'共有B＝{b}筆向量。每筆高斯負log密度包含二維常數2ln(σ√(2π))；再扣兩層log determinant，最後只除以B。6個共享參數加兩張2×2矩陣，共14個可更新純量。')+math(r'L=\frac1B\sum_b\left[\frac{\|z_b\|_2^2}{2\sigma^2}+2\ln(\sigma\sqrt{2\pi})-\sum_\ell(\ln|\det W_\ell|+s_{\ell b})\right]')+math(r'g_s=g_{{\rm out},1}v_1e^s-1/B,\quad g_t=g_{{\rm out},1}')+math(r'g_{v_0}=g_{{\rm out},0}+p_0g_s+p_3g_t,\quad g_{v_1}=g_{{\rm out},1}e^s')+math(r'g_W=g_v^\top h-W^{-\top},\quad g_h=g_vW')+paras('這裡g_v與h以「樣本×座標」陣列寫出，所以矩陣式為g_vᵀh。每一層對共享p的梯度都要加到同一個總和，再一起更新。')
    s+=table(['步','更新前平均NLL'],[[z['iteration'],num(z['forward']['mean_nll_per_vector'])]for z in y['training_trace']],'flow每步目標')
    for i,z in enumerate(y['training_trace']):
        part=flow_forward_steps(z['forward'],'完整前向')+flow_back_steps(z['gradients'])+update_table({'p':z['shared_before'],'W':z['mixing_before']},{'p':z['gradients']['shared'],'W':z['gradients']['mixing']},{'p':z['shared_after'],'W':z['mixing_after']},'14個參數同時更新')
        s+=heading('第1步')+part if i==0 else details(f'第{i+1}步完整計算',part)
    return s+flow_forward_steps(y['final_forward'],'全部更新後的前向與逆向')+pairs([('最後共用p',y['final_shared'])],'最終共享參數')+''.join(matrix(w,f'最終W{i}')for i,w in enumerate(y['final_mixing']))

def input_w02(x):
    return fields(x,[('waveform_samples','連續音訊樣本'),('group_sizes','分組大小'),('sampling_rates','取樣率Hz'),('utterance_seconds','要生成的音訊秒數')],'分組與時長輸入')+table(['模型','參數M','訓練GB','天數','CPU kHz','GPU kHz'],[[r['model'],*[num(r[k])for k in ['parameters_M','memory_GB','days','CPU_kHz','GPU_kHz']]]for r in x['paper_benchmarks']],'論文表2原值')+paras('原片PWG記憶體欄是'+num(x['lecture_PWG_memory_GB'])+' GB；上表按論文保留14.4 GB。表中的「—」保持原資料沒有列出的項目。')

def steps_w02(x,y):
    s=heading('1. 每g個相鄰樣本放成一個時間欄')
    for z in y['grouped_waveforms']:s+=matrix(z['channel_by_time'],'g＝'+str(z['group_size']))+fields(z,[('shape','通道×時間'),('ungrouped','先走時間欄、再走通道還原')],'分組與還原')
    s+=pairs([('g20相對g8的時間位置減少%',y['group20_time_position_reduction_percent'])],'時間欄數')+heading('2. 速度先換成樣本／秒')+math(r'\rho=\frac{1000v_{\rm kHz}}{f_s},\quad T_{\rm wait}=\frac{T_{\rm audio}f_s}{1000v_{\rm kHz}}')
    s+=table(['模型','裝置','取樣率Hz','速度kHz','音訊秒','樣本數','等待秒','音訊秒／等待秒','達即時'],[[z['model'],z['device'],z['sample_rate'],num(z['output_kHz']),num(z['audio_seconds']),num(z['samples_to_generate']),num(z['seconds_to_generate']),num(z['audio_seconds_per_wall_second']),num(z['real_time'])]for z in y['timing_scenarios']],'所有模型與裝置的等待時間')
    return s+fields(y,[('wg_fraction_of_waveglow_parameters','WG參數／WaveGlow參數'),('waveglow_to_wg_parameter_ratio','WaveGlow參數／WG參數'),('wg_vs_pwg_memory_reduction_percent','PWG→WG記憶體減少%'),('g20_vs_wg_memory_reduction_percent','WG→g20記憶體減少%'),('g20_vs_wg_parameter_increase_percent','WG→g20參數增加%'),('g20_vs_wg_CPU_speed_ratio','g20／WG的CPU速度比'),('g20_vs_wg_GPU_speed_ratio','g20／WG的GPU速度比'),('pwg_memory_paper_minus_lecture_GB','論文−影片的PWG GB差')],'3. 逐項資源比例')+paras('每個相對變化的分母都取箭頭前的模型。ρ≥1表示每秒能生成至少一秒音訊；同一輸出速度接到更高取樣率時，ρ會下降。')

def input_w03(x):return fields(x,[('base_samples','22.05 kHz樣本數N'),('base_sample_rate','基準fs'),('base_fft','基準FFT'),('base_hop','基準hop'),('base_window','基準window')],'視窗設定')+paras('第二組把樣本數、取樣率、FFT、hop、window全部乘2；第三組只把樣本數與取樣率乘2。每個完整window內的值在做DFT前補零到FFT長度。')

def steps_w03(x,y):
    s=math(r'N_{\rm frames}=\left\lfloor\frac{N-W}{H}\right\rfloor+1,\quad \Delta f=f_s/F')+math(r'T_W=1000W/f_s\ {\rm ms},\quad T_H=1000H/f_s\ {\rm ms}')
    s+=table(['配置','樣本數','fs','總長ms','FFT','window','hop','window ms','hop ms','bin Hz','單邊bins','Nyquist Hz','窗數'],[[z['name'],*[num(z[k])for k in ['samples','sample_rate','duration_ms','fft_size','window_length','hop','window_ms','hop_ms','fft_bin_spacing_Hz','one_sided_bins','Nyquist_Hz','frame_count']]]for z in y['layouts']],'三種配置的完整尺度')
    for z in y['layouts']:s+=heading(z['name']+'：每個視窗')+table(['窗','起點0起算','結尾不含','第一樣本1起算','最後樣本1起算','起點ms','結尾ms'],[[num(r[k])for k in ['frame','start_zero_based','end_exclusive','first_sample_one_based','last_sample_one_based','start_ms','end_ms']]for r in z['frames']],z['name']+'全部視窗')
    return s+fields(y,[('same_duration_error_ms','高取樣率與基準的總長差ms'),('fixed_sample_window_duration_ratio','w800的window時長／基準'),('fixed_sample_hop_duration_ratio','w800的hop時長／基準'),('fixed_sample_bin_spacing_ratio','w800的頻率格距／基準'),('finite_clip_frame_count_ratio','這段有限長錄音的窗數比')],'尺度比例')+paras('這裡的窗數比依有限長錄音的兩端位置計算。視窗毫秒數、hop毫秒數與頻率格距則直接由各自公式決定。')

def spectral_input(x):
    s=fields(x,[('target','目標波形x'),('predicted','預測波形ŷ'),('log_eps','log用ε')],'頻譜輸入')+paras('窗函數用periodic Hann：w[q]＝0.5−0.5cos(2πq/L)。只取完整視窗。DFT不除以FFT長度，不做單邊能量加倍；以下小型三角權重明列每一格，作為頻帶加權的教學模型。')
    for i,r in enumerate(x['resolutions']):s+=fields(r,[('window_length','window L'),('hop','hop H'),('fft_size','FFT F')],f'解析度{i}')+matrix(r['mel_weights'],f'解析度{i}的三角頻帶權重')
    return s
def input_w04(x):return spectral_input(x)

def spectrum_steps(z,title):
    return heading(title)+fields(z,[('starts','各窗0起算起點'),('periodic_hann','periodic Hann')],title+'視窗')+matrix(z['frames'],'各欄一個完整視窗')+matrix(z['windowed_frames'],'逐點乘Hann')+matrix(z['DFT_real'],'DFT矩陣實部')+matrix(z['DFT_imag'],'DFT矩陣虛部')+matrix(z['spectrum_real'],'DFT結果實部')+matrix(z['spectrum_imag'],'DFT結果虛部')+matrix(z['magnitude'],'magnitude＝sqrt(real²＋imag²)')+matrix(z['mel_magnitude'],'三角頻帶權重×magnitude')

def spectral_steps(y):
    s=''
    for i,z in enumerate(y['resolutions']):
        s+=heading('解析度'+str(i))+spectrum_steps(z['target'],'目標頻譜A')+spectrum_steps(z['predicted'],'生成頻譜B')+matrix(z['magnitude_difference'],'B−A')+fields(z,[('target_Frobenius_norm','‖A‖F'),('difference_Frobenius_norm','‖B−A‖F'),('spectral_convergence','SC比值')],'SC')+matrix(z['log_magnitude_difference'],'log(B＋ε)−log(A＋ε)')+matrix(z['log_mel_difference'],'log(MB＋ε)−log(MA＋ε)')+fields(z,[('mean_absolute_log_magnitude','一般頻譜log絕對差平均'),('mean_absolute_log_mel','三角頻帶log絕對差平均'),('resolution_loss','本解析度三項相加')],'解析度loss')+matrix(z['SC_magnitude_gradient'],'SC對B的梯度')+matrix(z['log_magnitude_gradient'],'log magnitude對B的梯度')+matrix(z['log_mel_magnitude_gradient'],'經三角頻帶權重傳回B的梯度')+matrix(z['total_magnitude_gradient'],'三項相加的gB')+matrix(z['window_waveform_gradients'],'每一窗傳回的局部波形梯度')+pairs([('重疊加總回原時間軸',z['waveform_gradient'])],'此解析度波形梯度')
    return s+fields(y,[('multi_resolution_loss','兩解析度loss平均'),('waveform_gradient','兩解析度波形梯度平均')],'最後Ls與波形梯度')

def steps_w04(x,y):
    return math(r'Z_{kt}=\sum_{q=0}^{L-1}x_{tH+q}w_qe^{-i2\pi kq/F},\quad A=|Z_x|,\ B=|Z_{\hat x}|')+math(r'L_{\rm sc}=\frac{\|B-A\|_F}{\|A\|_F}')+math(r'L_{\rm log}=\operatorname{mean}|\log(B+\epsilon)-\log(A+\epsilon)|')+paras('三角頻帶先左乘權重矩陣，再做同樣的log絕對差平均。三項先在同一解析度相加，最後對兩個解析度取平均。N_B是陣列B的純量個數，N_MB是頻帶陣列MB的純量個數；兩者分別對應各自的mean。')+math(r'g_{B,\rm sc}=\frac{B-A}{\|A\|_F\|B-A\|_F}')+math(r'g_{B,\rm log}=\frac{\operatorname{sign}(\log(B+\epsilon)-\log(A+\epsilon))}{N_B(B+\epsilon)}')+math(r'g_{B,\rm band}=M^\top\frac{\operatorname{sign}(\log(MB+\epsilon)-\log(MA+\epsilon))}{N_{MB}(MB+\epsilon)}')+math(r'g_{x,q}=w_q\sum_k g_{B,k}\operatorname{Re}\left(\frac{\overline{Z_k}}{|Z_k|}e^{-i2\pi kq/F}\right)')+paras('最後一式先對每窗計算；同一音訊樣本出現在多個窗時，把各窗對它的梯度加起來，再除以解析度數2。')+spectral_steps(y)

def input_w05(x):
    s=fields(x,[('target','真實波形x'),('prior_noise','固定高斯樣本u'),('sigma','高斯σ'),('lambda','Lz權重λ'),('lr','學習率η'),('steps','總步數'),('loss_intervals','Ls的兩種間隔'),('log_eps','log用ε')],'聯合訓練輸入')+pairs(list(x['initial'].items()),'五個初始參數')+paras('flow逐樣本計z＝exp(a)x＋b。生成時反過來v＝(u−b)exp(−a)，再加三tap殘差卷積：ŷ[t]＝v[t]＋Σq k[q]v[t＋q−1]，越界值補0。每種排程都從相同初值重新開始。')
    for i,r in enumerate(x['resolutions']):s+=fields(r,[('window_length','window'),('hop','hop'),('fft_size','FFT')],f'解析度{i}')+matrix(r['mel_weights'],f'解析度{i}三角頻帶權重')
    return s+paras('Ls沿用W04的完整定義：periodic Hann窗w[q]＝0.5−0.5cos(2πq/L)，只取完整視窗；DFT不除以FFT長度，單邊頻譜不加倍。每個解析度把‖B−A‖F／‖A‖F、log magnitude逐格絕對差平均、三角頻帶log逐格絕對差平均相加，再對兩個解析度取平均。A是目標magnitude，B是生成magnitude，log的每個輸入都先加表列ε。步數從1起算，僅step能被n整除時把Ls加入目標；Lz每步都參與。')

def joint_trace(z,x,full_spectrum=False):
    s=fields(z,[('spectral_active','本步Ls啟用'),('scale','exp(a)'),('real_forward_z','真實資料轉成z'),('real_NLL_terms','每個樣本完整NLL'),('Lz','資料NLL平均'),('inverse_flow_output','生成方向的v')],'本步兩條flow路徑')+matrix(z['postfilter_windows'],'三tap每個輸出位置的補零視窗')+fields(z,[('postfilter_convolution','視窗內積k'),('generated_waveform','v＋卷積的完整波形'),('Ls_evaluated','本波形的頻譜loss'),('Ls_in_objective','本步放進目標的頻譜項'),('objective','本步λLz＋active×Ls'),('output_gradient_in_objective','本步對ŷ的梯度'),('inverse_output_gradient','經殘差卷積傳回v的梯度')],'生成路徑與目標')
    s+=table(['flow參數','資料路徑原梯度','生成路徑梯度','加權後總梯度'],[[k,num(z['flow_data_gradients'][k]),num(z['flow_generation_gradients'][k]),num(z['gradients'][k])]for k in ['log_scale','shift']],'兩條flow梯度的合流')+update_table(z['before'],z['gradients'],z['after'],'本步全部五個參數更新')
    if full_spectrum:s+=details('本步兩個解析度的全部STFT、loss與梯度',spectral_steps(z['spectral_detail']))
    return s

def steps_w05(x,y):
    s=math(r'L_z=\operatorname{mean}\left[\frac{z^2}{2\sigma^2}+\ln(\sigma\sqrt{2\pi})-a\right]')+math(r'\frac{\partial L_z}{\partial a}=\operatorname{mean}\frac{ze^ax}{\sigma^2}-1,\quad \frac{\partial L_z}{\partial b}=\operatorname{mean}\frac z{\sigma^2}')+math(r'g_k=\mathrm{windows}^\top g_{\hat x},\quad g_{v}=g_{\hat x}+\mathrm{ConvBackward}(g_{\hat x},k)')+math(r'\frac{\partial L_s}{\partial a}=-g_v^\top v,\quad \frac{\partial L_s}{\partial b}=-e^{-a}\sum_t g_{v,t}')+paras('總flow梯度是λ×資料路徑梯度＋生成路徑梯度。後濾器k接生成路徑；Ls未啟用時，該步的生成梯度為0。表中仍列出當時波形的Ls值，方便比較波形變化，另用「本步放進目標」一欄指出真正參與更新的值。')
    for schedule in y['schedules']:
        n=schedule['spectral_every_n_steps'];s+=heading('每'+str(n)+'步啟用Ls')+pairs([('啟用步數',schedule['spectral_update_steps'])],'排程')
        s+=table(['步','Ls啟用','Lz','當時Ls','本步Ls項','本步總目標'],[[z['iteration'],num(z['spectral_active']),num(z['Lz']),num(z['Ls_evaluated']),num(z['Ls_in_objective']),num(z['objective'])]for z in schedule['trace']],'九步的目標與啟用狀態')
        first_active=schedule['spectral_update_steps'][0]
        for z in schedule['trace']:
            part=joint_trace(z,x,z['iteration']==first_active)
            s+=heading('第1步')+part if z['iteration']==1 else details(f'第{z["iteration"]}步：波形、兩路梯度與全部更新',part)
        s+=pairs(list(schedule['final_parameters'].items()),'最後五個參數')+fields(schedule,[('final_Lz','最後Lz'),('final_Ls','最後Ls'),('final_joint_objective','最後λLz＋Ls'),('final_waveform','最後完整波形')],'更新完再評估')
    return s+paras('每種排程第一個啟用Ls的步驟附有完整STFT中間表；其餘步驟依同一套W04運算，逐步保留波形、兩路梯度與五個參數的更新。這組短波形用來追訓練訊號；論文的聽感成績接著在W06逐表比較。')

def input_w06(x):
    s=table(['22.05k模型','MOS','95%區間半寬','MCD'],[[cell(v)for v in r]for r in x['mos_22k']],'22.05 kHz完整原表')
    for k,name in [('mos_44k','44.1 kHz'),('mos_tts','Tacotron 2')]:s+=table([name+'模型','MOS','95%區間半寬'],[[cell(v)for v in r]for r in x[k]],name+'完整原表')
    return s+fields(x,[('compare_22k','22.05k：第一列−第二列'),('compare_44k','44.1k：第一列−第二列'),('compare_tts','TTS：第一列−第二列')],'本次差額設定')+paras('改參數版更換比較列；所有原論文分數、區間半寬與MCD都保留原值。')

def steps_w06(x,y):
    s=paras('每個顯示區間的下界＝平均−半寬，上界＝平均＋半寬。下面三張表各自保留自己的評估資料。')
    for k,n in [('22k_intervals','22.05 kHz'),('44k_intervals','44.1 kHz'),('TTS_intervals','Tacotron 2')]:s+=table(['模型','平均','半寬','下界','上界'],[[z['model'],*[num(z[v])for v in ['mean','half_width','low','high']]]for z in y[k]],n+'區間端點')
    s+=table(['名次','MOS由高到低','MCD由低到高'],[[i+1,y['22k_MOS_high_to_low'][i],y['22k_MCD_low_to_high'][i]]for i in range(len(y['22k_MOS_high_to_low']))],'22.05 kHz八個生成模型的兩種排序')
    s+=fields(y,[('selected_22k_pair','22.05k比較列'),('22k_MOS_difference','22.05k MOS差'),('22k_MCD_difference','22.05k MCD差'),('selected_44k_pair','44.1k比較列'),('44k_MOS_difference','44.1k MOS差'),('selected_TTS_pair','TTS比較列'),('TTS_MOS_difference','TTS MOS差')],'指定比較')
    return s+fields(y,[('22k_g20_minus_base_MOS','22.05k：g20−基本WG'),('44k_g20_minus_base_MOS','44.1k：g20−w800'),('44k_g20_minus_GT16_MOS','44.1k實驗：g20−16k真實錄音'),('44k_g20_minus_GT44_MOS','44.1k實驗：g20−44.1k真實錄音'),('WaveNet_minus_WG_gtmel_MOS','真實mel：WaveNet−WG'),('WaveNet_minus_WG_TTS_MOS','Tacotron 2 mel：WaveNet−WG')],'各實驗條件的差額')+paras('MOS排序取分數較高者在前，MCD排序取距離較低者在前。真實錄音留在完整分數與區間表；排名表列八個生成模型，方便逐列比較同一組模型的兩種次序。')

INPUT={f'W{i:02d}':globals()[f'input_w{i:02d}']for i in range(1,7)}
STEPS={f'W{i:02d}':globals()[f'steps_w{i:02d}']for i in range(1,7)}
