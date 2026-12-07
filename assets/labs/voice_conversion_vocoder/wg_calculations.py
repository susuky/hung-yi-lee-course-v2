"""Fully specified teaching calculations for WG-WaveNet.

Small conditional flows and a three-tap postfilter expose every operation.
Published experimental tables remain separate from these calculated examples.
"""
from pathlib import Path
import json, copy
import numpy as np

def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v)for v in x]
    return x

def flow_forward(x,condition,shared,mixing,sigma):
    h=np.asarray(x,float);c=np.asarray(condition,float);p=np.asarray(shared,float);layers=[]
    for i,W in enumerate(mixing):
        W=np.asarray(W,float);v=h@W.T
        s=p[0]*v[:,0]+p[1]*c+p[2];t=p[3]*v[:,0]+p[4]*c+p[5]
        out=np.stack([v[:,0],v[:,1]*np.exp(s)+t],axis=1)
        sign,ld=np.linalg.slogdet(W)
        layers.append({'layer':i,'input':h,'mixing_matrix':W,'mixed':v,'log_scale':s,'shift':t,
                       'exp_scale':np.exp(s),'output':out,'determinant':np.linalg.det(W),
                       'log_abs_mixing_determinant':ld,'log_abs_layer_determinant':ld+s})
        h=out
    gaussian=(h*h).sum(axis=1)/(2*sigma*sigma)+2*np.log(sigma*np.sqrt(2*np.pi))
    total_logdet=sum(r['log_abs_layer_determinant']for r in layers)
    nll=gaussian-total_logdet
    inverse=[];recovered=h.copy()
    for r in reversed(layers):
        u=recovered[:,0];s=p[0]*u+p[1]*c+p[2];t=p[3]*u+p[4]*c+p[5]
        unscaled=np.stack([u,(recovered[:,1]-t)*np.exp(-s)],axis=1)
        W_inv=np.linalg.inv(r['mixing_matrix']);back=unscaled@W_inv.T
        inverse.append({'layer':r['layer'],'input':recovered,'log_scale':s,'shift':t,
                        'undo_coupling':unscaled,'inverse_mixing_matrix':W_inv,'output':back})
        recovered=back
    return {'layers':layers,'z':h,'gaussian_nll_per_vector':gaussian,
            'total_log_abs_determinant_per_vector':total_logdet,'nll_per_vector':nll,
            'mean_nll_per_vector':nll.mean(),'mean_nll_per_coordinate':nll.mean()/2,
            'inverse_layers':inverse,'recovered_x':recovered,
            'max_inverse_error':np.max(abs(recovered-np.asarray(x)))}

def flow_grad(forward,condition,shared,sigma):
    p=np.asarray(shared);c=np.asarray(condition);B=len(c)
    gh=forward['z']/(B*sigma*sigma);gp=np.zeros(6);gW=[];backtrace=[]
    for r in reversed(forward['layers']):
        v=r['mixed'];gs=gh[:,1]*v[:,1]*r['exp_scale']-1/B;gt=gh[:,1]
        gv=np.stack([gh[:,0]+gs*p[0]+gt*p[3],gh[:,1]*r['exp_scale']],axis=1)
        gpart=np.array([np.dot(gs,v[:,0]),np.dot(gs,c),gs.sum(),
                        np.dot(gt,v[:,0]),np.dot(gt,c),gt.sum()])
        gm=gv.T@r['input']-np.linalg.inv(r['mixing_matrix']).T
        gin=gv@r['mixing_matrix'];gp+=gpart;gW.append(gm)
        backtrace.append({'layer':r['layer'],'output_gradient':gh,'log_scale_gradient':gs,
                          'shift_gradient':gt,'mixed_gradient':gv,'shared_parameter_contribution':gpart,
                          'mixing_gradient':gm,'input_gradient':gin})
        gh=gin
    return {'shared':gp,'mixing':np.asarray(gW[::-1]),'input':gh,'backward_layers':backtrace}

def w01(a):
    p=np.asarray(a['shared'],float);Ws=np.asarray(a['mixing'],float);trace=[]
    for i in range(a['steps']):
        f=flow_forward(a['x'],a['condition'],p,Ws,a['sigma']);g=flow_grad(f,a['condition'],p,a['sigma'])
        after_p=p-a['lr']*g['shared'];after_W=Ws-a['lr']*g['mixing']
        trace.append({'iteration':i+1,'shared_before':p,'mixing_before':Ws,'forward':f,'gradients':g,
                      'shared_after':after_p,'mixing_after':after_W})
        p,Ws=after_p,after_W
    final=flow_forward(a['x'],a['condition'],p,Ws,a['sigma'])
    return {'training_trace':trace,'final_shared':p,'final_mixing':Ws,'final_forward':final,
            'shared_parameter_count':6,'mixing_parameter_count':8,'total_parameter_count':14}

def w02(a):
    waveform=np.asarray(a['waveform_samples']);grouped=[]
    for g in a['group_sizes']:
        rows=waveform.reshape(-1,g).T
        grouped.append({'group_size':g,'channel_by_time':rows,'shape':list(rows.shape),
                        'ungrouped':rows.T.reshape(-1)})
    speeds=[]
    for row in a['paper_benchmarks']:
        for fs in a['sampling_rates']:
            for device in ('CPU','GPU'):
                khz=row[device+'_kHz'];ratio=khz*1000/fs
                speeds.append({'model':row['model'],'sample_rate':fs,'device':device,'output_kHz':khz,
                               'audio_seconds':a['utterance_seconds'],
                               'samples_to_generate':a['utterance_seconds']*fs,
                               'seconds_to_generate':a['utterance_seconds']/ratio,
                               'audio_seconds_per_wall_second':ratio,'real_time':ratio>=1})
    by={r['model']:r for r in a['paper_benchmarks']};wg=by['WG-WaveNet'];pw=by['Parallel WaveGAN'];g20=by['WG-WaveNet g20']
    return {'grouped_waveforms':grouped,'timing_scenarios':speeds,
            'group20_time_position_reduction_percent':100*(1-a['group_sizes'][0]/a['group_sizes'][1]),
            'wg_fraction_of_waveglow_parameters':wg['parameters_M']/by['WaveGlow']['parameters_M'],
            'waveglow_to_wg_parameter_ratio':by['WaveGlow']['parameters_M']/wg['parameters_M'],
            'wg_vs_pwg_memory_reduction_percent':100*(pw['memory_GB']-wg['memory_GB'])/pw['memory_GB'],
            'g20_vs_wg_memory_reduction_percent':100*(wg['memory_GB']-g20['memory_GB'])/wg['memory_GB'],
            'g20_vs_wg_parameter_increase_percent':100*(g20['parameters_M']-wg['parameters_M'])/wg['parameters_M'],
            'g20_vs_wg_CPU_speed_ratio':g20['CPU_kHz']/wg['CPU_kHz'],
            'g20_vs_wg_GPU_speed_ratio':g20['GPU_kHz']/wg['GPU_kHz'],
            'pwg_memory_paper_minus_lecture_GB':pw['memory_GB']-a['lecture_PWG_memory_GB']}

def window_layout(N,fs,fft,hop,win,name):
    frames=[]
    for i,start in enumerate(range(0,N-win+1,hop)):
        frames.append({'frame':i+1,'start_zero_based':start,'end_exclusive':start+win,
                       'first_sample_one_based':start+1,'last_sample_one_based':start+win,
                       'start_ms':1000*start/fs,'end_ms':1000*(start+win)/fs})
    return {'name':name,'samples':N,'sample_rate':fs,'duration_ms':1000*N/fs,
            'fft_size':fft,'window_length':win,'hop':hop,'window_ms':1000*win/fs,'hop_ms':1000*hop/fs,
            'fft_bin_spacing_Hz':fs/fft,'one_sided_bins':fft//2+1,'Nyquist_Hz':fs/2,
            'frame_count':len(frames),'frames':frames}

def w03(a):
    N,fs,F,H,W=(a[k]for k in ('base_samples','base_sample_rate','base_fft','base_hop','base_window'))
    rows=[window_layout(N,fs,F,H,W,'22.05k'),window_layout(2*N,2*fs,2*F,2*H,2*W,'44.1k w1600'),
          window_layout(2*N,2*fs,F,H,W,'44.1k w800')]
    return {'boundary_convention':'valid windows only; no centering or padding; zero-pad each complete window to fft_size',
            'layouts':rows,'same_duration_error_ms':rows[2]['duration_ms']-rows[0]['duration_ms'],
            'fixed_sample_window_duration_ratio':rows[2]['window_ms']/rows[0]['window_ms'],
            'fixed_sample_hop_duration_ratio':rows[2]['hop_ms']/rows[0]['hop_ms'],
            'fixed_sample_bin_spacing_ratio':rows[2]['fft_bin_spacing_Hz']/rows[0]['fft_bin_spacing_Hz'],
            'finite_clip_frame_count_ratio':rows[2]['frame_count']/rows[0]['frame_count']}

def spectrum(x,r):
    x=np.asarray(x,float);L=r['window_length'];F=r['fft_size'];hop=r['hop'];q=np.arange(L)
    hann=.5-.5*np.cos(2*np.pi*q/L)
    D=np.exp(-2j*np.pi*np.arange(F//2+1)[:,None]*q[None,:]/F)
    starts=list(range(0,len(x)-L+1,hop));frames=np.stack([x[s:s+L]for s in starts],axis=1)
    windowed=frames*hann[:,None];Z=D@windowed;A=np.abs(Z)
    return {'starts':starts,'periodic_hann':hann,'frames':frames,'windowed_frames':windowed,
            'DFT_real':D.real,'DFT_imag':D.imag,'spectrum_real':Z.real,'spectrum_imag':Z.imag,
            'magnitude':A,'mel_magnitude':np.asarray(r['mel_weights'])@A}

def spectral_loss(target,predicted,resolutions,eps):
    target=np.asarray(target,float);predicted=np.asarray(predicted,float);rows=[];total_grad=np.zeros_like(predicted)
    for rid,r in enumerate(resolutions):
        X=spectrum(target,r);Y=spectrum(predicted,r);A=X['magnitude'];B=Y['magnitude'];delta=B-A
        normA=np.linalg.norm(A);normD=np.linalg.norm(delta);sc=normD/normA
        logdiff=np.log(B+eps)-np.log(A+eps);lm=np.abs(logdiff).mean()
        logmeldiff=np.log(Y['mel_magnitude']+eps)-np.log(X['mel_magnitude']+eps)
        lmel=np.abs(logmeldiff).mean()
        gsc=delta/(normA*normD);glog=np.sign(logdiff)/((B+eps)*B.size)
        gmel=np.asarray(r['mel_weights']).T@(np.sign(logmeldiff)/((Y['mel_magnitude']+eps)*logmeldiff.size))
        gmag=gsc+glog+gmel;D=Y['DFT_real']+1j*Y['DFT_imag'];Z=Y['spectrum_real']+1j*Y['spectrum_imag']
        gx=np.zeros_like(predicted);framegrads=[]
        for t,start in enumerate(Y['starts']):
            local=np.real((gmag[:,t]*np.conj(Z[:,t])/B[:,t])@D)*Y['periodic_hann']
            gx[start:start+r['window_length']]+=local;framegrads.append(local)
        rows.append({'resolution':rid,'target':X,'predicted':Y,'magnitude_difference':delta,
                     'target_Frobenius_norm':normA,'difference_Frobenius_norm':normD,
                     'spectral_convergence':sc,'log_magnitude_difference':logdiff,'mean_absolute_log_magnitude':lm,
                     'log_mel_difference':logmeldiff,'mean_absolute_log_mel':lmel,'resolution_loss':sc+lm+lmel,
                     'SC_magnitude_gradient':gsc,'log_magnitude_gradient':glog,'log_mel_magnitude_gradient':gmel,
                     'total_magnitude_gradient':gmag,'window_waveform_gradients':framegrads,'waveform_gradient':gx})
        total_grad+=gx/len(resolutions)
    return {'resolutions':rows,'multi_resolution_loss':np.mean([r['resolution_loss']for r in rows]),
            'waveform_gradient':total_grad}

def w04(a):return spectral_loss(a['target'],a['predicted'],a['resolutions'],a['log_eps'])

def joint_step(state,a,active):
    x=np.asarray(a['target']);noise=np.asarray(a['prior_noise']);aa=state['log_scale'];b=state['shift'];k=state['kernel']
    scale=np.exp(aa);z_data=scale*x+b
    data_terms=z_data*z_data/(2*a['sigma']**2)+np.log(a['sigma']*np.sqrt(2*np.pi))-aa
    Lz=data_terms.mean();ga_data=np.mean(z_data*scale*x)/(a['sigma']**2)-1;gb_data=np.mean(z_data)/(a['sigma']**2)
    inverse=(noise-b)/scale;padded=np.pad(inverse,(1,1));windows=np.stack([padded[i:i+3]for i in range(len(x))])
    conv=windows@k;prediction=inverse+conv
    sp=spectral_loss(x,prediction,a['resolutions'],a['log_eps'])
    gy=sp['waveform_gradient'] if active else np.zeros_like(x)
    gk=windows.T@gy;gv=gy.copy()
    for t in range(len(x)):
        for q in range(3):
            j=t+q-1
            if 0<=j<len(x):gv[j]+=gy[t]*k[q]
    ga_gen=-np.dot(gv,inverse);gb_gen=-np.exp(-aa)*gv.sum()
    g={'log_scale':a['lambda']*ga_data+ga_gen,'shift':a['lambda']*gb_data+gb_gen,'kernel':gk}
    after={key:state[key]-a['lr']*g[key]for key in state}
    return {'before':copy.deepcopy(state),'spectral_active':bool(active),'scale':scale,
            'real_forward_z':z_data,'real_NLL_terms':data_terms,'Lz':Lz,
            'inverse_flow_output':inverse,'postfilter_windows':windows,'postfilter_convolution':conv,
            'generated_waveform':prediction,'Ls_evaluated':sp['multi_resolution_loss'],
            'Ls_in_objective':sp['multi_resolution_loss']if active else 0.0,
            'objective':a['lambda']*Lz+(sp['multi_resolution_loss']if active else 0),
            'spectral_detail':sp,'output_gradient_in_objective':gy,'inverse_output_gradient':gv,
            'flow_data_gradients':{'log_scale':ga_data,'shift':gb_data},
            'flow_generation_gradients':{'log_scale':ga_gen,'shift':gb_gen},
            'gradients':g,'after':after}

def w05(a):
    schedules=[]
    for interval in a['loss_intervals']:
        state={'log_scale':float(a['initial']['log_scale']),'shift':float(a['initial']['shift']),
               'kernel':np.array(a['initial']['kernel'],float)};trace=[]
        for i in range(1,a['steps']+1):
            row=joint_step(state,a,i%interval==0);row['iteration']=i;trace.append(row);state=row['after']
        final=joint_step(state,a,True)
        schedules.append({'spectral_every_n_steps':interval,'spectral_update_steps':[r['iteration']for r in trace if r['spectral_active']],
                          'trace':trace,'final_parameters':state,'final_Lz':final['Lz'],
                          'final_Ls':final['Ls_evaluated'],'final_joint_objective':final['objective'],
                          'final_waveform':final['generated_waveform']})
    return {'schedules':schedules,'trainable_parameters':5,'postfilter_receptive_field_samples':3}

def ci_rows(rows):
    return [{'model':r[0],'mean':r[1],'half_width':r[2],'low':r[1]-r[2],'high':r[1]+r[2]}for r in rows]

def w06(a):
    m22={r[0]:r[1:]for r in a['mos_22k']};m44={r[0]:r[1:]for r in a['mos_44k']};mt={r[0]:r[1:]for r in a['mos_tts']}
    c22=a['compare_22k'];c44=a['compare_44k'];ct=a['compare_tts'];generated=[r for r in a['mos_22k']if r[3]is not None]
    return {'22k_intervals':ci_rows(a['mos_22k']),'44k_intervals':ci_rows(a['mos_44k']),'TTS_intervals':ci_rows(a['mos_tts']),
            '22k_MOS_high_to_low':[r[0]for r in sorted(generated,key=lambda r:-r[1])],
            '22k_MCD_low_to_high':[r[0]for r in sorted(generated,key=lambda r:r[3])],
            'selected_22k_pair':c22,'22k_MOS_difference':m22[c22[0]][0]-m22[c22[1]][0],
            '22k_MCD_difference':m22[c22[0]][2]-m22[c22[1]][2],
            'selected_44k_pair':c44,'44k_MOS_difference':m44[c44[0]][0]-m44[c44[1]][0],
            'selected_TTS_pair':ct,'TTS_MOS_difference':mt[ct[0]][0]-mt[ct[1]][0],
            '22k_g20_minus_base_MOS':m22['WG g20'][0]-m22['WG lambda1 n3'][0],
            '44k_g20_minus_base_MOS':m44['WG w800 g20'][0]-m44['WG w800'][0],
            '44k_g20_minus_GT16_MOS':m44['WG w800 g20'][0]-m44['Ground truth 16k'][0],
            '44k_g20_minus_GT44_MOS':m44['WG w800 g20'][0]-m44['Ground truth 44.1k'][0],
            'WaveNet_minus_WG_gtmel_MOS':m22['WaveNet'][0]-m22['WG lambda1 n3'][0],
            'WaveNet_minus_WG_TTS_MOS':mt['WaveNet'][0]-mt['WG-WaveNet'][0]}

FUNCTIONS={f'W{i:02d}':globals()[f'w{i:02d}']for i in range(1,7)}
def calculate(inputs):return clean({k:FUNCTIONS[k](v)for k,v in inputs.items()})
if __name__=='__main__':
    lab=Path(__file__).resolve().parent/'assets/labs/voice_conversion_vocoder'
    for variant in ('default','custom'):
        inputs=json.loads((lab/f'inputs-wg-{variant}.json').read_text(encoding='utf-8'));out=calculate(inputs)
        (lab/f'results-wg-{variant}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'variant':variant,'groups':len(out),'flow_first_NLL':out['W01']['training_trace'][0]['forward']['mean_nll_per_vector'],
                          'flow_final_NLL':out['W01']['final_forward']['mean_nll_per_vector'],
                          'frames':[r['frame_count']for r in out['W03']['layouts']],
                          'joint_final':[[r['spectral_every_n_steps'],r['final_Lz'],r['final_Ls']]for r in out['W05']['schedules']]}))
