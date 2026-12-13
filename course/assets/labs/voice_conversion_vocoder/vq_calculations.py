"""Transparent, small numerical examples accompanying VQVC/VQVC+.

V01–V03 and V05–V08 explain the paper's operations using stated toy inputs.
V04 follows the downloaded official quantizer's half-STE backward rule;
the surrounding decoder is deliberately a two-output affine teaching model.
"""
from pathlib import Path
import copy, json
import numpy as np

def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v)for v in x]
    return x

def instance_norm(V,eps):
    V=np.asarray(V,dtype=float);mean=V.mean(axis=1,keepdims=True)
    centered=V-mean;variance=(centered**2).mean(axis=1,keepdims=True)
    std=np.sqrt(variance+eps);N=centered/std
    return {'input':V,'mean':mean[:,0],'centered':centered,'variance':variance[:,0],
            'std_with_eps':std[:,0],'normalized':N,'normalized_mean':N.mean(axis=1),
            'normalized_variance':(N**2).mean(axis=1)}

def v01(a):
    original=instance_norm(a['V'],a['eps']);V=np.asarray(a['V'],float)
    changed=V*np.array(a['affine_scale'])[:,None]+np.array(a['affine_shift'])[:,None]
    affine=instance_norm(changed,a['eps']);base_zero=instance_norm(V,0.0)
    affine_zero=instance_norm(changed,0.0)
    return {'original':original,'affine':affine,
            'normalized_difference':affine['normalized']-original['normalized'],
            'without_eps_original':base_zero['normalized'],'without_eps_affine':affine_zero['normalized'],
            'max_abs_difference_with_eps':np.max(abs(affine['normalized']-original['normalized'])),
            'max_abs_difference_without_eps':np.max(abs(affine_zero['normalized']-base_zero['normalized']))}

def encode(V,eps,codebook):
    norm=instance_norm(V,eps);N=norm['normalized'];E=np.asarray(codebook,float)
    distances=((N.T[:,None,:]-E[None,:,:])**2).sum(axis=2)
    indices=distances.argmin(axis=1);C=E[indices].T;V=np.asarray(V,float)
    residual=V-C;s=residual.mean(axis=1);S=np.repeat(s[:,None],V.shape[1],axis=1)
    return {**norm,'squared_distances':distances,'indices_zero_based':indices,'content':C,
            'raw_minus_content':residual,'speaker':s,'speaker_repeated':S,'sum_content_speaker':C+S}

def v02(a):
    src=encode(a['source'],a['eps'],a['codebook']);tgt=encode(a['target'],a['eps'],a['codebook'])
    W=np.asarray(a['decoder_W']);b=np.asarray(a['decoder_b'])[:,None]
    mixed=src['content']+tgt['speaker'][:,None]
    return {'source':src,'target':tgt,'target_speaker_on_source_timeline':np.repeat(tgt['speaker'][:,None],len(a['source'][0]),axis=1),
            'conversion_latent':mixed,'source_self_reconstruction':W@src['sum_content_speaker']+b,
            'target_self_reconstruction':W@tgt['sum_content_speaker']+b,'converted_decoder_output':W@mixed+b,
            'source_length':len(a['source'][0]),'target_reference_length':len(a['target'][0]),'output_length':mixed.shape[1]}

def v03(a):
    original=np.asarray(a['original']);reconstruction=np.asarray(a['reconstruction'])
    errors=reconstruction-original;layers=[]
    for N,C in zip(a['normalized_layers'],a['quantized_layers']):
        N=np.asarray(N);C=np.asarray(C);d=N-C
        # One squared vector norm per time step, averaged across time,
        # matching E_t ||IN(V_t)-C_t||_2^2 in paper Eq. (4).
        squared_by_time=(d*d).sum(axis=0)
        layers.append({'difference':d,'squared_entries':d*d,'squared_norm_per_time':squared_by_time,
                       'latent_mean_over_time':squared_by_time.mean(),
                       'mean_over_all_entries':(d*d).mean()})
    rec_l1=np.abs(errors).sum() # paper's literal L1 norm for a single example
    latent=sum(x['latent_mean_over_time']for x in layers)
    # Mean reduction, as in nn.L1Loss, is also shown explicitly.
    return {'reconstruction_error':errors,'absolute_error':np.abs(errors),
            'L1_sum_single_example':rec_l1,'L1_mean_all_entries':np.abs(errors).mean(),
            'layers':layers,'sum_latent_layers':latent,'lambda_times_latent':a['lambda']*latent,
            'paper_norm_total':rec_l1+a['lambda']*latent,
            'mean_reconstruction_total':np.abs(errors).mean()+a['lambda']*latent}

def quantizer_step(state,a):
    U,E,W,b=(state[k]for k in ('U','codebook','W','b'));Y=np.asarray(a['Y'],float)
    Enorm=E/np.sqrt((E*E).sum(axis=1,keepdims=True))
    distances=((U[:,None,:]-Enorm[None,:,:])**2).sum(axis=2)
    index=distances.argmin(axis=1);Q=E[index]
    predicted=Q@W.T+b;error=predicted-Y
    reconstruction=0.5*np.mean(error**2);difference=np.mean((Q-U)**2)
    gy=error/error.size;gq=gy@W
    # q_out=(embedding + U + stop_gradient(embedding-U))/2.
    # Search indices and normalized search vectors are detached by the source.
    gU=0.5*gq+2*a['lambda']*(U-Q)/U.size
    selected_gE=0.5*gq+2*a['lambda']*(Q-U)/U.size
    gE=np.zeros_like(E);np.add.at(gE,index,selected_gE)
    gW=gy.T@Q;gb=gy.sum(axis=0)
    gradients={'U':gU,'codebook':gE,'W':gW,'b':gb}
    after={k:state[k]-a['lr']*gradients[k]for k in state}
    return {'before':copy.deepcopy(state),'normalized_search_codebook':Enorm,'squared_distances':distances,
            'indices_zero_based':index,'selected_raw_codebook_vectors':Q,'decoder_output':predicted,
            'decoder_error':error,'reconstruction_half_mse':reconstruction,'latent_mean_squared_error':difference,
            'weighted_latent':a['lambda']*difference,'total':reconstruction+a['lambda']*difference,
            'decoder_output_gradient':gy,'quantizer_output_gradient':gq,
            'selected_embedding_gradient_before_scatter':selected_gE,'gradients':gradients,'after':after}

def v04(a):
    state={k:np.array(a[k],dtype=float)for k in ('U','codebook','W','b')};trace=[]
    for i in range(a['steps']):
        row=quantizer_step(state,a);row['iteration']=i+1;trace.append(row);state=row['after']
    final=quantizer_step(state,a)
    return {'gradient_rule':'official downloaded half-STE; frozen nearest-neighbor index during backward',
            'training_trace':trace,'final_parameters':state,'final_indices_zero_based':final['indices_zero_based'],
            'final_decoder_output':final['decoder_output'],'final_total':final['total']}

def v05(a):
    channels=a['mel_bins'];src=a['source_frames'];tgt=a['target_frames'];levels=[]
    for i in range(a['levels']):
        out_c=channels//2
        # Paper specifies kernel 3 and stride 2. All example lengths are even.
        out_s=(src+2-3)//2+1;out_t=(tgt+2-3)//2+1
        levels.append({'layer':i,'input_channels':channels,'hidden_channels':a['hidden_channels'],
                       'output_channels':out_c,'source_frames_in':src,'source_frames_out':out_s,
                       'target_frames_in':tgt,'target_frames_out':out_t,'source_content_shape':[out_c,out_s],
                       'target_content_shape':[out_c,out_t],'speaker_vector_shape':[out_c,1],
                       'speaker_broadcast_for_conversion':[out_c,out_s],
                       'source_code_distances':out_s*a['codebook_size'],
                       'source_squared_coordinate_differences':out_s*a['codebook_size']*out_c})
        channels,src,tgt=out_c,out_s,out_t
    decoding=[]
    for layer in reversed(levels):
        decoding.append({'layer':layer['layer'],'input_shape':[channels,src],
                         'after_time_upsampling':[channels,src*2],
                         'after_frequency_concatenation':[channels*2,src*2]})
        channels*=2;src*=2
    return {'encoder_layers':levels,'decoder_layers':decoding,'final_conversion_shape':[channels,src],
            'target_reference_deepest_frames':tgt,'source_distance_total':sum(x['source_code_distances']for x in levels)}

def conv1d(X,W,b,stride=1,padding=1):
    X=np.asarray(X,float);W=np.asarray(W,float);b=np.asarray(b,float)
    padded=np.pad(X,((0,0),(padding,padding)));length=(padded.shape[1]-W.shape[2])//stride+1
    Y=np.empty((W.shape[0],length));terms=[]
    for t in range(length):
        window=padded[:,t*stride:t*stride+W.shape[2]]
        Y[:,t]=(W*window[None,:,:]).sum(axis=(1,2))+b
        terms.append({'time':t,'window':window,'weighted_terms':W*window[None,:,:],
                      'sum_before_bias':(W*window[None,:,:]).sum(axis=(1,2))})
    return Y,terms

def gblock(X,a):
    first,terms1=conv1d(X,a['w1'],a['b1']);channels,T=first.shape
    group=first.reshape(a['groups'],channels//a['groups'],T)
    means=group.mean(axis=(1,2),keepdims=True);vars_=((group-means)**2).mean(axis=(1,2),keepdims=True)
    normalized=((group-means)/np.sqrt(vars_+a['eps'])).reshape(first.shape)
    affine=np.asarray(a['gamma'])[:,None]*normalized+np.asarray(a['beta'])[:,None]
    active=np.where(affine>=0,affine,a['negative_slope']*affine)
    output,terms2=conv1d(active,a['w2'],a['b2'])
    return {'input':np.asarray(X),'first_conv':first,'first_conv_terms':terms1,
            'group_means':means[:,0,0],'group_variances':vars_[:,0,0],'normalized':normalized,
            'after_affine':affine,'after_leaky_relu':active,'second_conv':output,'second_conv_terms':terms2}

def v06(a):
    content=np.asarray(a['content']);speaker=np.asarray(a['speaker'])[:,None]
    summed=content+speaker;skip=gblock(summed,a['skip_block'])
    combined=skip['second_conv']+np.asarray(a['previous']);time_up=np.repeat(combined,2,axis=1)
    time_block=gblock(time_up,a['time_residual_block']);refined=time_up+time_block['second_conv']
    freq=gblock(refined,a['frequency_block']);high=refined+freq['second_conv']
    output=np.concatenate([refined,high],axis=0)
    return {'content_plus_speaker':summed,'skip_GBlock':skip,'add_previous_decoder':combined,
            'time_duplicated':time_up,'time_residual_GBlock':time_block,'time_residual_output':refined,
            'frequency_GBlock':freq,'high_band_residual':high,
            'concatenated_low_then_high':output,'output_shape':list(output.shape)}

def v07(a):
    C={x[0]:x[1:]for x in a['content_table']};S={x[0]:x[1:]for x in a['speaker_table']}
    M={x[0]:x[1:]for x in a['mos_table']};small,large=(C[k]for k in a['compare_codes'])
    chance=100/a['classes'];rows=[]
    for name,r in C.items():
        rows.append({'model':name,'chance_accuracy_percent':chance,'content_excess_percentage_points':
                     [None if x is None else x-chance for x in r[:3]],'reconstruction_l1':r[3]})
    proposed=M[a['mos_proposed']];baseline=M[a['mos_baseline']]
    return {'all_content_comparisons':rows,'selected_codebooks':a['compare_codes'],
            'speaker_accuracy_increase_percentage_points':[large[i]-small[i]for i in range(3)],
            'absolute_reconstruction_drop':small[3]-large[3],
            'relative_reconstruction_drop_percent':100*(small[3]-large[3])/small[3],
            'Q64_vs_INonly_content_reduction_points':[C['IN-only'][i]-C['Q64'][i]for i in range(3)],
            'Q64_vs_INonly_speaker_change_points':[S['Q64'][i]-S['IN-only'][i]for i in range(3)],
            'selected_MOS_comparison':[a['mos_proposed'],a['mos_baseline']],
            'naturalness_MOS_difference':proposed[0]-baseline[0],
            'similarity_MOS_difference':proposed[1]-baseline[1],
            'proposed_seen_minus_unseen':[M['Proposed-S'][i]-M['Proposed-U'][i]for i in range(2)]}

def v08(a):
    rows=[];summary=[]
    for alpha in a['alphas']:
        current=[]
        for speaker in a['speaker_ids']:
            for content in a['contents']:
                target=-speaker;C=np.array([content,alpha*speaker]);S=np.array([0,(1-alpha)*speaker])
                S_target=np.array([0,(1-alpha)*target]);self_reconstruction=C+S;conversion=C+S_target
                target_output=np.array([content,target]);error=conversion-target_output
                row={'alpha':alpha,'content':content,'source_speaker':speaker,'target_speaker':target,
                     'shallow_C':C,'deep_C':[content,0.0],'source_S':S,'target_S':S_target,
                     'self_reconstruction':self_reconstruction,'self_L1':np.abs(self_reconstruction-[content,speaker]).sum(),
                     'conversion':conversion,'desired_conversion':target_output,'conversion_error':error,
                     'conversion_half_squared_error':0.5*np.sum(error**2),
                     'd_conversion_loss_d_alpha':alpha*(speaker-target)**2,
                     'd_self_loss_d_alpha':0.0,'shallow_fixed_probe_prediction':1 if alpha*speaker>=0 else -1,
                     'deep_fixed_probe_prediction':1}
                rows.append(row);current.append(row)
        summary.append({'alpha':alpha,'self_L1_mean':np.mean([r['self_L1']for r in current]),
                        'conversion_half_squared_error_mean':np.mean([r['conversion_half_squared_error']for r in current]),
                        'shallow_fixed_probe_accuracy_percent':100*np.mean([r['shallow_fixed_probe_prediction']==r['source_speaker']for r in current]),
                        'deep_fixed_probe_accuracy_percent':100*np.mean([r['deep_fixed_probe_prediction']==r['source_speaker']for r in current])})
    return {'per_example':rows,'per_alpha':summary,'probe_rule':'predict +1 when the identity coordinate is >= 0, else -1; balanced two-speaker teaching data'}

FUNCTIONS={f'V{i:02d}':globals()[f'v{i:02d}']for i in range(1,9)}
def calculate(inputs):return clean({k:FUNCTIONS[k](v)for k,v in inputs.items()})

if __name__=='__main__':
    root=Path(__file__).resolve().parent;lab=root/'assets/labs/voice_conversion_vocoder'
    for variant in ('default','custom'):
        inputs=json.loads((lab/f'inputs-vqvc-{variant}.json').read_text(encoding='utf-8'))
        result=calculate(inputs)
        (lab/f'results-vqvc-{variant}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'variant':variant,'groups':len(result),'half_STE_first_loss':result['V04']['training_trace'][0]['total'],
                          'half_STE_last_loss':result['V04']['final_total'],'decoder_shape':result['V06']['output_shape']}))
