"""Small, fully specified examples accompanying the 2024 Minje Kim lecture.

Run: python neural_codecs_calculations.py --config neural-codecs-config-default.json
All stochastic draws are explicit inputs. No external model or dataset is needed.
"""
import argparse,json,math
from pathlib import Path
import numpy as np

PARAMS=['w_r','u_r','b_r','w_z','u_z','b_z','w_n','u_n','b_n','w_o','b_o']
def sig(x): return 1/(1+np.exp(-x))
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x
def nearest(book,v):
    d=np.sum((book-v)**2,axis=1);i=int(np.argmin(d))
    return i,d,book[i].copy()

def predictive(c):
    features=np.array(c['features'],float);A=np.array(c['A'],float);b=np.array(c['b'],float)
    book=np.array(c['residual_book'],float);prev=np.array(c['initial_reconstruction'],float)
    recv=prev.copy();wrong=prev.copy();rows=[]
    for t,v in enumerate(features):
        pred=A@prev+b;res=v-pred;i,dist,q=nearest(book,res)
        rec=pred+q;rp=A@recv+b;rr=rp+q
        # Counterexample: sender silently uses the original previous frame;
        # receiver still has only reconstructed previous frames.
        truthprev=np.array(c['initial_reconstruction'],float) if t==0 else features[t-1]
        wp=A@truthprev+b;wi,wd,wq=nearest(book,v-wp);wrecvpred=A@wrong+b;wrecv=wrecvpred+wq
        rows.append({'frame':t,'original':v,'previous_reconstruction':prev,'prediction':pred,'residual':res,'all_squared_distances':dist,'index':i,'quantized_residual':q,'reconstruction':rec,'receiver_prediction':rp,'receiver_reconstruction':rr,'reconstruction_error':rec-v,'quantization_error':q-res,'mismatched_sender_prediction':wp,'mismatched_index':wi,'mismatched_sent_residual':wq,'mismatched_sender_reconstruction':wp+wq,'mismatched_receiver_prediction':wrecvpred,'mismatched_receiver_reconstruction':wrecv,'mismatched_state_gap':wrecv-(wp+wq)})
        prev=rec;recv=rr;wrong=wrecv
    return {'rows':rows,'mean_squared_reconstruction_error':np.mean([(r['reconstruction_error']**2).mean() for r in rows]),'maximum_sender_receiver_gap':max(float(np.max(abs(r['reconstruction']-r['receiver_reconstruction']))) for r in rows),'mismatched_maximum_state_gap':max(float(np.max(abs(r['mismatched_state_gap']))) for r in rows)}

def rate(c):
    rows=[]
    for x in c['rate_cases']:
        p=x['large_fraction'];fps=c['frames_per_second'];qh=x['large_entropy_bits'];qs=x['small_entropy_bits']
        large=p*fps*sum(qh);small=(1-p)*fps*sum(qs);total=large+small+c['pitch_bps']
        rows.append({'label':x['label'],'large_bps':large,'small_bps':small,'pitch_bps':c['pitch_bps'],'total_bps':total,'large_centers':[2**v for v in x['large_fixed_bits']]})
    decisions=[]
    for i,(s,v) in enumerate(zip(c['scalar_residuals'],c['vector_residuals'])):
        decisions.append({'frame':i,'scalar_abs':abs(s),'vector_L1':sum(abs(a) for a in v),'scalar_mode':'QL' if abs(s)>=c['scalar_threshold'] else c['small_mode'],'vector_mode':'QL' if sum(abs(a) for a in v)>=c['vector_threshold'] else c['small_mode']})
    counts=np.array(c['symbol_counts'],float);prob=counts/counts.sum();H=-float(np.sum(prob*np.log2(prob)))
    return {'rates':rows,'independent_scalar_vector_decisions':decisions,'symbol_probabilities':prob,'entropy_bits_per_symbol':H,'fixed_bits_per_symbol':math.ceil(math.log2(len(counts))),'ideal_entropy_bits':H*float(counts.sum()),'fixed_total_bits':math.ceil(math.log2(len(counts)))*int(counts.sum())}

def gru_forward_grad(theta,c):
    wr,ur,br,wz,uz,bz,wn,un,bn,wo,bo=theta
    h=float(c['initial_hidden']);rows=[];targets=c['targets'];N=len(targets)
    for t,x in enumerate(c['reconstructed_inputs']):
        hp=h;ar=wr*x+ur*hp+br;az=wz*x+uz*hp+bz;r=sig(ar);z=sig(az)
        an=wn*x+un*r*hp+bn;n=np.tanh(an);h=(1-z)*n+z*hp;ay=wo*h+bo;y=np.tanh(ay);e=y-targets[t]
        rows.append({'time':t,'input':x,'h_previous':hp,'a_r':ar,'r':r,'a_z':az,'z':z,'a_n':an,'n':n,'hidden':h,'output_preactivation':ay,'prediction':y,'target':targets[t],'error':e})
    grad=np.zeros(11);carry=0.;back=[]
    for row in reversed(rows):
        x,hp,r,z,n,h,e=[row[k] for k in ['input','h_previous','r','z','n','hidden','error']]
        dy=e/N;day=dy*(1-row['prediction']**2);grad[9]+=day*h;grad[10]+=day;dh=day*wo+carry
        dn=dh*(1-z);dz=dh*(hp-n);dan=dn*(1-n*n);dr=dan*un*hp
        dar=dr*r*(1-r);daz=dz*z*(1-z)
        local=np.array([dar*x,dar*hp,dar,daz*x,daz*hp,daz,dan*x,dan*r*hp,dan,day*h,day])
        grad[:9]+=local[:9];carry=dh*z+dan*un*r+dar*ur+daz*uz
        back.append({'time':row['time'],'d_prediction':dy,'d_output_preactivation':day,'d_hidden_total':dh,'d_candidate':dn,'d_update_gate':dz,'d_candidate_preactivation':dan,'d_reset_gate':dr,'d_reset_preactivation':dar,'d_update_preactivation':daz,'gradient_parameter_contribution':local,'gradient_previous_hidden':carry})
    loss=sum(r['error']**2 for r in rows)/(2*N)
    return {'forward':rows,'backward':list(reversed(back)),'loss':loss,'gradient':grad,'gradient_initial_hidden':carry}

def train_gru(c):
    theta=np.array(c['parameters'],float);initial=gru_forward_grad(theta,c);diary=[]
    for k in range(c['steps']):
        r=gru_forward_grad(theta,c);nxt=theta-c['learning_rate']*r['gradient'];after=gru_forward_grad(nxt,c)
        diary.append({'step':k,'parameters_before':theta.copy(),'predictions':[v['prediction'] for v in r['forward']],'loss_before':r['loss'],'gradient':r['gradient'].copy(),'parameters_after':nxt.copy(),'loss_after':after['loss']});theta=nxt
    return {'parameter_order':PARAMS,'initial_full_pass':initial,'diary':diary,'final_parameters':theta,'final_full_pass':gru_forward_grad(theta,c)}

def midway(c):
    betas=np.array(c['betas'],float);abar=np.cumprod(1-betas);h=np.array(c['conditioning'],float);a,b,k=c['epsilon_coefficients']
    nx=np.array(c['sampling_noises_by_t'],float);ns=np.array(c['infilling_noises_by_t'],float);start=np.array(c['initial_gaussian_draw'],float)
    def reverse(z,t,noise):
        ab=abar[t-1];beta=betas[t-1];eps=a*z+b*h+k*np.sqrt(ab)
        scaled=beta/np.sqrt(1-ab)*eps;mean=(z-scaled)/np.sqrt(1-beta);nt=np.sqrt(beta)*noise
        return mean+nt,{'epsilon_prediction':eps,'subtracted_epsilon_term':scaled,'reverse_mean':mean,'noise_term':nt}
    def run(tau,gamma):
        s=h.copy();x=(1-gamma)*start+gamma*s;initial=x.copy();rows=[]
        for t in range(tau,0,-1):
            gs,rs=reverse(s,t,ns[t-1]);gx,rx=reverse(x,t,nx[t-1]);mixed=(1-gamma)*gx+gamma*gs
            rows.append({'t':t,'alpha_bar':abar[t-1],'s_before':s.copy(),'x_before':x.copy(),'infilling':rs,'sampling':rx,'s_after':gs.copy(),'sampling_before_mix':gx.copy(),'x_after_mix':mixed.copy()});s=gs;x=mixed
        return {'tau':tau,'gamma':gamma,'initial_x_after_mix':initial,'steps':rows,'final_x':x,'final_distance_squared_to_given_target':np.sum((x-np.array(c['reference_latent']))**2)}
    return {'alpha_bars':abar,'midway_infilling':run(c['tau'],c['gamma']),'same_start_step_without_infilling':run(c['tau'],0.),'full_chain_without_infilling':run(len(betas),0.)}

def latent_budget(c):
    samples=c['sample_rate']*c['seconds'];fps=c['sample_rate']/math.prod(c['discrete_strides']);bits=math.ceil(math.log2(c['book_size']))
    rows=[]
    for strides in c['continuous_stride_lists']:
        hop=math.prod(strides);positions=samples/hop;elements=positions*c['channels']
        rows.append({'strides':strides,'total_stride':hop,'positions':positions,'elements':elements,'float_storage_bytes':elements*c['float_bytes'],'transmitted_payload_bits':fps*c['seconds']*c['num_books']*bits})
    pairs=[]
    for r in c['published_MUSHRA_pairs']:
        pairs.append({'label':r['label'],'before':r['before'],'after':r['after'],'score_difference':r['after']-r['before'],'relative_change':(r['after']-r['before'])/r['before']})
    return {'waveform_samples':samples,'discrete_positions_per_second':fps,'bits_per_index':bits,'payload_bps':fps*c['num_books']*bits,'continuous_representations':rows,'published_score_comparisons':pairs}

def speaker(c):
    W=np.array(c['W'],float);b=np.array(c['b'],float);x=np.array(c['pair_left'],float);y=np.array(c['pair_right'],float);t=np.array(c['same_speaker_target'],float)
    def evaluate(W,b):
        l=x@W.T+b;r=y@W.T+b;s=np.sum(l*r,axis=1);p=sig(s);loss=np.mean(np.logaddexp(0,s)-t*s);ds=(p-t)/len(t);dl=ds[:,None]*r;dr=ds[:,None]*l
        return {'left_embeddings':l,'right_embeddings':r,'dot_logits':s,'same_speaker_probability':p,'loss':loss,'gradient_logits':ds,'gradient_left_embeddings':dl,'gradient_right_embeddings':dr,'gradient_W':dl.T@x+dr.T@y,'gradient_b':np.sum(dl+dr,axis=0)}
    before=evaluate(W,b);newW=W-c['learning_rate']*before['gradient_W'];newb=b-c['learning_rate']*before['gradient_b'];cent=np.array(c['centroids'],float);routes=[]
    for utterances in c['utterance_embeddings_by_speaker']:
        mean=np.mean(utterances,axis=0);idx,d,_=nearest(cent,mean);logits=-d/c['distance_temperature'];p=np.exp(logits-max(logits));p/=sum(p)
        routes.append({'utterance_mean':mean,'squared_distances':d,'nearest_group_zero_based':idx,'negative_distance_logits':logits,'illustrative_softmax':p})
    return {'before':before,'updated_W':newW,'updated_b':newb,'after':evaluate(newW,newb),'group_routes':routes}

def deploy(c):
    payload=c['payload_bps'];frame_s=c['packet_milliseconds']/1000;C=c['groups'];index=math.ceil(math.log2(C));T=c['call_seconds'];large=c['large_parameter_count'];small=c['small_parameter_count'];header=c['header_bytes']*8/frame_s
    counts=np.array(c['validation_group_counts'],float);scores=np.array(c['validation_group_values'],float)
    return {'index_bits_once':index,'extra_index_bps':index/T,'session_payload_bits':payload*T+index,'payload_bits_per_packet':payload*frame_s,'header_bps':header,'one_copy_total_bps':payload+header,'redundant_total_bps':c['copies']*(payload+header),'independent_all_copy_loss_probability':c['loss_probability']**c['copies'],'active_parameter_reduction_fraction':(large-small)/large,'active_float32_bytes':4*small,'generalist_float32_bytes':4*large,'all_experts_float32_bytes':4*small*C,'all_experts_to_one_generalist_ratio':small*C/large,'speaker_weighted_validation':float(np.dot(counts,scores)/sum(counts)),'equal_group_validation':float(np.mean(scores)),'algorithmic_delay_ms':sum(c['delay_components_ms']),'generation_real_time_factor':c['generation_seconds']/c['generated_audio_seconds']}

def perceptual(c):
    power=np.array(c['signal_power'],float);mask=np.array(c['mask_power'],float);target=np.array(c['target_magnitudes'],float);pred=np.array(c['predicted_magnitudes'],float);error=pred-target;noise=error**2
    weight=np.log10(1+power/mask);weighted=weight*error**2;ratio=noise/mask;positive=np.maximum(ratio-1,0);active=int(np.argmax(positive));g=np.zeros_like(pred)
    if positive[active]>0:g[active]=2*error[active]/mask[active]
    bits=np.array(c['initial_bits'],int);base=np.array(c['unquantized_noise_power'],float);diary=[]
    for k in range(c['extra_bit_budget']):
        n=base/(4.**bits);nmr=10*np.log10(n/mask);i=int(np.argmax(nmr));nb=bits.copy();nb[i]+=1
        diary.append({'step':k,'bits_before':bits.copy(),'noise_before':n,'NMR_dB_before':nmr,'chosen_band':i,'bits_after':nb.copy()});bits=nb
    finalnoise=base/(4.**bits)
    return {'errors':error,'noise_power':noise,'signal_dB':10*np.log10(power),'mask_dB':10*np.log10(mask),'noise_dB':10*np.log10(noise),'SMR_dB':10*np.log10(power/mask),'SNR_dB':10*np.log10(power/noise),'NMR_dB':10*np.log10(noise/mask),'priority_weights':weight,'weighted_terms':weighted,'priority_loss':sum(weighted),'priority_gradient_predictions':2*weight*error,'noise_mask_ratios':ratio,'positive_excess_ratios':positive,'noise_modulation_loss':max(positive),'selected_active_band':active,'one_noise_modulation_subgradient':g,'bit_allocation_diary':diary,'final_bits':bits,'final_quantization_noise':finalnoise,'final_NMR_dB':10*np.log10(finalnoise/mask)}

FUNCTIONS={'N01':predictive,'N02':rate,'N03':train_gru,'N04':midway,'N05':latent_budget,'N06':speaker,'N07':deploy,'N08':perceptual}
def calculate(config):return plain({'description':config['description'],'groups':{g:{'inputs':c,'outputs':FUNCTIONS[g](c)} for g,c in config['groups'].items()}})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output');a=ap.parse_args();cp=Path(a.config);config=json.loads(cp.read_text(encoding='utf-8'));out=Path(a.output) if a.output else cp.with_name(cp.name.replace('config','results'));out.write_text(json.dumps(calculate(config),ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(out)
