"""Small, fully specified teaching examples for the SemantiCodec lecture.

These examples use the equations named in config; their small arrays are teaching
inputs. They do not load pretrained SemantiCodec weights. Run with --config and
--output to recompute every intermediate value and the short training diary.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

def arr(x): return np.asarray(x,dtype=float)
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x

def nearest(y,book):
 dist=((y[:,None,:]-book[None,:,:])**2).sum(axis=2)
 idx=np.argmin(dist,axis=1)
 return dist,idx,book[idx]

def patches(c):
 mel=arr(c['mel']);p=c['patch_size']; h,w=mel.shape
 patch=np.array([mel[i:i+p,j:j+p].reshape(-1) for i in range(0,h,p) for j in range(0,w,p)])
 mask=c['masked_patch_indices'];pred=arr(c['predicted_masked_patches']);target=patch[mask]
 error=pred-target;den=error.size
 return {'patch_coordinates':[[i//p,j//p] for i in range(0,h,p) for j in range(0,w,p)],'patches':patch,'visible_indices':[i for i in range(len(patch)) if i not in mask],
  'masked_targets':target,'errors':error,'squared_errors':error**2,'masked_mse':float((error**2).mean()),'gradient_predicted_masked_patches':2*error/den,
  'full_audio_dimensions':{'mel':[1024,128],'patch':[16,16],'patch_grid':[64,8],'patch_count':512,'feature_width':768},
  'stack_dimensions':[{ 'K':k,'positions':512//k,'feature_width':768*k,'semantic_and_acoustic_width':1536*k,'total_code_tokens':1024//k} for k in [1,2,4]]}

def dual_vq(c):
 y=arr(c['features']);esbook=arr(c['semantic_book']);w=arr(c['acoustic_W']);b=arr(c['acoustic_b']);a=arr(c['acoustic_book'])
 ds,si,es=nearest(y,esbook);joined=np.concatenate([y,es],axis=1);ya=joined@w.T+b
 da,ai,ea=nearest(ya,a);error=ya-ea;commit=float((error**2).sum());gy=2*error
 gw=gy.T@joined;gb=gy.sum(axis=0)
 count=arr(c['ema_count']);total=arr(c['ema_sum']);decay=c['ema_decay']
 assigned_count=np.bincount(ai,minlength=len(a));assigned_sum=np.zeros_like(a)
 for i,k in enumerate(ai): assigned_sum[k]+=ya[i]
 newcount=decay*count+(1-decay)*assigned_count;newsum=decay*total+(1-decay)*assigned_sum
 newbook=newsum/newcount[:,None]
 eta=c['learning_rate']
 return {'semantic_distances_squared':ds,'semantic_indices':si,'semantic_features':es,'acoustic_input_Y_Es':joined,'acoustic_prequantized':ya,
  'acoustic_distances_squared':da,'acoustic_indices':ai,'acoustic_features':ea,'transmitted_index_pairs':np.stack([si,ai],axis=1),
  'decoder_condition_Es_Ea':np.concatenate([es,ea],axis=1),'commitment_error':error,'commitment_sum_squares':commit,'gradient_acoustic_prequantized':gy,
  'gradient_W':gw,'gradient_b':gb,'updated_W':w-eta*gw,'updated_b':b-eta*gb,'ema_assigned_count':assigned_count,'ema_assigned_sum':assigned_sum,
  'ema_new_count':newcount,'ema_new_sum':newsum,'ema_new_book':newbook,'semantic_book_after':esbook,
  'update_contract':'one commitment-only plain-GD encoder step and one EMA book update, both using original assignments; sum loss, no reconstruction-gradient term in this toy'}

def rates(c):
 out=[]
 for k in c['stack_factors']:
  for ns in c['semantic_book_sizes']:
   positions=c['base_positions_per_second']/k;sb=math.log2(ns);ab=math.log2(c['acoustic_book_size']);rate=positions*(sb+ab)
   out.append({'K':k,'Ns':ns,'positions_per_second':positions,'total_tokens_per_second':2*positions,'semantic_bits_per_index':sb,'acoustic_bits_per_index':ab,
    'semantic_bps':positions*sb,'acoustic_bps':positions*ab,'total_bps':rate,'raw_pcm_bps':c['sample_rate']*c['pcm_bits'],'compression_ratio':c['sample_rate']*c['pcm_bits']/rate,
    'tokens_per_segment':c['segment_seconds']*positions*2,'payload_bits_per_segment':c['segment_seconds']*rate})
 return {'rates':out,'decode_overlap_seconds':c['segment_seconds']*c['overlap_fraction'],'decode_hop_seconds':c['segment_seconds']*(1-c['overlap_fraction']),
  'assumptions':'fixed-length ideal log2 code indices, no headers; book sizes are powers of2; total token rate counts both books'}

def gaussian_kl(mu1,v1,mu2,v2):
 d=len(mu1)
 return .5*(d*(v1/v2-1+math.log(v2/v1))+float(((mu1-mu2)**2).sum())/v2)

def posterior(c):
 x=arr(c['x0']);zt=arr(c['zt']);mp=arr(c['model_mean']);ap=c['alpha_bar_previous'];beta=c['beta'];alpha=1-beta;at=ap*alpha
 vt=beta*(1-ap)/(1-at);cx=math.sqrt(ap)*beta/(1-at);cz=math.sqrt(alpha)*(1-ap)/(1-at);mq=cx*x+cz*zt;vp=c['model_variance']
 a=math.sqrt(alpha);d=len(x);diff=mq-mp
 precision_prior=1/(1-ap);precision_likelihood=alpha/beta
 alternative=(math.sqrt(ap)*x*precision_prior+a*zt/beta)/(precision_prior+precision_likelihood)
 return {'alpha':alpha,'alpha_bar_t':at,'posterior_variance':vt,'coefficient_x0':cx,'coefficient_zt':cz,'posterior_mean':mq,
  'prior_precision':precision_prior,'likelihood_precision':precision_likelihood,'posterior_precision':precision_prior+precision_likelihood,'precision_form_mean':alternative,
  'mean_difference_q_minus_p':diff,'mean_squared_distance':float(diff@diff),'forward_KL_q_p':gaussian_kl(mq,vt,mp,vp),'reverse_KL_p_q':gaussian_kl(mp,vp,mq,vt),
  'forward_mean_term':float(diff@diff)/(2*vp),'reverse_mean_term':float(diff@diff)/(2*vt),'gradient_model_mean_forward_KL':(mp-mq)/vp,
  'likelihood_rewritten_mean':zt/a,'likelihood_rewritten_variance':beta/alpha,'likelihood_density_factor':a**(-d),
  'noise_MSE_coefficient':beta**2/(2*vp*alpha*(1-at))}

def v_ddim(c):
 x0=arr(c['x0']);eps=arr(c['epsilon']);a=c['alpha_bar'];sn=math.sqrt(1-a);sa=math.sqrt(a);zt=sa*x0+sn*eps;v=sa*eps-sn*x0
 pred=arr(c['predicted_v']);p0=sa*zt-sn*pred;pe=sn*zt+sa*pred;ap=c['alpha_bar_previous'];sigma=c['sigma'];noise=arr(c['reverse_noise']);direction=math.sqrt(1-ap-sigma**2)*pe
 return {'zt':zt,'target_v':v,'recovered_x0':sa*zt-sn*v,'recovered_epsilon':sn*zt+sa*v,'v_prediction_error':pred-v,'v_mse':float(((pred-v)**2).mean()),
  'predicted_x0':p0,'predicted_epsilon':pe,'ddim_clean_term':math.sqrt(ap)*p0,'ddim_direction_term':direction,'ddim_noise_term':sigma*noise,
  'ddim_previous_sample':math.sqrt(ap)*p0+direction+sigma*noise,'ddim_deterministic_previous_sample':math.sqrt(ap)*p0+math.sqrt(1-ap)*pe,
  'formula':'zt=sqrt(abar)x0+sqrt(1-abar)eps; v=sqrt(abar)eps-sqrt(1-abar)x0; sigma is reverse sampling standard deviation'}

def conditional_training(c):
 x=arr(c['design_rows']);target=arr(c['target_v']);theta=arr(c['initial_parameters']);eta=c['learning_rate'];diary=[]
 for step in range(c['steps']):
  pred=x@theta;error=pred-target;grad=x.T@error/len(x);after=theta-eta*grad
  diary.append({'step':step,'parameters_before':theta.copy(),'predictions':pred,'residuals':error,'half_mean_squared_loss_before':float(error@error/(2*len(x))),
   'gradient':grad,'parameters_after':after.copy(),'half_mean_squared_loss_after':float(((x@after-target)**2).mean()/2)})
  theta=after
 cond=arr(c['conditional_query']);uncond=arr(c['unconditional_query']);vc=float(cond@theta);vu=float(uncond@theta);zt=cond[0];a=c['query_alpha_bar']
 guided=[]
 for s in c['guidance_scales']:
  v=vu+s*(vc-vu);guided.append({'scale':s,'v_unconditional':vu,'v_conditional':vc,'guided_v':v,'predicted_clean':math.sqrt(a)*zt-math.sqrt(1-a)*v,
    'predicted_epsilon':math.sqrt(1-a)*zt+math.sqrt(a)*v})
 return {'parameter_names':['w_z','w_condition','w_time','bias'],'diary':diary,'final_parameters':theta,'final_predictions':x@theta,'guidance':guided,
  'training_contract':'fullbatch plainGD, loss=sum(residual^2)/(2N); explicit conditioning-dropped rows use condition0; timestep is normalized numeric feature'}

def edit_distance(ref,hyp):
 n,m=len(ref),len(hyp);dp=np.zeros((n+1,m+1),dtype=int);dp[:,0]=np.arange(n+1);dp[0,:]=np.arange(m+1)
 for i in range(1,n+1):
  for j in range(1,m+1):dp[i,j]=min(dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]),dp[i-1,j]+1,dp[i,j-1]+1)
 trace=[];i=n;j=m
 while i or j:
  if i and j and dp[i,j]==dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
   op='M' if ref[i-1]==hyp[j-1] else 'S';trace.append({'op':op,'reference':ref[i-1],'hypothesis':hyp[j-1]});i-=1;j-=1
  elif i and dp[i,j]==dp[i-1,j]+1:trace.append({'op':'D','reference':ref[i-1],'hypothesis':''});i-=1
  else:trace.append({'op':'I','reference':'','hypothesis':hyp[j-1]});j-=1
 trace.reverse();counts={op:sum(x['op']==op for x in trace) for op in ['M','S','D','I']}
 return {'DP':dp,'alignment':trace,'counts':counts,'edit_distance':int(dp[n,m]),'reference_length':n,'WER':int(dp[n,m])/n,'tie_rule':'diagonal(match/substitution),then deletion,then insertion during backtrace'}

def metrics(c):
 correct=arr(c['task_correct']);total=arr(c['task_total']);acc=correct/total
 return {'wer':edit_distance(c['reference_words'],c['hypothesis_words']),'per_task_accuracy':acc,'macro_accuracy':float(acc.mean()),'pooled_accuracy':float(correct.sum()/total.sum()),
  'per_task_error':1-acc,'macro_error':float((1-acc).mean()),'total_correct':float(correct.sum()),'total_examples':float(total.sum())}

def comparisons(c):
 rows=[]
 for x in c['pairs']:
  a,b=x['before'],x['after'];rows.append({**x,'after_minus_before':b-a,'relative_change':(b-a)/a,'after_over_before':b/a})
 return {'comparisons':rows,'reported_scope':'Each pair keeps the source metric/version named in inputs; percentage-point differences apply only to percentage-valued metrics.'}

FUNCTIONS={'S01':patches,'S02':dual_vq,'S03':rates,'S04':posterior,'S05':v_ddim,'S06':conditional_training,'S07':metrics,'S08':comparisons}
def calculate(config):return {'version':config['version'],'groups':{k:{'inputs':c,'outputs':plain(FUNCTIONS[k](c))} for k,c in config['groups'].items()}}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 out=calculate(json.loads(Path(a.config).read_text(encoding='utf-8')));Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('Computed',len(out['groups']),'groups;',len(out['groups']['S06']['outputs']['diary']),'complete training updates')
