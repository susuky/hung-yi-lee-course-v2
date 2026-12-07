"""Six fully specified Mockingjay teaching examples. NumPy only."""
import json,math
from pathlib import Path
import numpy as np
def A(x):return np.asarray(x,dtype=float)
def softmax(x):
 z=x-np.max(x,axis=-1,keepdims=True);e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)
def sigmoid(x):return 1/(1+np.exp(-x))
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def j01(c):
 x=A(c['X']);r=c['R'];n=len(x)//r;used=n*r;s=x[:used].reshape(n,-1)
 selected=np.array(c['selected_stacked'],int);donors=np.array(c['replacement_stacked'],int)
 zero=s.copy();zero[selected]=0
 replace=s.copy();replace[selected]=s[donors]
 p=A(c['policy']);N=c['population_frames'];k=c['selected_count']
 pair=k*(k-1)/(N*(N-1))
 ln=c['legacy_N'];lc=c['legacy_C'];starts=c['legacy_starts'];ds=c['legacy_donors']
 lx=np.arange(ln,dtype=float)+1;z=lx.copy();rr=lx.copy();covered=sorted({i+j for i in starts for j in range(lc)})
 for j in range(lc):
  z[np.array(starts)+j]=0
  rr[np.array(starts)+j]=rr[np.array(ds)+j]
 labels=np.zeros(ln,int);labels[starts]=1
 return plain({'raw':x,'used_raw_frames':used,'discarded_raw':x[used:],'stacked':s,'stacked_shape':list(s.shape),'selected_stacked':selected,
 'policy_outcomes':{'zero':zero,'replace':replace,'keep':s},'policy_probabilities':p,
 'expected_operation_counts':k*p,'unselected_count':N-k,'expected_operation_fractions':k*p/N,
 'joint_two_selected':pair,'both_zero_given_two_selected':p[0],'both_zero_if_independent_branch':p[0]**2,
 'both_zero_unconditional':pair*p[0],'same_branch_given_two_selected':1.,
 'legacy':{'valid_start_exclusive':ln-lc-1,'quota':int(ln*c['legacy_proportion']//lc),'chosen_starts':starts,'donor_starts':ds,
 'corrupted_indices':covered,'loss_indices':starts,'corrupted_fraction':len(covered)/ln,'loss_fraction':len(starts)/ln,
 'original':lx,'zero':z,'replace':rr,'loss_mask':labels}})
def attention(c,params,causal):
 x=A(c['X']);xx=x.copy();ii=np.array(c['selected'],int);xx[ii]=0
 E,Qw,Kw,Vw,R,b=[params[k] for k in ['E','Q','K','V','R','b']]
 h0=xx@E+A(c['positional_encoding']);q=h0@Qw;k=h0@Kw;v=h0@Vw
 scores=q@k.T/math.sqrt(q.shape[1]);allowed=np.ones(scores.shape,bool)
 if causal:allowed=np.tril(allowed)
 att=softmax(np.where(allowed,scores,-1e30));context=att@v;h=h0+context;pred=h@R+b
 err=pred-x;abs_error=np.abs(err);loss=abs_error[ii].mean()
 gp=np.zeros_like(pred);gp[ii]=np.sign(err[ii])/(len(ii)*x.shape[1])
 gr=h.T@gp;gb=gp.sum(0);gh=gp@R.T
 gv=att.T@gh;ga=gh@v.T;gs=att*(ga-(ga*att).sum(1,keepdims=True))
 gq=gs@k/math.sqrt(q.shape[1]);gk=gs.T@q/math.sqrt(q.shape[1])
 gh0=gh+gq@Qw.T+gk@Kw.T+gv@Vw.T
 gradients={'E':xx.T@gh0,'Q':h0.T@gq,'K':h0.T@gk,'V':h0.T@gv,'R':gr,'b':gb}
 gxmasked=gh0@E.T;gx=gxmasked.copy();gx[ii]=0
 return {'masked_X':xx,'H0':h0,'Q':q,'K':k,'V':v,'raw_scores':scores,'allowed':allowed.astype(int),'attention':att,
 'context':context,'H':h,'prediction':pred,'residual':err,'absolute_error':abs_error,'loss':float(loss),
 'd_prediction':gp,'d_H':gh,'d_V':gv,'d_attention':ga,'d_scores':gs,'d_Q':gq,'d_K':gk,'d_H0':gh0,
 'd_masked_X':gxmasked,'d_input_X_target_fixed':gx,'d_target':-gp,'gradients':gradients}
def j02(c):
 initial={k:A(c[k]) for k in ['E','Q','K','V','R','b']};o={}
 for name,causal in [('bidirectional',False),('causal_control',True)]:
  f=attention(c,initial,causal);updated={k:v-c['eta']*f['gradients'][k] for k,v in initial.items()}
  after=attention(c,updated,causal)
  o[name]={'parameters_before':initial,'forward_backward':f,'parameters_after':updated,'after_prediction':after['prediction'],'after_loss':after['loss']}
 return plain(o)
def ws_forward(c,params,normalized):
 H=A(c['layers']);a=params['coefficients'];weights=softmax(a) if normalized else a
 mix=np.einsum('l,ltd->td',weights,H);z=mix@params['w']+params['b'];prob=sigmoid(z);y=A(c['labels'])
 losses=np.logaddexp(0,z)-y*z;gz=(prob-y)/len(y);gm=gz[:,None]*params['w'];gw=mix.T@gz;gb=gz.sum()
 ga=np.einsum('td,ltd->l',gm,H)
 gc=weights*(ga-np.dot(weights,ga)) if normalized else ga
 return {'weights':weights,'mixed':mix,'logits':z,'probabilities':prob,'per_example_loss':losses,'loss':float(losses.mean()),
 'd_logits':gz,'d_mixed':gm,'d_weights':ga,'d_layers':weights[:,None,None]*gm[None,:,:],
 'gradients':{'coefficients':gc,'w':gw,'b':np.asarray(gb)}}
def j03(c):
 out={}
 for name,norm in [('raw_weights',False),('softmax_weights',True)]:
  init={'coefficients':np.log(A(c['weights'])) if norm else A(c['weights']),'w':A(c['w']),'b':np.asarray(c['b'])}
  f=ws_forward(c,init,norm);u={k:v-c['eta']*f['gradients'][k] for k,v in init.items()}
  out[name]={'parameters_before':init,'forward_backward':f,'parameters_after':u,'after':ws_forward(c,u,norm)}
 return plain(out)
def pre_forward(c,p):
 x=A(c['X']);y=A(c['target']);idx=np.array(c['selected'],int)
 z=x@p['W']+p['b'];h=np.tanh(z);pred=h@p['D']+p['c'];err=pred-y
 gp=np.zeros_like(pred);gp[idx]=np.sign(err[idx])/(len(idx)*y.shape[1]);gh=gp@p['D'].T;gz=gh*(1-h*h)
 return {'preactivation':z,'hidden':h,'prediction':pred,'residual':err,'absolute_error':np.abs(err),
 'loss':float(np.abs(err[idx]).mean()),'d_prediction':gp,'d_hidden':gh,'d_preactivation':gz,
 'gradients':{'W':x.T@gz,'b':gz.sum(0),'D':h.T@gp,'c':gp.sum(0)}}
def down_forward(c,p):
 x=A(c['X']);y=A(c['labels']);z=x@p['W']+p['b'];h=np.tanh(z);logit=h@p['w']+p['c'];pr=sigmoid(logit)
 loss=np.logaddexp(0,logit)-y*logit;gl=(pr-y)/len(y);gh=gl[:,None]*p['w'];gz=gh*(1-h*h)
 return {'preactivation':z,'hidden':h,'logits':logit,'probabilities':pr,'prediction':(pr>=.5).astype(int),
 'per_example_loss':loss,'loss':float(loss.mean()),'accuracy':float(((pr>=.5)==y).mean()),
 'd_logits':gl,'d_hidden':gh,'d_preactivation':gz,
 'gradients':{'W':x.T@gz,'b':gz.sum(0),'w':h.T@gl,'c':np.asarray(gl.sum())}}
def j04(c):
 p={'W':A(c['encoder_W']),'b':A(c['encoder_b']),'D':A(c['decoder_W']),'c':A(c['decoder_b'])}
 pre=[]
 for i in range(c['pretrain_steps']):
  f=pre_forward(c,p);u={k:v-c['pretrain_eta']*f['gradients'][k] for k,v in p.items()}
  pre.append({'step':i,'parameters_before':p,'forward_backward':f,'parameters_after':u,'after_loss':pre_forward(c,u)['loss']});p=u
 out={'pretrain':pre,'pretrained_encoder':{'W':p['W'],'b':p['b']},'pretrain_final':pre_forward(c,p),'downstream':{}}
 for mode in ['frozen','fine_tune','from_initial_encoder']:
  w=A(c['encoder_W']) if mode=='from_initial_encoder' else p['W'].copy()
  b=A(c['encoder_b']) if mode=='from_initial_encoder' else p['b'].copy()
  q={'W':w,'b':b,'w':A(c['head_w']),'c':np.asarray(c['head_b'])};initial=q;trace=[]
  for i in range(c['downstream_steps']):
   f=down_forward(c,q);applied={k:(np.zeros_like(g) if mode=='frozen' and k in ['W','b'] else g) for k,g in f['gradients'].items()}
   u={k:v-c['downstream_eta']*applied[k] for k,v in q.items()}
   trace.append({'step':i,'parameters_before':q,'forward_backward':f,'applied_gradients':applied,'parameters_after':u,'after_loss':down_forward(c,u)['loss']});q=u
  out['downstream'][mode]={'initial_parameters':initial,'updates':trace,'final_parameters':q,'final':down_forward(c,q)}
 return plain(out)
def j05(c):
 N=c['sequence_frames'];I=c['input_dim'];H=c['hidden_dim'];F=c['ff_dim'];out=[]
 components={'QKV_weights':3*H*H,'QKV_biases':3*H,'attention_output_weight':H*H,'attention_output_bias':H,'FF_weights':2*H*F,'FF_biases':F+H,'two_layernorm_gain_bias':4*H}
 layer=sum(components.values())
 for v in c['variants']:
  r=v['R'];n=N//r;layers=v['layers'];projection=r*I*H+H;input_ln=2*H
  macs={'QKV_and_output':4*n*H*H,'QK_and_AV':2*n*n*H,'feedforward':2*n*H*F}
  out.append({'name':v['name'],'layers':layers,'R':r,'retained_raw_frames':n*r,'discarded_raw_frames':N-n*r,
 'tokens':n,'stacked_width':I*r,'head_width':H//c['heads'],'score_entries_per_head':n*n,
 'layer_parameters_components':components,'parameters_one_layer':layer,'projection_parameters':projection,'input_layernorm_parameters':input_ln,
 'encoder_parameters':layers*layer+projection+input_ln,'MACs_per_layer':macs,'MACs_encoder_layers':layers*sum(macs.values())})
 total=c['total_steps'];warm=total*c['warmup_fraction'];peak=c['peak_lr']
 schedule=[]
 for s in c['probe_steps']:
  lr=peak*s/warm if s<=warm else peak*(total-s)/(total-warm)
  schedule.append({'step':s,'learning_rate':lr,'phase':'warmup' if s<=warm else 'decay'})
 return {'variants':out,'warmup_steps':warm,'schedule':schedule,'MAC_ratio_second_to_first':out[1]['MACs_encoder_layers']/out[0]['MACs_encoder_layers'],'parameter_ratio_second_to_first':out[1]['encoder_parameters']/out[0]['encoder_parameters']}
def j06(c):
 s=c['original'];hours=A(s['phone_hours']);p=s['phone_accuracy'];names=list(p);baseline=c['baseline'];b=A(p[baseline]);rows=[]
 for n in names:
  a=A(p[n]);rows.append({'method':n,'accuracy':a,'difference_pp':a-b,'relative_error_reduction':(a-b)/(100-b),'drop_full_to_smallest_pp':a[0]-a[-1]})
 ws=A(p['LargeWS'])-A(p['Large']);base=A(p['Base']);large=A(p['Large']);ft=A(p['BaseFT2']);mel=A(p['Mel'])
 task={}
 for col,label in enumerate(['Speaker','Sentiment']):
  values={n:v[col] for n,v in s['paper_table2'].items()};ref=values[baseline]
  task[label]={'original':values,'baseline':baseline,'difference_pp':{n:a-ref for n,a in values.items()},'relative_error_reduction':{n:(a-ref)/(100-ref) for n,a in values.items()},'best':max(values,key=values.get)}
 return plain({'hours':hours,'fractions_of_360':hours/360,'minutes':hours*60,'phone_comparisons':rows,
 'LargeWS_minus_Large_pp':ws,'mean_WS_gain_pp':ws.mean(),'Base_beats_Large_hours':hours[base>large],
 'Base_minus_Large_pp':base-large,'low_label_comparisons':{'LargeWS_0_36_minus_Mel_360_pp':p['LargeWS'][-1]-mel[0],
 'BaseFT2_0_36_minus_Mel_360_pp':ft[-1]-mel[0],'BaseFT2_minus_Mel_at_0_36_pp':ft[-1]-mel[-1],
 'BaseFT500_minus_FT2_full_pp':s['BaseFT500']['accuracy']-ft[0],'label_hours_ratio':hours[0]/hours[-1]},
 'paper_table2_comparisons':task,'video_table_original':s['video_table'],'model_table_original':s['model_table']})
def calculate(c):
 return {name:fn(c[name]) for name,fn in [('J01',j01),('J02',j02),('J03',j03),('J04',j04),('J05',j05),('J06',j06)]}
if __name__=='__main__':
 root=Path(__file__).resolve().parent/'mockingjay'
 for mode in ['default','custom']:
  c=json.loads((root/f'inputs-{mode}.json').read_text(encoding='utf-8'));o=calculate(c)
  (root/f'results-{mode}.json').write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  print(mode,json.dumps({'attention_losses':{k:[v['forward_backward']['loss'],v['after_loss']] for k,v in o['J02'].items()},'pretrain_losses':[o['J04']['pretrain'][0]['forward_backward']['loss'],o['J04']['pretrain_final']['loss']],'downstream':{k:[v['final']['loss'],v['final']['accuracy']] for k,v in o['J04']['downstream'].items()},'ws_pp':o['J06']['mean_WS_gain_pp']}))
