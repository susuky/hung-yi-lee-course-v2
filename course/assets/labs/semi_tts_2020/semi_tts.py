"""NumPy teaching calculations for Tu et al., INTERSPEECH 2020."""
import itertools
import copy
import numpy as np
def a(x):return np.asarray(x,dtype=float)
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def softmax(x):
 ex=np.exp(x-x.max(axis=-1,keepdims=True));return ex/ex.sum(axis=-1,keepdims=True)
def distribution(H,E,temp=1.,squared=True):
 delta=H[:,None,:]-E[None,:,:];d2=(delta**2).sum(-1);d=d2 if squared else np.sqrt(d2)
 logits=-temp*d;p=softmax(logits)
 return dict(delta=delta,distance=d,logits=logits,probabilities=p,picked=p.argmax(-1))
def distance_back(H,E,glogits,temp=1.,squared=True):
 delta=H[:,None,:]-E[None,:,:]
 direction=2*delta if squared else np.divide(delta,np.linalg.norm(delta,axis=-1,keepdims=True),out=np.zeros_like(delta),where=np.linalg.norm(delta,axis=-1,keepdims=True)>0)
 each=-temp*glogits[:,:,None]*direction
 return each.sum(1),-each.sum(0)
def collapse(path):
 return [v for i,v in enumerate(path) if v!=0 and (i==0 or v!=path[i-1])]
def ctc(P,target):
 T,V=P.shape;target=list(target);rows=[];post=np.zeros_like(P);Z=0.
 for path in itertools.product(range(V),repeat=T):
  cp=collapse(path);prob=float(np.prod(P[np.arange(T),path]));valid=cp==target
  rows.append({'path':list(path),'collapsed':cp,'probability':prob,'valid':valid})
  if valid:
   Z+=prob
   for t,k in enumerate(path):post[t,k]+=prob
 post/=Z
 labels=[0]
 for y in target:labels.extend([y,0])
 S=len(labels);alpha=np.zeros((T,S));alpha[0,0]=P[0,0]
 if S>1:alpha[0,1]=P[0,labels[1]]
 def allowed(u,v):
  return v==u or v==u+1 or (v==u+2 and labels[v]!=0 and labels[v]!=labels[u])
 for t in range(1,T):
  for v in range(S):alpha[t,v]=P[t,labels[v]]*sum(alpha[t-1,u] for u in range(max(0,v-2),v+1) if allowed(u,v))
 beta=np.zeros((T,S));beta[-1,-1]=1
 if S>1:beta[-1,-2]=1
 for t in range(T-2,-1,-1):
  for u in range(S):beta[t,u]=sum(P[t+1,labels[v]]*beta[t+1,v] for v in range(u,min(S,u+3)) if allowed(u,v))
 statepost=alpha*beta/Z
 dynpost=np.zeros_like(P)
 for s,k in enumerate(labels):dynpost[:,k]+=statepost[:,s]
 return dict(target=target,expanded_labels=labels,all_paths=rows,valid_paths=[x for x in rows if x['valid']],probability=Z,loss=-np.log(Z),alpha=alpha,beta=beta,final_probability=alpha[-1,-1]+(alpha[-1,-2] if S>1 else 0),state_posterior=statepost,posterior=post,dynamic_posterior=dynpost,d_logits=P-post)
def T01(c):
 H,E=a(c['H']),a(c['E']);target=np.asarray(c['frame_targets'],int);out={}
 for name,squared in [('paper_euclidean',False),('code_squared_euclidean',True)]:
  f=distribution(H,E,c['temperature'],squared);P=f['probabilities'];loss=-np.log(P[np.arange(len(H)),target]).mean()
  g=P.copy();g[np.arange(len(H)),target]-=1;g/=len(H)
  dH,dE=distance_back(H,E,g,c['temperature'],squared);hn=H-c['eta']*dH;en=E-c['eta']*dE;after=distribution(hn,en,c['temperature'],squared)
  out[name]={**f,'loss':loss,'d_logits':g,'gradients':{'H':dH,'E':dE},'updated':{'H':hn,'E':en},'after_probabilities':after['probabilities'],'after_loss':-np.log(after['probabilities'][np.arange(len(H)),target]).mean()}
 return out
def T02(c):
 H,E=a(c['H']),a(c['E']);f=distribution(H,E,c['temperature']);v=ctc(f['probabilities'],c['target']);dH,dE=distance_back(H,E,v['d_logits'],c['temperature'])
 hn,en=H-c['eta']*dH,E-c['eta']*dE;af=distribution(hn,en,c['temperature'])
 return {**f,**v,'gradients':{'H':dH,'E':dE},'updated':{'H':hn,'E':en},'after_probabilities':af['probabilities'],'after_loss':ctc(af['probabilities'],c['target'])['loss']}
def segments(ids,max_frames=1000000):
 groups=[];start=0;last=ids[0]
 for t,k in enumerate(ids):
  if last!=k or t-start>max_frames:
   if last!=0:groups.append(list(range(start,t)))
   last=k;start=t
 if last!=0:groups.append(list(range(start,len(ids))))
 return groups
def segment_forward(H,E,max_frames):
 f=distribution(H,E);ids=f['picked'];z=E[ids];groups=segments(ids,max_frames);q=np.array([z[ix].mean(0) for ix in groups])
 return f,groups,z,q
def segment_backward(gQ,groups,ids,E):
 gH=np.zeros((len(ids),E.shape[1]));gE=np.zeros_like(E)
 for i,ix in enumerate(groups):
  gH[ix]+=gQ[i]/len(ix)
 for t,k in enumerate(ids):gE[k]+=gH[t]
 return gH,gE
def T03(c):
 H,E,W,b,target=map(a,[c['H'],c['E'],c['decoder_W'],c['decoder_b'],c['target']])
 f,groups,z,q=segment_forward(H,E,c['max_frames_per_phn'])
 pred=q@W+b;error=pred-target;loss=(error**2).mean();gp=2*error/error.size;gq=gp@W.T;gH,gE=segment_backward(gq,groups,f['picked'],E)
 gW=q.T@gp;gb=gp.sum(0);gr={'H':gH,'E':gE,'decoder_W':gW,'decoder_b':gb}
 pars={'H':H,'E':E,'decoder_W':W,'decoder_b':b};up={k:v-c['eta']*gr[k] for k,v in pars.items()}
 af,ag,az,aq=segment_forward(up['H'],up['E'],c['max_frames_per_phn'])
 ap=aq@up['decoder_W']+up['decoder_b'];probeH,probeE=segment_backward(a(c['upstream_probe']),groups,f['picked'],E)
 return {**f,'groups':groups,'quantized':z,'Q':q,'prediction':pred,'error':error,'loss':loss,'d_prediction':gp,'d_Q':gq,'gradients':gr,'encoder_gradient_without_identity_st':np.zeros_like(H),'probe_d_H':probeH,'probe_d_E':probeE,'updated':up,'after_groups':ag,'after_prediction':ap,'after_loss':((ap-target)**2).mean()}
def affine_forward(par):
 s,Wg,bg,Wb,bb,M,U,c=[par[k] for k in ['speaker','Wgamma','bgamma','Wbeta','bbeta','M','U','c']]
 pre=Wg@s+bg;gamma=np.maximum(pre,0);beta=Wb@s+bb;center=M-beta;adapt=center*gamma;pred=adapt@U+c
 return dict(gamma_pre=pre,gamma=gamma,beta=beta,centered=center,adapted=adapt,prediction=pred)
def T04(c):
 keys=['speaker','Wgamma','bgamma','Wbeta','bbeta','M','U','c'];par={k:a(c[k]) for k in keys};f=affine_forward(par);target=a(c['target']);err=f['prediction']-target;gp=2*err/err.size;ga=gp@par['U'].T
 gg=(ga*f['centered']).sum(0);gbeta=(-ga*f['gamma']).sum(0);gpre=gg*(f['gamma_pre']>0)
 gr={'speaker':par['Wgamma'].T@gpre+par['Wbeta'].T@gbeta,'Wgamma':np.outer(gpre,par['speaker']),'bgamma':gpre,'Wbeta':np.outer(gbeta,par['speaker']),'bbeta':gbeta,'M':ga*f['gamma'],'U':f['adapted'].T@gp,'c':gp.sum(0)}
 up={k:(v.copy() if k=='M' else v-c['eta']*gr[k]) for k,v in par.items()};af=affine_forward(up)
 return {**f,'loss':(err**2).mean(),'error':err,'d_prediction':gp,'d_adapted':ga,'d_gamma':gg,'d_beta':gbeta,'d_gamma_pre':gpre,'gradients':gr,'updated':up,'after':af,'after_loss':((af['prediction']-target)**2).mean()}

def joint_pass(par,c,lam,identity_st=True):
 Xp,Xu=a(c['paired_X']),a(c['unpaired_X']);idx=np.asarray(c['duration_index'],int);text=np.asarray(c['paired_text'],int)
 Hp=Xp@par['Wenc']+par['benc'];Hu=Xu@par['Wenc']+par['benc']
 fp=distribution(Hp,par['E']);cp=ctc(fp['probabilities'],text);gHp,gEp=distance_back(Hp,par['E'],cp['d_logits'])
 fu,groups,z,qu=segment_forward(Hu,par['E'],1000000)
 if len(qu)!=len(text):raise ValueError('For this fixed-duration exercise, keep two nonblank segments. Current segments: '+repr(groups))
 qp=par['E'][text];qp_full=qp[idx];qu_full=qu[idx];bias=par['bdec']+par['speaker']
 yp=qp_full@par['D']+bias;yu=qu_full@par['D']+bias
 ep=yp-a(c['paired_target']);eu=yu-Xu;lp=(ep**2).mean();lu=(eu**2).mean();gyp=2*ep/ep.size;gyu=2*eu/eu.size
 def zero():return {k:np.zeros_like(v) for k,v in par.items()}
 gc,gt,gr=zero(),zero(),zero()
 gc['Wenc']=Xp.T@gHp;gc['benc']=gHp.sum(0);gc['E']=gEp
 gt['D']=qp_full.T@gyp;gt['bdec']=gyp.sum(0);gt['speaker']=gyp.sum(0)
 gqp_full=gyp@par['D'].T
 for t,k in enumerate(text[idx]):gt['E'][k]+=gqp_full[t]
 gr['D']=qu_full.T@gyu;gr['bdec']=gyu.sum(0);gr['speaker']=gyu.sum(0)
 gqu=np.zeros_like(qu)
 for t,k in enumerate(idx):gqu[k]+=gyu[t]@par['D'].T
 gHu,gEu=segment_backward(gqu,groups,fu['picked'],par['E'])
 gr['E']=gEu
 if identity_st:gr['Wenc']=Xu.T@gHu;gr['benc']=gHu.sum(0)
 total={k:gc[k]+gt[k]+lam*gr[k] for k in par}
 return {'paired_hidden':Hp,'unpaired_hidden':Hu,'paired_probabilities':fp['probabilities'],'ctc_probability':cp['probability'],'ctc_posterior':cp['posterior'],'ctc_d_logits':cp['d_logits'],'unpaired_ids':fu['picked'],'groups':groups,'paired_Q':qp,'unpaired_Q':qu,'paired_expanded':qp_full,'unpaired_expanded':qu_full,'tts_prediction':yp,'reconstruction_prediction':yu,'tts_error':ep,'reconstruction_error':eu,'losses':{'ctc':cp['loss'],'tts':lp,'reconstruction':lu,'weighted_reconstruction':lam*lu,'total':cp['loss']+lp+lam*lu},'component_gradients':{'ctc':gc,'tts':gt,'reconstruction':gr},'gradients':total,'reconstruction_d_Q':gqu,'reconstruction_d_H_before_switch':gHu}
def T05(c):
 branches={}
 for lam in c['lambda_values']:
  for identity_st in [True,False]:
   name=f"lambda_{lam}_"+('identity_st' if identity_st else 'blocked_encoder')
   par={k:a(v) for k,v in c['parameters'].items()};history=[]
   for n in range(c['steps']):
    before={k:v.copy() for k,v in par.items()};f=joint_pass(par,c,lam,identity_st)
    par={k:v-c['eta']*f['gradients'][k] for k,v in par.items()};after=joint_pass(par,c,lam,identity_st)
    history.append({'step':n,'parameters':before,**f,'updated':{k:v.copy() for k,v in par.items()},'after_losses':after['losses']})
   branches[name]={'lambda':lam,'identity_st':identity_st,'steps':history,'final_parameters':par,'final':after}
 pred,target=a(c['spectral_prediction']),a(c['spectral_target']);e=pred-target;dp=np.diff(pred,axis=0);dt=np.diff(target,axis=0);de=dp-dt
 gb=2*e/e.size;gd=2*c['diff_weight']*de/de.size;g=gb.copy();g[1:]+=gd;g[:-1]-=gd
 return {'training':branches,'spectral_loss':{'prediction':pred,'target':target,'error':e,'prediction_difference':dp,'target_difference':dt,'difference_error':de,'mse':(e**2).mean(),'differential_mse':(de**2).mean(),'weighted_differential':c['diff_weight']*(de**2).mean(),'total':(e**2).mean()+c['diff_weight']*(de**2).mean(),'base_gradient':gb,'difference_gradient':gd,'gradient_prediction':g}}
def edit_trace(ref,hyp):
 n,m=len(ref),len(hyp);dp=np.zeros((n+1,m+1),dtype=int);dp[:,0]=range(n+1);dp[0,:]=range(m+1)
 for i in range(1,n+1):
  for j in range(1,m+1):dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]))
 ops=[];i,j=n,m
 while i or j:
  if i and j and dp[i,j]==dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
   ops.append({'operation':'match' if ref[i-1]==hyp[j-1] else 'substitution','reference':ref[i-1],'hypothesis':hyp[j-1]});i-=1;j-=1
  elif i and dp[i,j]==dp[i-1,j]+1:
   ops.append({'operation':'deletion','reference':ref[i-1],'hypothesis':''});i-=1
  else:ops.append({'operation':'insertion','reference':'','hypothesis':hyp[j-1]});j-=1
 ops.reverse();cnt={k:sum(x['operation']==k for x in ops) for k in ['substitution','deletion','insertion']}
 return {'reference':ref,'hypothesis':hyp,'dp':dp,'operations':ops,'counts':cnt,'reference_length':n,'edit_distance':dp[-1,-1],'cer':dp[-1,-1]/n,'cer_percent':100*dp[-1,-1]/n}
def T06(c):
 rows=copy.deepcopy(c['published_table']);by={x['id']:x for x in rows};comp=[]
 for x in rows:x['mos_ci_low']=x['mos']-x['ci95'];x['mos_ci_high']=x['mos']+x['ci95']
 for new,base in c['comparisons']:
  n,b=by[new],by[base];comp.append({'new':new,'baseline':base,'mos_difference':n['mos']-b['mos'],'cer_drop_pp':b['cer']-n['cer'],'relative_cer_reduction':(b['cer']-n['cer'])/b['cer'],'relative_cer_reduction_percent':100*(b['cer']-n['cer'])/b['cer']})
 sig,noise=a(c['speech']),a(c['noise']);sp=(sig**2).mean();npow=(noise**2).mean();noise_rows=[]
 for db in c['snr_db']:
  scale=np.sqrt(sp/(npow*10**(db/10)));scaled=noise*scale
  noise_rows.append({'snr_db':db,'speech_power':sp,'raw_noise_power':npow,'noise_scale':scale,'scaled_noise':scaled,'mixture':sig+scaled,'scaled_noise_power':(scaled**2).mean(),'measured_snr_db':10*np.log10(sp/(scaled**2).mean())})
 v=c['video_topline'];p=by['b2']
 return {'published_table':rows,'comparisons':comp,'paired_seconds_per_speaker':c['paired_hours']*3600/c['paired_speakers'],'source_versions':{'video':v,'paper':{'mos':p['mos'],'ci95':p['ci95']},'ours_s2':by['s2']['mos'],'video_topline_minus_ours':v['mos']-by['s2']['mos'],'paper_topline_minus_ours':p['mos']-by['s2']['mos']},'cer_example':edit_trace(c['reference'],c['hypothesis']),'snr_examples':noise_rows}
def calculate(config):
 return plain({key:globals()[key](config[key]) for key in ['T01','T02','T03','T04','T05','T06']})
if __name__=='__main__':
 from pathlib import Path
 import json
 here=Path(__file__).resolve().parent
 for mode in ['default','custom']:
  cfg=json.loads((here/'data'/f'inputs-{mode}.json').read_text(encoding='utf-8'));out=calculate(cfg)
  (here/'data'/f'results-{mode}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  print(mode,{k:len(str(v)) for k,v in out.items()})
