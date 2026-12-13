"""A delayed-cue language-model task: train on gaps1..12, evaluate fixed and longer gaps."""
from language_model2017_model import *
import time
SYNV=10;SYNPAD=10;SYNBOS=11;SEP=8;EOS=9
def make_data(seed,n,gap=None):
 rng=np.random.default_rng(seed);gaps=np.full(n,gap) if gap is not None else rng.integers(1,13,n)
 a=np.full((n,int(gaps.max())+4),SYNPAD,np.int32);cue=rng.integers(0,4,n)
 for i,(c,k) in enumerate(zip(cue,gaps)):
  row=[int(c),*map(int,rng.integers(4,8,int(k))),SEP,int(c),EOS];a[i,:len(row)]=row
 return a,cue,gaps
@torch.no_grad()
def metrics(model,a,cue,gaps,batch=128):
 logs=np.zeros(a.shape,np.float32);pred=np.full(a.shape,-1,np.int32);recall=np.zeros((len(a),4),np.float32)
 for s in range(0,len(a),batch):
  x,y=xy(a[s:s+batch],SYNPAD,SYNBOS);z=model(x);lp=F.log_softmax(z,-1);mask=y!=-100
  logs[s:s+len(x)]=torch.where(mask,lp.gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1),0).numpy()
  pred[s:s+len(x)]=torch.where(mask,z.argmax(-1),-1).numpy()
  pos=torch.tensor(gaps[s:s+len(x)]+2);recall[s:s+len(x)]=torch.softmax(z[torch.arange(len(x)),pos],-1)[:,:4].numpy()
 pos=gaps+2;targetpred=pred[np.arange(len(a)),pos]
 ce=-float(logs.astype(np.float64).sum())/int((a!=SYNPAD).sum())
 return {'ce':ce,'ppl':math.exp(ce),'recall_accuracy':float((targetpred==cue).mean()),'recall_nll':float(-np.log(recall[np.arange(len(a)),cue]).mean())},logs,pred,recall
def lstm_trace(model,x):
 e=model.emb(x);bs,T,E=e.shape;H=model.core.hidden_size;h=torch.zeros((bs,H));c=h.clone()
 sd=model.core.state_dict();hs=[];cs=[];fs=[];ins=[];outs=[]
 for t in range(T):
  raw=e[:,t]@sd['weight_ih_l0'].T+h@sd['weight_hh_l0'].T+sd['bias_ih_l0']+sd['bias_hh_l0']
  i,f,g,o=raw.chunk(4,1);i=i.sigmoid();f=f.sigmoid();g=g.tanh();o=o.sigmoid();c=f*c+i*g;h=o*c.tanh()
  hs.append(h);cs.append(c);fs.append(f);ins.append(i);outs.append(o)
 return {'hidden':torch.stack(hs,1).detach().numpy(),'cell':torch.stack(cs,1).detach().numpy(),'forget':torch.stack(fs,1).detach().numpy(),'input_gate':torch.stack(ins,1).detach().numpy(),'output_gate':torch.stack(outs,1).detach().numpy()}
def run(kind,seed,steps=900):
 model=LanguageModel(kind,seed,vocabulary=SYNV,embedding=12,hidden=24)
 opt=torch.optim.Adam(model.parameters(),lr=.003);rng=np.random.default_rng(seed+4100)
 data,_,_=make_data(seed+5100,steps*64);valid,vc,vg=make_data(8101,512)
 arr={};hist=[];st=[];best=math.inf;beststate=None;selected=0
 for k,v in state(model).items():arr['initial__'+k]=v
 m,_,_,_=metrics(model,valid,vc,vg);hist.append({'step':0,**m});best=m['ce'];beststate=state(model)
 start=time.perf_counter()
 for step in range(1,steps+1):
  x,y=xy(data[(step-1)*64:step*64],SYNPAD,SYNBOS);model.train();opt.zero_grad(set_to_none=True);z=model(x)
  loss=F.cross_entropy(z.reshape(-1,SYNV),y.reshape(-1),ignore_index=-100)
  loss.backward()
  if step==1:
   arr['first_x']=x.numpy();arr['first_y']=y.numpy();arr['first_logits']=z.detach().numpy()
   for k,p in model.named_parameters():arr['first_gradient__'+k]=p.grad.detach().numpy().copy()
  norm=float(nn.utils.clip_grad_norm_(model.parameters(),5.));opt.step();st.append([step,float(loss.detach()),norm])
  if step==1:
   for k,v in state(model).items():arr['first_after__'+k]=v
  if step in [100,300,600,900]:
   m,_,_,_=metrics(model,valid,vc,vg);hist.append({'step':step,**m})
   for k,v in state(model).items():arr[f'step{step}__'+k]=v
   if m['ce']<best:best=m['ce'];selected=step;beststate=state(model)
 for k,v in state(model).items():arr['final__'+k]=v
 for k,v in beststate.items():arr['selected__'+k]=v
 loadstate(model,beststate);curves=[]
 for gap in [1,4,8,12,16,24,32,64]:
  a,c,g=make_data(9000+gap,512,gap);m,lp,pred,cp=metrics(model,a,c,g)
  curves.append({'gap':gap,**m});arr[f'gap{gap}_logp']=lp;arr[f'gap{gap}_prediction']=pred;arr[f'gap{gap}_cue_probability']=cp
 filler=np.random.default_rng(3201).integers(4,8,64).tolist()
 trace_x=torch.tensor([[SYNBOS,c,*filler,SEP] for c in range(4)],dtype=torch.long)
 with torch.no_grad():
  arr['trace_x']=trace_x.numpy();arr['trace_logits']=model(trace_x).numpy();arr['trace_hidden']=model.hidden(trace_x).numpy()
  if kind=='lstm':
   for k,v in lstm_trace(model,trace_x).items():arr['trace_'+k]=v
 arr['training_steps']=np.array(st);np.savez_compressed(OUT/f'delay-{kind}-s{seed}.npz',**arr)
 result={'kind':kind,'seed':seed,'steps':steps,'batch':64,'parameters':sum(p.numel() for p in model.parameters()),'selected_step':selected,'validation_history':hist,'curves':curves,'seconds':time.perf_counter()-start}
 (OUT/f'delay-{kind}-s{seed}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps(result),flush=True);return result
def main():
 results=[]
 for seed in [11,29,47]:
  for kind in ['ff4','rnn','lstm']:
   results.append(run(kind,seed));(OUT/'delay-results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 data={}
 a,c,g=make_data(8101,512);data.update(validation=a,validation_cue=c,validation_gap=g)
 for gap in [1,4,8,12,16,24,32,64]:
  a,c,g=make_data(9000+gap,512,gap);data[f'gap{gap}']=a;data[f'gap{gap}_cue']=c
 for seed in [11,29,47]:data[f'train_s{seed}']=make_data(seed+5100,900*64)[0]
 np.savez_compressed(OUT/'delay-data.npz',**data)
 (OUT/'delay-settings.json').write_text(json.dumps({'cue_ids':[0,1,2,3],'filler_ids':[4,5,6,7],'separator':SEP,'eos':EOS,'pad':SYNPAD,'bos':SYNBOS,'training_gaps':[1,12],'updates':8100,'objective':'mean CE on all tokens, including initial cue, random fillers, separator, repeated cue and EOS','selection':'minimum validation full-token CE at0,100,300,600,900updates','metric':'recall uses the full10-class argmax at position gap+2, not renormalization over4 cues','trace':'same64 filler symbols for all4 input cues; saved hidden/cell/gates'},indent=2),encoding='utf-8')
 print('ALL_DELAY_DONE',flush=True)
if __name__=='__main__':main()
