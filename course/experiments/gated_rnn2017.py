"""Gated RNN 2017: selective memory, token feedback, and exact small mechanisms.
Run from repository root with .qa/torch-env/Scripts/python.exe.
All training inputs, batch choices, sampling uniforms, initial/final weights,
and evaluated outputs are saved for independent reconstruction without retraining.
"""
from pathlib import Path
import json, math, time, itertools
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/gated-rnn-sequence-generation-2017'
SEED=20261114
DTYPE=torch.float64
MEM_STEPS=1200
GEN_STEPS=600
HIDDEN=16
MEM_KINDS=['tanh','lstm-f0','lstm-f1','lstm-no-forget','lstm-no-output-tanh','gru']
MEM_NAMES={'tanh':'tanh RNN','lstm-f0':'LSTM, forget bias 0','lstm-f1':'LSTM, forget bias 1',
'lstm-no-forget':'LSTM, f = 1','lstm-no-output-tanh':'LSTM, h = o*c','gru':'GRU, reset before matrix'}
INPUT_NAMES=[f'WRITE {k}' for k in range(8)]+['noise A','noise B','noise C','READ']
GEN_NAMES=['BOS','I','you','am','are','ready','tired','EOS']
GEN_ROUTES=['teacher','scheduled','model']
GEN_GOLD=np.array([[1,3,5,7],[1,3,6,7],[2,4,5,7],[2,4,6,7]],dtype=np.int64)

def jsonable(x):
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,torch.Tensor): return x.detach().cpu().tolist()
    return x

def save_json(path,x):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(jsonable(x),ensure_ascii=False,indent=2),encoding='utf-8')

class Cell(nn.Module):
    def __init__(self,kind,input_size=12,hidden=16,output_size=8,seed=SEED):
        super().__init__()
        self.kind,self.input_size,self.hidden,self.output_size=kind,input_size,hidden,output_size
        self.layers=nn.ModuleDict()
        names={'tanh':['g'],'gru':['r','z','g']}.get(kind,['g','i','o'] if kind=='lstm-no-forget' else ['g','i','f','o'])
        # A per-name generator makes all shared transforms have identical initial values.
        for name in names:
            layer=nn.Linear(input_size+hidden,hidden,dtype=DTYPE)
            rg=torch.Generator().manual_seed(seed+{'g':11,'i':17,'f':23,'o':29,'r':31,'z':37}[name])
            with torch.no_grad():
                layer.weight.copy_((torch.rand(layer.weight.shape,generator=rg,dtype=DTYPE)*2-1)/math.sqrt(hidden))
                layer.bias.zero_()
                if name=='f' and kind in ('lstm-f1','lstm-no-output-tanh'): layer.bias.fill_(1.)
            self.layers[name]=layer
        self.readout=nn.Linear(hidden,output_size,dtype=DTYPE)
        rg=torch.Generator().manual_seed(seed+101)
        with torch.no_grad():
            self.readout.weight.copy_((torch.rand(self.readout.weight.shape,generator=rg,dtype=DTYPE)*2-1)/math.sqrt(hidden))
            self.readout.bias.zero_()
    def step(self,x,h,c):
        u=torch.cat((x,h),dim=-1)
        aux={}
        if self.kind=='tanh':
            g=torch.tanh(self.layers['g'](u)); hnew=g; cnew=c
            aux={'g':g}
        elif self.kind=='gru':
            r=torch.sigmoid(self.layers['r'](u)); z=torch.sigmoid(self.layers['z'](u))
            g=torch.tanh(self.layers['g'](torch.cat((x,r*h),dim=-1)))
            hnew=z*h+(1-z)*g; cnew=c
            aux={'r':r,'z':z,'g':g}
        else:
            g=torch.tanh(self.layers['g'](u)); i=torch.sigmoid(self.layers['i'](u))
            f=torch.ones_like(i) if self.kind=='lstm-no-forget' else torch.sigmoid(self.layers['f'](u))
            o=torch.sigmoid(self.layers['o'](u)); cnew=f*c+i*g
            hnew=o*cnew if self.kind=='lstm-no-output-tanh' else o*torch.tanh(cnew)
            aux={'g':g,'i':i,'f':f,'o':o}
        return hnew,cnew,aux
    def sequence(self,x,trace=False):
        h=torch.zeros((x.shape[0],self.hidden),dtype=x.dtype,device=x.device); c=torch.zeros_like(h)
        values={}
        for t in range(x.shape[1]):
            h,c,aux=self.step(x[:,t],h,c)
            if trace:
                for key,val in {'h':h,'c':c,'logits':self.readout(h),**aux}.items():
                    values.setdefault(key,[]).append(val)
        logits=self.readout(h)
        return (logits,{k:torch.stack(v,dim=1) for k,v in values.items()}) if trace else logits

def freeze(model,stem):
    save_json(OUT/f'{stem}-weights.json',{k:v for k,v in model.state_dict().items()})
    torch.save(model.state_dict(),OUT/f'{stem}-weights.pt')

def load_cell(kind,stem,input_size=12,output_size=8):
    m=Cell(kind,input_size,16,output_size)
    w=json.loads((OUT/f'{stem}-weights.json').read_text(encoding='utf-8'))
    m.load_state_dict({k:torch.tensor(v,dtype=DTYPE) for k,v in w.items()})
    return m

def make_memory_set(n,lengths,rng,hold=False):
    lengths=np.asarray(lengths,dtype=np.int64)
    tokens=np.full((n,int(lengths.max())),11,dtype=np.int64)
    labels=np.arange(n,dtype=np.int64)%8; rng.shuffle(labels)
    last_write=np.zeros(n,dtype=np.int64)
    write_count=np.ones(n,dtype=np.int64)
    for j,L in enumerate(lengths):
        tokens[j,:L]=rng.integers(8,11,size=L)
        positions=[0]
        if not hold:
            extra=int(rng.integers(0,3))
            positions+=sorted(rng.choice(np.arange(1,L-1),extra,replace=False).tolist())
        for p in positions: tokens[j,p]=int(rng.integers(0,8))
        tokens[j,positions[-1]]=labels[j]; tokens[j,L-1]=11
        last_write[j]=positions[-1]; write_count[j]=len(positions)
    return {'tokens':tokens,'lengths':lengths,'labels':labels,'last_write':last_write,'write_count':write_count}

def prepare_data():
    rng=np.random.default_rng(SEED+200)
    groups={}
    groups['train']=make_memory_set(23*128,np.repeat(np.arange(8,31),128),rng)
    for name in ['dev','test']:
        groups[name]=make_memory_set(1024,rng.integers(8,31,size=1024),rng)
    for length in [30,48,96,192]:
        groups[f'hold{length}']=make_memory_set(256,np.full(256,length),rng,True)
    np.savez_compressed(OUT/'memory-data.npz',**{f'{n}_{k}':v for n,g in groups.items() for k,v in g.items()})
    plan_lengths=rng.integers(8,31,size=MEM_STEPS)
    plan=np.stack([rng.choice(np.flatnonzero(groups['train']['lengths']==L),32,replace=False) for L in plan_lengths])
    np.savez_compressed(OUT/'batch-plans.npz',memory_indices=plan,memory_lengths=plan_lengths)
    return groups,plan,plan_lengths

@torch.no_grad()
def evaluate_memory(model,data):
    logits=np.zeros((len(data['labels']),8),dtype=np.float64)
    for L in np.unique(data['lengths']):
        idx=np.flatnonzero(data['lengths']==L)
        for start in range(0,len(idx),128):
            js=idx[start:start+128]
            x=F.one_hot(torch.tensor(data['tokens'][js,:L]),12).to(DTYPE)
            logits[js]=model.sequence(x).numpy()
    loss=F.cross_entropy(torch.tensor(logits),torch.tensor(data['labels'])).item()
    pred=logits.argmax(1)
    return {'loss':loss,'accuracy':float((pred==data['labels']).mean()),'correct':int((pred==data['labels']).sum()),'count':len(pred)},logits

def memory_experiment():
    groups,plan,lengths=prepare_data()
    train_x=F.one_hot(torch.tensor(groups['train']['tokens']),12).to(DTYPE)
    train_y=torch.tensor(groups['train']['labels'])
    results={}
    for kind in MEM_KINDS:
        model=Cell(kind); freeze(model,kind+'-initial')
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        history=[]; started=time.time()
        dev,_=evaluate_memory(model,groups['dev'])
        history.append({'step':0,'dev':dev,'batch_loss_before_update':None})
        for step in range(1,MEM_STEPS+1):
            ix=torch.tensor(plan[step-1]); L=int(lengths[step-1])
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model.sequence(train_x[ix,:L]),train_y[ix])
            loss.backward()
            gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.).item()
            opt.step()
            if step%200==0:
                dev,_=evaluate_memory(model,groups['dev'])
                history.append({'step':step,'dev':dev,'batch_loss_before_update':loss.item(),'gradient_norm_before_clip':gradnorm})
                print(json.dumps({'task':'memory','kind':kind,**history[-1],'seconds':round(time.time()-started,1)}),flush=True)
        freeze(model,kind)
        evaluated={}; forward={}
        for split,d in groups.items():
            met,logits=evaluate_memory(model,d); evaluated[split]=met; forward[split+'_logits']=logits
        trace_tokens=np.array([2,8,9,5,10,8,9,10,1,9,8,10,8,9,10,11],dtype=np.int64)
        with torch.no_grad():
            _,trace=model.sequence(F.one_hot(torch.tensor(trace_tokens[None]),12).to(DTYPE),True)
        forward.update({'trace_'+k:v.numpy() for k,v in trace.items()})
        forward['trace_tokens']=trace_tokens
        np.savez_compressed(OUT/(kind+'-forward.npz'),**forward)
        results[kind]={'label':MEM_NAMES[kind],'parameter_count':sum(p.numel() for p in model.parameters()),'history':history,'splits':evaluated,'seconds':time.time()-started}
        save_json(OUT/'memory-results.json',results)
    return results

def grammar_teacher_forward(model):
    batch=torch.tensor(GEN_GOLD)
    h=torch.zeros((4,16),dtype=DTYPE);c=torch.zeros_like(h); logits=[]
    for t in range(4):
        inp=torch.zeros(4,dtype=torch.int64) if t==0 else batch[:,t-1]
        h,c,_=model.step(F.one_hot(inp,8).to(DTYPE),h,c)
        logits.append(model.readout(h))
    logits=torch.stack(logits,dim=1)
    return logits,F.cross_entropy(logits.reshape(-1,7),(batch-1).reshape(-1))

def choose_categorical(probs,uniforms):
    return torch.sum(uniforms[:,None]>torch.cumsum(probs,dim=-1),dim=-1).clamp_max(probs.shape[-1]-1)

@torch.no_grad()
def grammar_sample(model,uniforms,feedback):
    n=len(uniforms); h=torch.zeros((n,16),dtype=DTYPE);c=torch.zeros_like(h)
    inp=F.one_hot(torch.zeros(n,dtype=torch.int64),8).to(DTYPE)
    tokens=[];logits_all=[];hs=[];cs=[];active=torch.ones(n,dtype=torch.bool)
    for t in range(4):
        h,c,_=model.step(inp,h,c)
        logits=model.readout(h);probs=torch.softmax(logits,dim=-1)
        tok=choose_categorical(probs,torch.tensor(uniforms[:,t],dtype=DTYPE))+1
        tok=torch.where(active,tok,torch.full_like(tok,7))
        tokens.append(tok);logits_all.append(logits);hs.append(h);cs.append(c)
        active=active&(tok!=7)
        inp=F.one_hot(tok,8).to(DTYPE) if feedback=='hard' else torch.cat((torch.zeros((n,1),dtype=DTYPE),probs),dim=1)
    tok=torch.stack(tokens,dim=1).numpy()
    correct=np.array([tuple(row) in {tuple(g) for g in GEN_GOLD} for row in tok])
    agreement=((tok[:,0]==1)&(tok[:,1]==3))|((tok[:,0]==2)&(tok[:,1]==4))
    counts={str(k):int(sum(np.all(tok==g,axis=1))) for k,g in enumerate(GEN_GOLD)}
    met={'exact_valid_rate':float(correct.mean()),'exact_valid_count':int(correct.sum()),'agreement_rate':float(agreement.mean()),'agreement_count':int(agreement.sum()),'eos_at_step4_rate':float((tok[:,3]==7).mean()),'count':n,'gold_sequence_counts':counts}
    arrays={'tokens':tok,'logits':torch.stack(logits_all,1).numpy(),'h':torch.stack(hs,1).numpy(),'c':torch.stack(cs,1).numpy()}
    return met,arrays

def grammar_experiment():
    rng=np.random.default_rng(SEED+300)
    indices=np.stack([rng.permutation(np.tile(np.arange(4),8)) for _ in range(GEN_STEPS)])
    coins=rng.random((GEN_STEPS,32,3)); draws=rng.random((GEN_STEPS,32,3))
    sample_uniforms=rng.random((2048,4))
    np.savez_compressed(OUT/'grammar-data.npz',gold=GEN_GOLD,batch_indices=indices,teacher_coins=coins,model_draws=draws,sample_uniforms=sample_uniforms)
    results={}
    for route in GEN_ROUTES:
        model=Cell('lstm-f1',8,16,7,SEED+500);freeze(model,'grammar-'+route+'-initial')
        opt=torch.optim.Adam(model.parameters(),lr=.01);history=[]
        for step in range(GEN_STEPS):
            target=torch.tensor(GEN_GOLD[indices[step]])
            h=torch.zeros((32,16),dtype=DTYPE);c=torch.zeros_like(h)
            inp=F.one_hot(torch.zeros(32,dtype=torch.int64),8).to(DTYPE); all_logits=[]
            pteacher=1. if route=='teacher' else (0. if route=='model' else 1.-.5*step/(GEN_STEPS-1))
            for t in range(4):
                h,c,_=model.step(inp,h,c); logits=model.readout(h);all_logits.append(logits)
                if t<3:
                    sampled=choose_categorical(torch.softmax(logits.detach(),dim=-1),torch.tensor(draws[step,:,t],dtype=DTYPE))+1
                    use_teacher=torch.tensor(coins[step,:,t]<pteacher)
                    next_input=torch.where(use_teacher,target[:,t],sampled)
                    inp=F.one_hot(next_input,8).to(DTYPE)
            logits_all=torch.stack(all_logits,dim=1)
            loss=F.cross_entropy(logits_all.reshape(-1,7),(target-1).reshape(-1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if step==0 or (step+1)%100==0:
                with torch.no_grad(): _,goldloss=grammar_teacher_forward(model)
                history.append({'step':step+1,'teacher_probability':pteacher,'batch_loss_before_update':loss.item(),'gold_prefix_nll_after_update':goldloss.item()})
                print(json.dumps({'task':'grammar','route':route,**history[-1]}),flush=True)
        freeze(model,'grammar-'+route)
        with torch.no_grad(): tf_logits,tf_loss=grammar_teacher_forward(model)
        results[route]={'steps':GEN_STEPS,'parameter_count':sum(p.numel() for p in model.parameters()),'history':history,'gold_prefix_nll':tf_loss.item(),'feedback':{}}
        for feedback in ['hard','soft']:
            met,arr=grammar_sample(model,sample_uniforms,feedback)
            np.savez_compressed(OUT/f'grammar-{route}-{feedback}.npz',**arr,teacher_logits=tf_logits.numpy())
            results[route]['feedback'][feedback]=met
        save_json(OUT/'grammar-results.json',results)
    return results

def sigmoid(x): return 1/(1+np.exp(-x))
def softmax(x): 
    e=np.exp(x-np.max(x,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def finite_difference(fun,x,eps=1e-6):
    x=np.asarray(x,dtype=np.float64);grad=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp=x.copy();xm=x.copy();xp[idx]+=eps;xm[idx]-=eps
        grad[idx]=(fun(xp)-fun(xm))/(2*eps)
    return grad

def mechanisms():
    # Frozen-gate path; the complete unrolled derivative is separately computed.
    retention={}
    for bias in [0,1,2]:
        f=float(sigmoid(bias))
        retention[str(bias)]={'forget_gate':f,'half_life_steps':math.log(.5)/math.log(f),'direct_path_at_steps':{str(k):f**k for k in [1,5,10,30,50,100,192]}}
    cases=[]
    for name,cp,g,i,f,o in [('keep',.8,.2,.01,.99,.7),('replace',.8,-.6,.9,.1,.7),('hide',.8,.2,.01,.99,.05)]:
        cn=f*cp+i*g;hn=o*np.tanh(cn)
        cases.append({'name':name,'c_previous':cp,'candidate':g,'input_gate':i,'forget_gate':f,'output_gate':o,'c':cn,'h':hn})
    c0=torch.tensor(.8,dtype=DTYPE,requires_grad=True);h=torch.tensor(.2,dtype=DTYPE);c=c0;fs=[];trace=[]
    for x in [.3,-.1]:
        f=torch.sigmoid(.5*h+.2*x+.8);i=torch.sigmoid(-.4*h+.1*x-.2)
        g=torch.tanh(.6*h+.3*x+.1);o=torch.sigmoid(.2*h-.1*x+.3)
        c=f*c+i*g;h=o*torch.tanh(c);fs.append(f)
        trace.append({'x':x,'f':f.item(),'i':i.item(),'g':g.item(),'o':o.item(),'c':c.item(),'h':h.item()})
    full=torch.autograd.grad(c,c0)[0].item()
    jacobian={'initial_c':.8,'initial_h':.2,'trace':trace,'direct_path_product':float(torch.prod(torch.stack(fs)).detach()),'full_unrolled_derivative':full}
    H=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
    W=np.array([[1.,.2],[-.1,.7]]);q=np.array([.8,-.3]);target=np.array([.4,.5])
    scores=H@W@q;alpha=softmax(scores);context=alpha@H;dc=context-target
    d_alpha=H@dc;ds=alpha*(d_alpha-alpha@d_alpha)
    dW=np.outer(H.T@ds,q);dq=W.T@H.T@ds
    dH=np.outer(alpha,dc)+np.outer(ds,W@q)
    objective=lambda HH,WW,qq: .5*np.sum((softmax(HH@WW@qq)@HH-target)**2)
    attention={'H':H,'W':W,'q':q,'target':target,'scores':scores,'alpha':alpha,'context':context,'loss':objective(H,W,q),'gradient_scores':ds,
               'gradient_W':dW,'gradient_q':dq,'gradient_H':dH,
               'finite_difference_W':finite_difference(lambda w:objective(H,w,q),W),
               'finite_difference_q':finite_difference(lambda z:objective(H,W,z),q),
               'finite_difference_H':finite_difference(lambda z:objective(z,W,q),H)}
    coverage={}
    for name,a in [('diagonal',np.eye(4)),('uniform',np.full((4,4),.25)),('repeated',np.tile([1.,0,0,0],(4,1)))]:
        coverage[name]={'alpha':a,'column_sums':a.sum(0),'tau':1.,'penalty':float(np.sum((a.sum(0)-1)**2)),'contexts':a@H}
    # All unspecified tree branches are explicit supplementary values.
    prefix=['','A','B','AA','AB','BA','BB']
    pb=np.array([.4,.6,.9,.5,.6,.5,.9])
    sequences=[''.join(s) for s in itertools.product('AB',repeat=3)]
    paths=[[prefix.index(s[:t]) for t in range(3)] for s in sequences]
    actions=np.array([[int(ch=='B') for ch in s] for s in sequences])
    def sequence_probs(p):
        return np.array([np.prod([p[j] if b else 1-p[j] for j,b in zip(js,bs)]) for js,bs in zip(paths,actions)])
    probs=sequence_probs(pb)
    greedy='';greedy_steps=[]
    for t in range(3):
        p=pb[prefix.index(greedy)];ch='B' if p>.5 else 'A';greedy+=ch;greedy_steps.append({'sequence':greedy,'conditional_probability':p if ch=='B' else 1-p})
    beam=[('',1.)];beam_steps=[]
    for t in range(3):
        candidates=[]
        for s,p in beam:
            b=pb[prefix.index(s)]
            candidates.extend([(s+'A',p*(1-b)),(s+'B',p*b)])
        candidates.sort(key=lambda v:(-v[1],v[0]));beam=candidates[:2]
        beam_steps.append({'candidates':candidates,'kept':beam})
    rewards=np.array([1. if s=='BBB' else .25 if s=='ABB' else 0. for s in sequences])
    theta=np.log(pb/(1-pb));initial_theta=theta.copy()
    def expected(th): return float(sequence_probs(sigmoid(th))@rewards)
    def score_gradient(th,baseline=0.):
        p=sigmoid(th);py=sequence_probs(p);gradient=np.zeros(7)
        for weight,reward,js,bs in zip(py,rewards,paths,actions):
            for j,b in zip(js,bs): gradient[j]+=weight*(reward-baseline)*(b-p[j])
        return gradient
    initial_gradient=score_gradient(theta);baseline_gradient=score_gradient(theta,expected(theta))
    fd=finite_difference(expected,theta)
    policy_history=[{'step':0,'expected_reward':expected(theta),'probability_BBB':sequence_probs(sigmoid(theta))[-1],'theta':theta.copy()}]
    for step in range(1,21):
        theta+=.3*score_gradient(theta)
        policy_history.append({'step':step,'expected_reward':expected(theta),'probability_BBB':sequence_probs(sigmoid(theta))[-1],'theta':theta.copy()})
    beam_record={'prefixes':prefix,'probability_B':pb,'sequences':sequences,'sequence_probabilities':probs,'greedy_sequence':greedy,'greedy_probability':float(probs[sequences.index(greedy)]),'greedy_steps':greedy_steps,'beam_steps':beam_steps}
    policy={'prefixes':prefix,'paths':paths,'actions':actions,'sequences':sequences,'rewards':rewards,'initial_theta':initial_theta,'gradient':initial_gradient,'baseline_gradient':baseline_gradient,'finite_difference_gradient':fd,'learning_rate':.3,'steps':20,'history':policy_history}
    result={'forget_bias_retention':retention,'scalar_lstm':cases,'lstm_jacobian':jacobian,'attention':attention,'coverage':coverage,'beam':beam_record,'policy':policy}
    save_json(OUT/'mechanisms.json',result)
    return result

def main():
    torch.set_num_threads(2);torch.set_default_dtype(DTYPE);torch.manual_seed(SEED);np.random.seed(SEED)
    OUT.mkdir(parents=True,exist_ok=True)
    config={'seed':SEED,'dtype':'float64','device':'cpu','threads':2,'hidden':16,'memory_steps_per_route':MEM_STEPS,'memory_routes':MEM_KINDS,'grammar_steps_per_route':GEN_STEPS,'grammar_routes':GEN_ROUTES,'policy_exact_updates':20,'total_parameter_updates':len(MEM_KINDS)*MEM_STEPS+len(GEN_ROUTES)*GEN_STEPS+20,
    'memory_optimizer':{'name':'Adam','lr':.01,'batch_size':32,'clip_norm':1.},
    'grammar_optimizer':{'name':'Adam','lr':.01,'batch_size':32,'clip_norm':1.},
    'memory_inputs':INPUT_NAMES,'grammar_inputs':GEN_NAMES,
    'selection':'final step; development curves reported; no test checkpoint selection',
    'memory_target':'last WRITE class at final READ; loss at READ only',
    'hold_sets':'one WRITE at step 1, distractors, then final READ; lengths 30, 48, 96, 192',
    'grammar_schedule':'teacher probability decreases linearly from 1 to .5 across 600 updates; Bernoulli choices per example and position',
    'grammar_sampling':'categorical with frozen shared uniforms; soft feedback passes [0,output probabilities], hard feedback passes sampled token one-hot',
    'versions':{'torch':torch.__version__,'numpy':np.__version__}}
    save_json(OUT/'config.json',config)
    start=time.time();mech=mechanisms();mem=memory_experiment();gen=grammar_experiment()
    summary={'config':config,'memory':mem,'grammar':gen,'mechanism_file':'mechanisms.json','elapsed_seconds':time.time()-start}
    save_json(OUT/'results.json',summary)
    print(json.dumps({'completed':True,'updates':config['total_parameter_updates'],'seconds':round(summary['elapsed_seconds'],1)}),flush=True)

if __name__=='__main__': main()
