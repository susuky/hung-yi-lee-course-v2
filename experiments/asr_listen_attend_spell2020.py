"""DLHLP 2020 LAS: a compact, runnable attention encoder-decoder.

Input: four-dimensional synthetic acoustic features with variable durations.
Targets: A/B/C/D followed by EOS. All reported metrics describe this generated task.
"""
from pathlib import Path
import argparse, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/asr-listen-attend-spell-2020'
FIG=ROOT/'assets/figures/asr-listen-attend-spell-2020'
TOKENS=['A','B','C','D','<eos>']
EOS=4
BOS=5
CONFIG={'input_dim':4,'encoder_hidden_per_direction':16,'memory_dim':32,
        'decoder_hidden':32,'embedding_dim':8,'attention_dim':16,'output_vocab':5}

def make_dataset(n,seed,min_tokens=2,max_tokens=5):
    rng=np.random.default_rng(seed)
    utterances=[];targets=[];spans=[]
    for _ in range(n):
        y=rng.integers(0,4,size=int(rng.integers(min_tokens,max_tokens+1))).tolist()
        gain=float(rng.uniform(.8,1.2))
        bias=rng.normal(0,.025,size=4)
        frames=[np.zeros(4) for _ in range(int(rng.integers(1,3)))]
        bounds=[]
        for token in y:
            start=len(frames)
            duration=int(rng.integers(2,6))
            frames.extend([gain*np.eye(4)[token] for _ in range(duration)])
            bounds.append([start,len(frames)])
            frames.extend([np.zeros(4) for _ in range(int(rng.integers(1,3)))])
        x=np.array(frames)+bias+rng.normal(0,.07,size=(len(frames),4))
        utterances.append(x.astype(np.float32));targets.append(y+[EOS]);spans.append(bounds)
    lengths=np.array([len(x) for x in utterances],dtype=np.int64)
    xpad=np.zeros((n,int(lengths.max()),4),np.float32)
    ypad=np.full((n,max(map(len,targets))),-100,np.int64)
    for i,(x,y) in enumerate(zip(utterances,targets)):
        xpad[i,:len(x)]=x;ypad[i,:len(y)]=y
    return {'x':torch.from_numpy(xpad),'lengths':torch.from_numpy(lengths),
            'y':torch.from_numpy(ypad),'targets':targets,'spans':spans,'seed':seed}

class TinyLAS(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(4,16,batch_first=True,bidirectional=True)
        self.pair_projection=nn.Linear(64,32)
        self.embedding=nn.Embedding(6,8)
        self.decoder=nn.GRUCell(40,32)
        self.key=nn.Linear(32,16,bias=False)
        self.query=nn.Linear(32,16,bias=False)
        self.attention_bias=nn.Parameter(torch.zeros(16))
        self.energy=nn.Linear(16,1,bias=False)
        self.readout=nn.Linear(64,5)

    def encode(self,x,lengths):
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        out,_=self.encoder(packed)
        out,_=pad_packed_sequence(out,batch_first=True,total_length=x.shape[1])
        if out.shape[1]%2: out=F.pad(out,(0,0,0,1))
        memory=torch.tanh(self.pair_projection(out.reshape(out.shape[0],-1,64)))
        reduced=(lengths+1)//2
        mask=torch.arange(memory.shape[1],device=x.device)[None,:]<reduced[:,None]
        return memory,self.key(memory),mask

    def step(self,token,state,context,memory,keys,mask):
        state=self.decoder(torch.cat([self.embedding(token),context],dim=-1),state)
        energies=self.energy(torch.tanh(keys+self.query(state)[:,None,:]+self.attention_bias)).squeeze(-1)
        alpha=torch.softmax(energies.masked_fill(~mask,-torch.inf),dim=-1)
        context=torch.bmm(alpha[:,None,:],memory).squeeze(1)
        logits=self.readout(torch.cat([state,context],dim=-1))
        return logits,state,context,alpha

    def teacher_forced(self,x,lengths,targets):
        memory,keys,mask=self.encode(x,lengths)
        state=x.new_zeros((len(x),32));context=x.new_zeros((len(x),32))
        token=torch.full((len(x),),BOS,dtype=torch.long,device=x.device)
        logits=[];alignments=[]
        for t in range(targets.shape[1]):
            z,state,context,alpha=self.step(token,state,context,memory,keys,mask)
            logits.append(z);alignments.append(alpha)
            token=torch.where(targets[:,t]>=0,targets[:,t],EOS)
        return torch.stack(logits,1),torch.stack(alignments,1)

    @torch.no_grad()
    def greedy(self,x,lengths,max_steps=12):
        memory,keys,mask=self.encode(x,lengths)
        state=x.new_zeros((len(x),32));context=x.new_zeros((len(x),32))
        token=torch.full((len(x),),BOS,dtype=torch.long,device=x.device)
        done=torch.zeros(len(x),dtype=torch.bool,device=x.device)
        sequences=[[] for _ in range(len(x))]
        all_alpha=[]
        for _ in range(max_steps):
            z,state,context,alpha=self.step(token,state,context,memory,keys,mask)
            token=z.argmax(-1);all_alpha.append(alpha.cpu())
            for i,tok in enumerate(token.tolist()):
                if not done[i]:sequences[i].append(tok)
            done|=token.eq(EOS)
            token=torch.where(done,EOS,token)
            if done.all():break
        return sequences,done.cpu().tolist(),torch.stack(all_alpha,1)

    @torch.no_grad()
    def beam(self,x,lengths,width=3,max_steps=12):
        memory,keys,mask=self.encode(x,lengths)
        beams=[([],0.,x.new_zeros((1,32)),x.new_zeros((1,32)),False)]
        history=[]
        for _ in range(max_steps):
            candidates=[]
            for seq,score,state,context,done in beams:
                if done:
                    candidates.append((seq,score,state,context,done));continue
                prev=seq[-1] if seq else BOS
                logits,new_state,new_context,_=self.step(torch.tensor([prev]),state,context,memory,keys,mask)
                for tok,lp in enumerate(F.log_softmax(logits,dim=-1)[0].tolist()):
                    candidates.append((seq+[tok],score+lp,new_state,new_context,tok==EOS))
            beams=sorted(candidates,key=lambda b:(-b[1],b[0]))[:width]
            history.append([{'tokens':b[0],'log_probability':b[1],'ended':b[4]} for b in beams])
            if all(b[4] for b in beams):break
        ended=[b for b in beams if b[4]]
        best=max(ended or beams,key=lambda b:b[1])
        return best[0],best[4],best[1],history

def without_eos(seq):
    return seq[:seq.index(EOS)] if EOS in seq else list(seq)

def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def score_predictions(refs,predictions,ended):
    refs=[without_eos(y) for y in refs]
    hyps=[without_eos(y) for y in predictions]
    distances=[edit_distance(r,h) for r,h in zip(refs,hyps)]
    exact=[r==h and end for r,h,end in zip(refs,hyps,ended)]
    total=sum(map(len,refs))
    return {'utterances':len(refs),'exact_count':sum(exact),'exact_accuracy':float(np.mean(exact)),
            'edit_count':sum(distances),'reference_tokens':total,'token_error_rate':sum(distances)/total,
            'ended_count':sum(ended),'per_utterance_edits':distances}

@torch.no_grad()
def evaluate(model,data):
    model.eval()
    logits,attention=model.teacher_forced(data['x'],data['lengths'],data['y'])
    loss=F.cross_entropy(logits.flatten(0,1),data['y'].flatten(),ignore_index=-100)
    pred,ended,_=model.greedy(data['x'],data['lengths'])
    stats=score_predictions(data['targets'],pred,ended)
    stats['teacher_forced_nll']=float(loss)
    stats['predictions']=pred
    return stats

def train_model(steps=1200):
    torch.set_num_threads(1);torch.manual_seed(2020)
    train=make_dataset(512,101);test=make_dataset(128,202);longer=make_dataset(64,303,6,8)
    model=TinyLAS()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    sampler=torch.Generator().manual_seed(2021)
    history=[];started=time.perf_counter()
    initial=evaluate(model,test)
    history.append({'step':0,'train_teacher_nll':evaluate(model,train)['teacher_forced_nll'],
                    'test_teacher_nll':initial['teacher_forced_nll'],'test_greedy_exact':initial['exact_accuracy']})
    for step in range(1,steps+1):
        model.train()
        idx=torch.randint(0,len(train['x']),(32,),generator=sampler)
        logits,_=model.teacher_forced(train['x'][idx],train['lengths'][idx],train['y'][idx])
        loss=F.cross_entropy(logits.flatten(0,1),train['y'][idx].flatten(),ignore_index=-100)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);optimizer.step()
        if step%100==0 or step==steps:
            te=evaluate(model,test);tr=evaluate(model,train)
            rec={'step':step,'train_teacher_nll':tr['teacher_forced_nll'],
                 'test_teacher_nll':te['teacher_forced_nll'],'test_greedy_exact':te['exact_accuracy']}
            history.append(rec);print('TRAIN',json.dumps(rec),flush=True)
    metrics={'train':evaluate(model,train),'test':evaluate(model,test),'longer':evaluate(model,longer)}
    beam_preds=[];beam_ended=[];beam_scores=[]
    for i in range(len(test['x'])):
        seq,end,score,_=model.beam(test['x'][i:i+1],test['lengths'][i:i+1],width=3)
        beam_preds.append(seq);beam_ended.append(end);beam_scores.append(score)
    metrics['test_beam3']=score_predictions(test['targets'],beam_preds,beam_ended)
    metrics['test_beam3'].update(predictions=beam_preds,log_probabilities=beam_scores)
    patterns={tuple(without_eos(y)) for y in train['targets']}
    rec={'config':CONFIG,'steps':steps,'seed':2020,'dataset_seeds':[101,202,303],
         'parameter_count':sum(p.numel() for p in model.parameters()),
         'parameter_groups':{name:sum(p.numel() for p in module.parameters()) for name,module in model.named_children()},
         'standalone_attention_bias':16,'history':history,'initial_test':initial,'metrics':metrics,
         'test_patterns_seen_in_training':sum(tuple(without_eos(y)) in patterns for y in test['targets']),
         'seconds':time.perf_counter()-started}
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({'config':CONFIG,'state_dict':model.state_dict()},OUT/'tiny-las-weights.pt')
    np.savez(OUT/'synthetic-data.npz',train_x=train['x'].numpy(),train_lengths=train['lengths'].numpy(),
             train_y=train['y'].numpy(),test_x=test['x'].numpy(),test_lengths=test['lengths'].numpy(),
             test_y=test['y'].numpy(),long_x=longer['x'].numpy(),long_lengths=longer['lengths'].numpy(),
             long_y=longer['y'].numpy())
    (OUT/'training-results.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return model,rec,train,test,longer


# Small deterministic probes that make one mechanism visible at a time.
def downsampling_lab():
    x=np.arange(1,9,dtype=float)
    pairs=x.reshape(-1,2)
    swapped=pairs[:,::-1].copy()
    t=torch.tensor(x,dtype=torch.float64).reshape(1,1,-1)
    kernel=torch.tensor([1.,2.,1.],dtype=torch.float64).reshape(1,1,3)/4
    dense=F.conv1d(t,kernel,padding=2,dilation=2,stride=1).flatten().numpy()
    strided=F.conv1d(t,kernel,padding=2,dilation=2,stride=2).flatten().numpy()
    return {'input':x.tolist(),'pair_concat':pairs.tolist(),'pair_mean':pairs.mean(1).tolist(),
            'alternate_frames':x[::2].tolist(),'swapped_pairs':swapped.tolist(),
            'swapped_pair_mean':swapped.mean(1).tolist(),
            'dilation2_stride1':dense.tolist(),'dilation2_stride2':strided.tolist(),
            'lengths':{'input':len(x),'pairs':len(pairs),'dilation2_stride1':len(dense),'dilation2_stride2':len(strided)}}

def attention_lab():
    h=torch.tensor([[1.,0.],[0.,2.],[1.,1.],[-1.,1.]],dtype=torch.float64)
    q=torch.tensor([.8,-.4],dtype=torch.float64)
    v=torch.tensor([1.,-1.],dtype=torch.float64)
    # W_h=W_q=I in this two-dimensional worked example.
    e=(torch.tanh(h+q)*v).sum(1).detach().requires_grad_(True)
    alpha=e.softmax(0);c=alpha@h
    target=torch.tensor([.2,1.1],dtype=torch.float64)
    loss=.5*((c-target)**2).sum()
    loss.backward()
    analytic=alpha.detach()*((h-c.detach())@(c.detach()-target))
    hp=torch.cat([h,torch.tensor([[100.,-100.]],dtype=torch.float64)])
    ep=(torch.tanh(hp+q)*v).sum(1)
    masked_alpha=ep.masked_fill(torch.tensor([False,False,False,False,True]),-torch.inf).softmax(0)
    slide_a0=torch.tensor([.5,.5,0.,0.],dtype=torch.float64)
    slide_a1=torch.tensor([0.,.3,.6,.1],dtype=torch.float64)
    return {'h':h.tolist(),'q':q.tolist(),'v':v.tolist(),'energies':e.detach().tolist(),
            'alpha':alpha.detach().tolist(),'context':c.detach().tolist(),'target':target.tolist(),
            'loss':float(loss.detach()),'autograd_energy_gradient':e.grad.tolist(),
            'analytic_energy_gradient':analytic.tolist(),
            'gradient_max_abs_difference':float((e.grad-analytic).abs().max()),
            'padded_h':hp.tolist(),'padded_unmasked_alpha':ep.softmax(0).tolist(),
            'padded_masked_alpha':masked_alpha.tolist(),
            'slide_alpha0':slide_a0.tolist(),'slide_context0':(slide_a0@h).tolist(),
            'slide_alpha1':slide_a1.tolist(),'slide_context1':(slide_a1@h).tolist()}

def beam_lab():
    transitions={'':{'A':.6,'B':.4},'A':{'A':.4,'B':.6},'B':{'A':.1,'B':.9},
                 'AA':{'A':.5,'B':.5},'AB':{'A':.4,'B':.6},
                 'BA':{'A':.5,'B':.5},'BB':{'A':.1,'B':.9}}
    all_paths=[('',1.)]
    for _ in range(3):
        all_paths=[(prefix+letter,p*prob) for prefix,p in all_paths for letter,prob in transitions[prefix].items()]
    def search(width):
        beam=[('',1.)];history=[]
        for _ in range(3):
            candidates=[(prefix+letter,p*prob) for prefix,p in beam for letter,prob in transitions[prefix].items()]
            beam=sorted(candidates,key=lambda z:(-z[1],z[0]))[:width]
            history.append([{'prefix':s,'probability':p,'log_probability':math.log(p)} for s,p in beam])
        return {'best':beam[0][0],'probability':beam[0][1],'history':history}
    return {'transitions':transitions,'all_paths':[{'sequence':s,'probability':p} for s,p in sorted(all_paths,key=lambda z:-z[1])],
            'beam1':search(1),'beam2':search(2),'eos_probability_after_three_letters':1.,
            'source_fixed_branches':['P(A)=.6','P(B)=.4','P(B|A)=.6','P(B|AB)=.6','P(B|B)=.9','P(B|BB)=.9'],
            'note':'Binary alternatives fill the remaining mass; AA and BA branches are authored .5/.5 completions.'}

def teacher_forcing_lab():
    result={}
    for mode in ['teacher_forcing','argmax_feedback']:
        h1=torch.tensor([.25,-.4],dtype=torch.float64,requires_grad=True)
        output=torch.tensor([[2.,-1.],[-1.,2.]],dtype=torch.float64,requires_grad=True)
        bias=torch.tensor([.2,-.2],dtype=torch.float64)
        recurrent=torch.tensor([[.7,.2],[-.1,.8]],dtype=torch.float64)
        embedding=torch.tensor([[-1.,1.],[1.,-1.]],dtype=torch.float64)
        logits1=output@h1+bias;logits1.retain_grad()
        chosen=1 if mode=='teacher_forcing' else int(logits1.argmax())
        h2=torch.tanh(recurrent@h1+embedding[chosen])
        logits2=output@h2+bias
        loss2=F.cross_entropy(logits2[None,:],torch.tensor([0]))
        loss2.backward()
        result[mode]={'first_logits':logits1.detach().tolist(),'first_argmax':int(logits1.argmax()),
                      'correct_previous_token':1,'fed_token':chosen,'second_state':h2.detach().tolist(),
                      'second_probabilities':logits2.softmax(0).detach().tolist(),'second_target':0,
                      'second_loss':float(loss2.detach()),'first_logits_gradient':None if logits1.grad is None else logits1.grad.tolist(),
                      'first_state_gradient':h1.grad.tolist(),'shared_readout_gradient':output.grad.tolist()}
    result['scope']='Only the second-step loss is differentiated; the integer choice has no derivative, but h1 remains in the recurrent path.'
    return result

def location_lab():
    content=np.array([0.,2.,0.,0.,2.,0.])
    kernel=torch.tensor([1.,0.,0.],dtype=torch.float64).reshape(1,1,3)
    result={'content_score_input':content.tolist(),'kernel_pytorch_cross_correlation':[1.,0.,0.]}
    for position in [1,4]:
        prev=torch.zeros(1,1,6,dtype=torch.float64);prev[0,0,position-1]=1.
        feature=F.conv1d(prev,kernel,padding=1).flatten()
        e=2*np.tanh(content)+2*torch.tanh(2*feature).numpy()
        alpha=torch.tensor(e).softmax(0).numpy()
        result[f'previous_position_{position}']={'previous_alpha':prev.flatten().tolist(),'location_feature':feature.tolist(),
            'energies':e.tolist(),'alpha':alpha.tolist(),'argmax_position_1based':int(alpha.argmax())+1,
            'mass_strictly_left_of_previous':float(alpha[:position-1].sum())}
    base=torch.tensor(2*np.tanh(content)).softmax(0).numpy()
    result['content_only_alpha']=base.tolist()
    return result

def letters(seq):
    return ''.join(TOKENS[t] for t in without_eos(seq))

def model_probes(model,train,test,longer):
    model.eval()
    with torch.no_grad():
        test_pred,test_end,test_att=model.greedy(test['x'],test['lengths'])
        long_pred,long_end,long_att=model.greedy(longer['x'],longer['lengths'])
    choices=[i for i,y in enumerate(test['targets']) if test_pred[i]==y and len(without_eos(y))>=4 and len(set(without_eos(y)))<len(without_eos(y))]
    idx=max(choices,key=lambda i:len(test['targets'][i])) if choices else 0
    def example(data,preds,att,i):
        length=int(data['lengths'][i]);ml=(length+1)//2
        nsteps=len(preds[i])
        return {'index':i,'reference':data['targets'][i],'prediction':preds[i],
                'reference_text':letters(data['targets'][i]),'prediction_text':letters(preds[i]),
                'frame_length':length,'memory_length':ml,'token_spans':data['spans'][i],
                'features':data['x'][i,:length].tolist(),
                'greedy_attention':att[i,:nsteps,:ml].tolist()}
    selected=example(test,test_pred,test_att,idx)
    bad=next((i for i,y in enumerate(test['targets']) if test_pred[i]!=y),None)
    longbad=max(range(len(longer['targets'])),key=lambda i:edit_distance(without_eos(longer['targets'][i]),without_eos(long_pred[i])))
    # All three paths below describe this model and these fixed datasets.
    # Recompute greedy log probabilities with their own previously emitted tokens.
    beam_differences=[]
    for i in range(len(test['x'])):
        x=test['x'][i:i+1];length=test['lengths'][i:i+1]
        with torch.no_grad():
            mem,keys,mask=model.encode(x,length);state=x.new_zeros(1,32);context=x.new_zeros(1,32)
            previous=BOS;greedy_score=0.
            for tok in test_pred[i]:
                logits,state,context,_=model.step(torch.tensor([previous]),state,context,mem,keys,mask)
                greedy_score+=float(logits.log_softmax(-1)[0,tok]);previous=tok
        seq,ended,score,_=model.beam(x,length,width=3)
        if seq!=test_pred[i]:
            beam_differences.append({'index':i,'reference':letters(test['targets'][i]),
                'greedy':letters(test_pred[i]),'beam3':letters(seq),
                'greedy_log_probability':greedy_score,'beam3_log_probability':score})
    return {'selected_repeated_test':selected,'test_error':None if bad is None else example(test,test_pred,test_att,bad),
            'long_error':example(longer,long_pred,long_att,longbad),'beam_different_predictions':beam_differences}

def save_figure(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,dpi=160,bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str((FIG/name).relative_to(ROOT)).replace('\\','/')

def make_figures(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False})
    files=[]
    ds=results['downsampling']
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),constrained_layout=True)
    axes[0,0].plot(range(1,9),ds['input'],'o-',label='original')
    axes[0,0].plot(range(1,9),np.array(ds['swapped_pairs']).flatten(),'s--',label='swap inside each pair')
    axes[0,0].set(title='Order changes; pair means stay identical',xlabel='Frame',ylabel='Feature');axes[0,0].legend(fontsize=9)
    axes[0,1].imshow(ds['pair_concat'],aspect='auto',cmap='Blues')
    axes[0,1].set(title='Pair concatenation: 8 x 1 -> 4 x 2',xlabel='Within-pair feature',ylabel='Pair',xticks=[0,1],yticks=range(4),yticklabels=[1,2,3,4])
    for i,row in enumerate(ds['pair_concat']):
        for j,value in enumerate(row):axes[0,1].text(j,i,str(int(value)),ha='center',va='center',color='black')
    axes[1,0].plot(range(1,5),ds['pair_mean'],'o-',label='pair mean')
    axes[1,0].plot(range(1,5),ds['alternate_frames'],'s--',label='every other frame')
    axes[1,0].set(title='Two different ways to retain four positions',xlabel='Output position',ylabel='Feature');axes[1,0].legend(fontsize=9)
    axes[1,1].plot(range(1,9),ds['dilation2_stride1'],'o-',label='dilation 2, stride 1: length 8')
    axes[1,1].plot([1,3,5,7],ds['dilation2_stride2'],'s--',label='dilation 2, stride 2: length 4')
    axes[1,1].set(title='Dilation widens context; stride sets spacing',xlabel='Original-grid position',ylabel='Convolution output');axes[1,1].legend(fontsize=9)
    files.append(save_figure(fig,'01-downsampling.png'))

    a=results['attention'];fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    axes[0].bar(range(1,5),a['alpha']);axes[0].set(title='Additive attention',xlabel='Memory position',ylabel='Weight')
    for i,p in enumerate(a['alpha']):axes[0].text(i+1,p+.01,f'{p:.3f}',ha='center')
    axes[0].set_ylim(0,.6)
    axes[1].bar(np.arange(5)-.17,a['padded_unmasked_alpha'],.34,label='No mask')
    axes[1].bar(np.arange(5)+.17,a['padded_masked_alpha'],.34,label='Mask padding')
    axes[1].set_xticks(range(5),['1','2','3','4','PAD']);axes[1].set(title='A large padding vector can steal attention',ylabel='Weight');axes[1].legend(fontsize=9)
    axes[2].bar(range(1,5),a['autograd_energy_gradient'],label='d loss / d energy')
    axes[2].axhline(0,color='black',linewidth=.8)
    axes[2].set(title='Context loss trains alignment scores',xlabel='Memory position',ylabel='Gradient')
    files.append(save_figure(fig,'02-attention-and-gradient.png'))

    b=results['beam'];fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    paths=b['all_paths'];colors=['#d35400' if p['sequence']=='BBB' else '#277da1' if p['sequence']=='ABB' else '#adb5bd' for p in paths]
    axes[0].bar([p['sequence'] for p in paths],[p['probability'] for p in paths],color=colors)
    axes[0].set(title='All eight paths (EOS has probability 1)',ylabel='Full sequence probability')
    axes[1].plot([1,2,3],[b['beam1']['history'][i][0]['probability'] for i in range(3)],'o-',label='Width 1: ABB')
    axes[1].plot([1,2,3],[max(p['probability'] for p in b['beam2']['history'][i]) for i in range(3)],'s--',label='Width 2: BBB')
    axes[1].set(title='Best surviving prefix at each depth',xlabel='Letters generated',ylabel='Cumulative probability',xticks=[1,2,3]);axes[1].legend()
    files.append(save_figure(fig,'03-beam-search.png'))

    tf=results['teacher_forcing'];fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    modes=['teacher_forcing','argmax_feedback'];x=np.arange(2)
    axes[0].bar(x-.17,tf[modes[0]]['second_probabilities'],.34,label='Feed correct token 1')
    axes[0].bar(x+.17,tf[modes[1]]['second_probabilities'],.34,label='Feed argmax token 0')
    axes[0].set(title='Same target 0, different previous input',xticks=x,xticklabels=['token 0','token 1'],ylabel='Second-step probability');axes[0].legend(fontsize=9)
    for j,mode in enumerate(modes):axes[1].bar(x+(.34*j-.17),tf[mode]['first_state_gradient'],.34,label=mode.replace('_',' '))
    axes[1].axhline(0,color='black',linewidth=.8)
    axes[1].set(title='Second loss still reaches first hidden state',xticks=x,xticklabels=['h1[0]','h1[1]'],ylabel='d second loss / d h1');axes[1].legend(fontsize=9)
    files.append(save_figure(fig,'04-teacher-forcing-gradient.png'))

    loc=results['location'];fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for pos,col in [(1,'#277da1'),(4,'#d35400')]:
        rec=loc[f'previous_position_{pos}']
        axes[0].plot(range(1,7),rec['location_feature'],'o-',label=f'Previous peak at {pos}',color=col)
        axes[1].plot(range(1,7),rec['alpha'],'o-',label=f'Previous peak at {pos}',color=col)
    axes[0].set(title='Convolution moves the previous focus right',xlabel='Memory position',ylabel='Location feature');axes[0].legend(fontsize=9)
    axes[1].plot(range(1,7),loc['content_only_alpha'],'k--',label='Content only: equal peaks')
    axes[1].set(title='Same content; different location history',xlabel='Memory position',ylabel='Attention weight');axes[1].legend(fontsize=9)
    files.append(save_figure(fig,'05-location-aware.png'))

    history=results['training']['history'];fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for key,label in [('train_teacher_nll','512 training utterances'),('test_teacher_nll','128 test utterances')]:
        axes[0].plot([r['step'] for r in history],[r[key] for r in history],label=label)
    axes[0].set(title='Loss uses ground-truth previous tokens',xlabel='Update step',ylabel='Teacher-forced NLL');axes[0].legend(fontsize=9)
    axes[1].plot([r['step'] for r in history],[r['test_greedy_exact']*100 for r in history],'o-')
    axes[1].set(title='Recognition feeds its own predictions',xlabel='Update step',ylabel='Exact test utterances (%)',ylim=(0,105))
    files.append(save_figure(fig,'06-training-and-decoding.png'))

    ex=results['model_probes']['selected_repeated_test'];fig,axes=plt.subplots(2,1,figsize=(11,6.5),constrained_layout=True)
    im=axes[0].imshow(np.array(ex['features']).T,aspect='auto',origin='lower',cmap='viridis')
    axes[0].set(title=f"Synthetic test: {ex['reference_text']} -> {ex['prediction_text']}",xlabel='Acoustic frame',ylabel='Feature channel',yticks=range(4),yticklabels=list('ABCD'))
    for token,(start,end) in zip(without_eos(ex['reference']),ex['token_spans']):
        axes[0].axvline(start-.5,color='white',alpha=.6);axes[0].text((start+end-1)/2,3.12,TOKENS[token],ha='center',va='center',color='black',fontsize=10,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    im=axes[1].imshow(ex['greedy_attention'],aspect='auto',origin='upper',cmap='magma',vmin=0)
    axes[1].set(title='Learned attention during greedy decoding',xlabel='Memory position (one per two acoustic frames)',ylabel='Emitted token',
        yticks=range(len(ex['prediction'])),yticklabels=[TOKENS[t] for t in ex['prediction']])
    fig.colorbar(im,ax=axes[1],label='Attention weight',shrink=.9)
    files.append(save_figure(fig,'07-learned-alignment.png'))

    metrics=results['training']['metrics'];keys=['train','test','longer'];labels=['Train\\n2-5 tokens','Test\\n2-5 tokens','Longer\\n6-8 tokens']
    labels=[s.replace('\\n','\n') for s in labels]
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    axes[0].bar(labels,[100*metrics[k]['exact_accuracy'] for k in keys],color=['#adb5bd','#277da1','#d35400'])
    axes[0].set(title='Whole utterance + EOS',ylabel='Exact accuracy (%)',ylim=(0,110))
    for i,k in enumerate(keys):axes[0].text(i,100*metrics[k]['exact_accuracy']+2,f"{metrics[k]['exact_count']}/{metrics[k]['utterances']}",ha='center')
    axes[1].bar(labels,[100*metrics[k]['token_error_rate'] for k in keys],color=['#adb5bd','#277da1','#d35400'])
    axes[1].set(title='Edit errors / reference tokens',ylabel='Token error rate (%)')
    err=results['model_probes']['long_error'];im=axes[2].imshow(err['greedy_attention'],aspect='auto',cmap='magma')
    axes[2].set(title=f"Long example\n{err['reference_text']} -> {err['prediction_text']}",xlabel='Memory position',
        yticks=range(len(err['prediction'])),yticklabels=[TOKENS[t] for t in err['prediction']])
    files.append(save_figure(fig,'08-length-generalization.png'))
    return files

def run(steps=1200):
    model,training,train,test,longer=train_model(steps)
    results={'training':training,'downsampling':downsampling_lab(),'attention':attention_lab(),
             'beam':beam_lab(),'teacher_forcing':teacher_forcing_lab(),'location':location_lab(),
             'model_probes':model_probes(model,train,test,longer),
             'versions':{'torch':torch.__version__,'numpy':np.__version__}}
    results['figures']=make_figures(results)
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=1200)
    parser.add_argument('--reuse-trained',action='store_true',help='Build probes/figures from the saved weights; skip training.')
    args=parser.parse_args()
    if args.reuse_trained:
        torch.set_num_threads(1)
        model=TinyLAS();model.load_state_dict(torch.load(OUT/'tiny-las-weights.pt',map_location='cpu',weights_only=True)['state_dict'])
        training=json.loads((OUT/'training-results.json').read_text(encoding='utf-8'))
        train=make_dataset(512,101);test=make_dataset(128,202);longer=make_dataset(64,303,6,8)
        results={'training':training,'downsampling':downsampling_lab(),'attention':attention_lab(),'beam':beam_lab(),
            'teacher_forcing':teacher_forcing_lab(),'location':location_lab(),'model_probes':model_probes(model,train,test,longer),
            'versions':{'torch':torch.__version__,'numpy':np.__version__}}
        results['figures']=make_figures(results)
        (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else: results=run(args.steps)
    print('FINISHED',json.dumps({'parameter_count':results['training']['parameter_count'],'steps':results['training']['steps'],
          'figures':results['figures'],'attention_gradient_difference':results['attention']['gradient_max_abs_difference']}),flush=True)
