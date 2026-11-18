"""Small ELMo-inspired biLM and causal Transformer for the 2019 lecture.
Run: python experiments/elmo_bert_gpt2019.py
All training uses CPU. Results preserve the synthetic corpus, split, weights and probes.
"""
from pathlib import Path
import argparse, copy, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'experiments/output/elmo-bert-gpt-2019'
FIG = ROOT / 'assets/diagrams/elmo-bert-gpt-2019'
SEED = 20190606
D = 24

def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def build_data():
    subjects = ['anna', 'ben', 'cora', 'dan', 'ella', 'finn', 'grace', 'hugo']
    actions = ['visited', 'approached', 'reached', 'left']
    times = ['today', 'yesterday', 'early', 'quietly']
    tails = [
        [('deposit','money'),('withdraw','cash'),('borrow','funds'),('save','earnings')],
        [('watch','ducks'),('catch','fish'),('collect','stones'),('enjoy','water')],
        [('donate','blood'),('store','plasma'),('process','samples'),('supply','hospitals')]
    ]
    groups = [(s,a,t) for s in subjects for a in actions for t in times]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(groups))
    split_group = {int(g): 'train' if i < 80 else 'dev' if i < 104 else 'test' for i,g in enumerate(order)}
    rows = []
    for group,(s,a,t) in enumerate(groups):
        for sense in range(3):
            for tail_id,(verb,noun) in enumerate(tails[sense]):
                words = ['<bos>', s, a, 'the', 'bank', 'to', verb, noun, t, '<eos>']
                rows.append({'index':len(rows),'group':group,'split':split_group[group],'words':words,
                             'sense':sense,'action':actions.index(a),'tail_id':tail_id})
    vocab = ['<pad>','<bos>','<eos>'] + sorted({w for r in rows for w in r['words']} - {'<bos>','<eos>'})
    word_to_id = {w:i for i,w in enumerate(vocab)}
    tokens = torch.tensor([[word_to_id[w] for w in r['words']] for r in rows], dtype=torch.long)
    splits = {s:torch.tensor([r['index'] for r in rows if r['split']==s]) for s in ['train','dev','test']}
    labels = {s:torch.tensor([r[s] for r in rows], dtype=torch.long) for s in ['sense','action']}
    return rows, vocab, tokens, splits, labels

class BiLM(nn.Module):
    def __init__(self, vocab_size, width=D):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.forward_layers = nn.ModuleList([nn.LSTM(width,width,batch_first=True) for _ in range(2)])
        self.backward_layers = nn.ModuleList([nn.LSTM(width,width,batch_first=True) for _ in range(2)])
        self.output = nn.Linear(width, vocab_size)  # shared across directions

    def encode(self, tokens):
        e = self.embedding(tokens)
        f, b = e, e.flip(1)
        fs, bs = [], []
        for layer in self.forward_layers:
            f,_ = layer(f); fs.append(f)
        for layer in self.backward_layers:
            b,_ = layer(b); bs.append(b.flip(1))
        return e, fs, bs

    def losses(self, tokens):
        _, fs, bs = self.encode(tokens)
        forward = F.cross_entropy(self.output(fs[-1][:,:-1]).reshape(-1,self.output.out_features),
                                  tokens[:,1:].reshape(-1))
        backward = F.cross_entropy(self.output(bs[-1][:,1:]).reshape(-1,self.output.out_features),
                                   tokens[:,:-1].reshape(-1))
        return forward, backward

    def bank_layers(self, tokens):
        e,fs,bs = self.encode(tokens)
        h0 = torch.cat([e[:,4],e[:,4]],-1)
        layers = torch.stack([h0] + [torch.cat([f[:,4],b[:,4]],-1) for f,b in zip(fs,bs)],1)
        return layers, fs[-1][:,4], bs[-1][:,4]

class CausalBlock(nn.Module):
    def __init__(self, width=D, heads=2):
        super().__init__()
        self.width, self.heads = width, heads
        self.qkv = nn.Linear(width,3*width)
        self.proj = nn.Linear(width,width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ff1, self.ff2 = nn.Linear(width,2*width), nn.Linear(2*width,width)

    def forward(self, x):
        b,t,d=x.shape; z=self.norm1(x)
        q,k,v=self.qkv(z).chunk(3,-1)
        q,k,v=[a.reshape(b,t,self.heads,d//self.heads).transpose(1,2) for a in [q,k,v]]
        scores=q@k.transpose(-1,-2)/math.sqrt(d//self.heads)
        scores=scores.masked_fill(torch.ones(t,t,dtype=torch.bool,device=x.device).triu(1),float('-inf'))
        weights=scores.softmax(-1)
        x=x+self.proj((weights@v).transpose(1,2).reshape(b,t,d))
        x=x+self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x,weights

class CausalLM(nn.Module):
    def __init__(self,vocab_size,length=10,width=D):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,width)
        self.position=nn.Embedding(length,width)
        self.blocks=nn.ModuleList([CausalBlock(width) for _ in range(2)])
        self.norm=nn.LayerNorm(width)
        self.output=nn.Linear(width,vocab_size)

    def forward(self,tokens):
        x=self.embedding(tokens)+self.position(torch.arange(tokens.shape[1],device=tokens.device))[None]
        hs,att=[],[]
        for block in self.blocks:
            x,a=block(x);hs.append(x);att.append(a)
        x=self.norm(x)
        return self.output(x),hs,att,x

    def loss(self,tokens):
        logits,_,_,_=self(tokens[:,:-1])
        return F.cross_entropy(logits.reshape(-1,self.output.out_features),tokens[:,1:].reshape(-1))

def measure_models(bilm, causal, tokens, splits):
    result={}
    with torch.no_grad():
        for split, ids in splits.items():
            f,b=bilm.losses(tokens[ids]);c=causal.loss(tokens[ids])
            result[split]={'forward_nll':float(f),'backward_nll':float(b),'causal_nll':float(c),
                           'forward_ppl':math.exp(float(f)),'backward_ppl':math.exp(float(b)),
                           'causal_ppl':math.exp(float(c)),'sentences':len(ids),'targets_per_direction':len(ids)*9}
    return result

def train_models(tokens,splits,vocab_size,out,steps=800):
    torch.manual_seed(SEED)
    bilm=BiLM(vocab_size)
    torch.manual_seed(SEED+1)
    causal=CausalLM(vocab_size)
    initial=copy.deepcopy(bilm.state_dict())
    torch.save(initial,out/'bilm-initial.pt')
    torch.save(causal.state_dict(),out/'causal-initial.pt')
    opt_b=torch.optim.Adam(bilm.parameters(),lr=.004)
    opt_c=torch.optim.Adam(causal.parameters(),lr=.003)
    rng=np.random.default_rng(SEED+2)
    plan=torch.tensor(rng.choice(splits['train'].numpy(),size=(steps,64),replace=True))
    np.save(out/'training-batches.npy',plan.numpy())
    trace=[{'step':0,**measure_models(bilm,causal,tokens,splits)}]
    started=time.monotonic()
    for step,ids in enumerate(plan,1):
        x=tokens[ids]
        opt_b.zero_grad();f,b=bilm.losses(x);((f+b)/2).backward()
        nn.utils.clip_grad_norm_(bilm.parameters(),5);opt_b.step()
        opt_c.zero_grad();loss=causal.loss(x);loss.backward()
        nn.utils.clip_grad_norm_(causal.parameters(),5);opt_c.step()
        if step%100==0 or step==steps:
            trace.append({'step':step,**measure_models(bilm,causal,tokens,splits)})
            print(json.dumps({'step':step,'dev_bilm_nll':(trace[-1]['dev']['forward_nll']+trace[-1]['dev']['backward_nll'])/2,
                              'dev_causal_nll':trace[-1]['dev']['causal_nll']}),flush=True)
    torch.save(bilm.state_dict(),out/'bilm-final.pt')
    torch.save(causal.state_dict(),out/'causal-final.pt')
    dump(out/'training-trace.json',trace)
    return bilm,causal,initial,trace,time.monotonic()-started

class Probe(nn.Module):
    def __init__(self,width,classes,mode):
        super().__init__()
        self.mode=mode
        if mode=='mix':
            self.mix_logits=nn.Parameter(torch.zeros(3))
            self.gamma=nn.Parameter(torch.ones(()))
        self.classifier=nn.Linear(width,classes)

    def feature(self,layers,forward,backward):
        if self.mode=='mix':
            return self.gamma*(self.mix_logits.softmax(0)[None,:,None]*layers).sum(1)
        if self.mode=='forward':return forward
        if self.mode=='backward':return backward
        return layers[:,int(self.mode[-1])]

    def forward(self,layers,forward,backward):
        return self.classifier(self.feature(layers,forward,backward))

def train_probes(bilm,initial,tokens,splits,labels,out,steps=300):
    random_bilm=BiLM(bilm.output.out_features);random_bilm.load_state_dict(initial)
    for model in [bilm,random_bilm]:
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
    with torch.no_grad():
        layers,fw,bw=bilm.bank_layers(tokens)
        random_layers,random_fw,random_bw=random_bilm.bank_layers(tokens)
    np.savez_compressed(out/'representations.npz',layers=layers.numpy(),forward=fw.numpy(),backward=bw.numpy(),
                        random_layers=random_layers.numpy(),random_forward=random_fw.numpy(),random_backward=random_bw.numpy())
    records=[];models={}
    for task,classes in [('sense',3),('action',4)]:
        for stage,modes,features in [('trained',['layer0','layer1','layer2','mix','forward','backward'],(layers,fw,bw)),
                                      ('random',['mix'],(random_layers,random_fw,random_bw))]:
            for mode in modes:
                torch.manual_seed(SEED+10+classes)
                probe=Probe(D if mode in ['forward','backward'] else 2*D,classes,mode)
                opt=torch.optim.Adam(probe.parameters(),lr=.03)
                for step in range(steps):
                    opt.zero_grad();logits=probe(*[a[splits['train']] for a in features])
                    loss=F.cross_entropy(logits,labels[task][splits['train']]);loss.backward();opt.step()
                rec={'task':task,'stage':stage,'mode':mode,'updates':steps,'parameters':sum(p.numel() for p in probe.parameters())}
                with torch.no_grad():
                    all_logits=probe(*features)
                    for split,ids in splits.items():
                        pred=all_logits[ids].argmax(-1)
                        rec[split]={'correct':int((pred==labels[task][ids]).sum()),'total':len(ids),
                                    'accuracy':float((pred==labels[task][ids]).float().mean()),
                                    'cross_entropy':float(F.cross_entropy(all_logits[ids],labels[task][ids]))}
                    if mode=='mix':rec.update(weights=probe.mix_logits.softmax(0).tolist(),gamma=float(probe.gamma))
                key=f'{stage}-{task}-{mode}'
                torch.save(probe.state_dict(),out/(key+'.pt'))
                np.save(out/(key+'-logits.npy'),all_logits.detach().numpy())
                records.append(rec);models[key]=probe
    dump(out/'probes.json',records)
    return records,models,(layers,fw,bw)

def counterfactuals(bilm,causal,tokens,rows,vocab,models,features,out):
    # All twelve continuations from the first test prefix; first tail per sense.
    group=next(r['group'] for r in rows if r['split']=='test')
    ids=[r['index'] for r in rows if r['group']==group and r['tail_id']==0]
    x=tokens[ids]
    with torch.no_grad():
        l,f,b=bilm.bank_layers(x)
        mix=models['trained-sense-mix'].feature(l,f,b)
        logits,hs,att,final=causal(x)
    matrices={'token':l[:,0].numpy(),'bilm_layer1':l[:,1].numpy(),'bilm_layer2':l[:,2].numpy(),
              'forward_layer2':f.numpy(),'backward_layer2':b.numpy(),'sense_mix':mix.numpy(),
              'causal_final':final[:,4].numpy()}
    rec={'group':group,'indices':ids,'sentences':[' '.join(rows[i]['words'][1:-1]) for i in ids],
         'bank_index_zero_based':4,'matrices':{}}
    for name,a in matrices.items():
        n=a/np.linalg.norm(a,axis=1,keepdims=True)
        rec['matrices'][name]={'cosine':(n@n.T).tolist(),'max_abs_change_from_first':np.abs(a-a[:1]).max(axis=1).tolist()}
    np.savez_compressed(out/'counterfactual.npz',**matrices,causal_logits=logits.numpy(),
                        causal_attention=torch.stack(att).numpy(),causal_hidden=torch.stack(hs).numpy())
    dump(out/'counterfactual.json',rec)
    return rec

def generate(causal,rows,vocab,out):
    toid={w:i for i,w in enumerate(vocab)};records=[]
    prompts=[['<bos>','anna','visited','the','bank','to'],
             ['<bos>','hugo','reached','the','bank','to','donate']]
    for pi,prompt in enumerate(prompts):
        for temperature in [0.0,.7,1.3]:
            gen=torch.Generator().manual_seed(SEED+pi)
            ids=[toid[w] for w in prompt];steps=[]
            while len(ids)<10 and ids[-1]!=toid['<eos>']:
                with torch.no_grad():logits=causal(torch.tensor([ids]))[0][0,-1]
                p=logits.softmax(-1) if temperature==0 else (logits/temperature).softmax(-1)
                nxt=int(logits.argmax()) if temperature==0 else int(torch.multinomial(p,1,generator=gen))
                top=p.topk(5)
                steps.append({'prefix':[vocab[i] for i in ids],'next':vocab[nxt],'probability':float(p[nxt]),
                              'top5':[{'token':vocab[int(i)],'p':float(v)} for i,v in zip(top.indices,top.values)]})
                ids.append(nxt)
            records.append({'prompt':prompt,'temperature':temperature,'tokens':[vocab[i] for i in ids],'steps':steps})
    dump(out/'generations.json',records);return records

def pca2(x):
    z=x-x.mean(0)
    if np.max(np.abs(z))<1e-7:return np.zeros((len(x),2))
    _,_,v=np.linalg.svd(z,full_matrices=False)
    return z@v[:2].T

def make_figures(results,out=DEFAULT_OUT,fig=FIG):
    fig.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.titlesize':12,'figure.dpi':150})
    trace=results['training_trace']
    f,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for split,ls in [('train','-'),('dev','--')]:
        for key,label,color in [('forward_nll','forward LSTM','#2166ac'),('backward_nll','backward LSTM','#b2182b'),('causal_nll','causal Transformer','#00876c')]:
            axs[0].plot([r['step'] for r in trace],[r[split][key] for r in trace],ls,color=color,label=label+' '+split)
    axs[0].set(xlabel='Optimizer updates per language model',ylabel='NLL per predicted token',title='Same 960 training sentences / fixed updates')
    axs[0].legend(fontsize=8)
    last=trace[-1]['test'];keys=['forward_nll','backward_nll','causal_nll']
    axs[1].bar(['Forward','Backward','Causal'],[last[k] for k in keys],color=['#2166ac','#b2182b','#00876c'])
    for i,k in enumerate(keys):axs[1].text(i,last[k]+.015,f'{last[k]:.4f}',ha='center')
    axs[1].set(ylabel='Held-out NLL / token',title='288 held-out sentences / 24 held-out groups')
    f.savefig(fig/'01-language-models.png');plt.close(f)
    rep=np.load(out/'representations.npz');rows=results['dataset']['rows']
    ids=np.array([r['index'] for r in rows if r['split']=='test']);sense=np.array([r['sense'] for r in rows])[ids]
    mix=next(r for r in results['probes'] if r['task']=='sense' and r['stage']=='trained' and r['mode']=='mix')
    a=rep['layers'];mixed=mix['gamma']*(a*np.array(mix['weights'])[None,:,None]).sum(1)
    f,axs=plt.subplots(1,4,figsize=(12,3.4),layout='constrained')
    for ax,data,title in zip(axs,[a[:,0],a[:,1],a[:,2],mixed],['Type lookup','LSTM layer 1','LSTM layer 2','Learned sense mix']):
        xy=np.zeros((len(ids),2)) if title=='Type lookup' else pca2(data[ids])
        for c,label,color in zip(range(3),['Finance','River','Blood'],['#0072b2','#009e73','#d55e00']):
            ax.scatter(xy[sense==c,0],xy[sense==c,1],s=12,alpha=.55,label=label,color=color)
        if title=='Type lookup':
            ax.set(xlim=(-1,1),ylim=(-1,1))
            ax.annotate('288 identical\nbank vectors',(0,0),xytext=(-.8,.5),fontsize=9)
        ax.set(title=title,xlabel='PC1 (separate fit per panel)',ylabel='PC2')
    axs[-1].legend(fontsize=8)
    f.savefig(fig/'02-contextual-bank.png');plt.close(f)
    modes=['layer0','forward','backward','layer1','layer2','mix'];labels=['Type','Fwd 2','Bwd 2','Layer 1','Layer 2','Mix']
    f,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,task,title in zip(axs,['sense','action'],['Read the right context: bank sense','Read the left context: prefix action']):
        vals=[next(r['test']['accuracy'] for r in results['probes'] if r['stage']=='trained' and r['task']==task and r['mode']==m) for m in modes]
        vals.append(next(r['test']['accuracy'] for r in results['probes'] if r['stage']=='random' and r['task']==task))
        ax.bar(labels+['Random\nmix'],vals,color=['#999999','#2166ac','#b2182b','#56b4e9','#e69f00','#009e73','#cc79a7'])
        for i,v in enumerate(vals):ax.text(i,v+.018,f'{v:.1%}',ha='center',fontsize=8)
        ax.set(ylim=(0,1.15),ylabel='288 held-out sentences: accuracy',title=title)
        ax.tick_params(axis='x',labelsize=9)
    f.savefig(fig/'03-frozen-probes.png');plt.close(f)
    mixes=[next(r for r in results['probes'] if r['stage']=='trained' and r['task']==task and r['mode']=='mix') for task in ['sense','action']]
    f,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,r in zip(axs,mixes):
        ax.bar(['Type','Layer 1','Layer 2'],r['weights'],color=['#999999','#56b4e9','#e69f00'])
        for i,w in enumerate(r['weights']):ax.text(i,w+.015,f'{w:.4f}',ha='center')
        ax.set(ylim=(0,1.1),ylabel='Softmax layer weight',title=f"{r['task']} probe / gamma={r['gamma']:.4f}")
    f.savefig(fig/'04-layer-mixtures.png');plt.close(f)
    cf=results['counterfactual'];names=['token','forward_layer2','backward_layer2','bilm_layer2','sense_mix','causal_final']
    change=np.array([cf['matrices'][name]['max_abs_change_from_first'][1:] for name in names])
    f,ax=plt.subplots(figsize=(7,5.2),layout='constrained')
    im=ax.imshow(change,vmin=0,vmax=change.max(),cmap='Blues',aspect='auto')
    for i in range(6):
        for j in range(2):ax.text(j,i,f'{change[i,j]:.7f}',ha='center',va='center',color='white' if change[i,j]>.55*change.max() else 'black')
    ax.set(title='Same prefix through bank; change only the continuation',xlabel='Reference: to deposit money',ylabel='Representation at bank',xticks=[0,1],xticklabels=['to watch ducks','to donate blood'],yticks=range(6),yticklabels=['Type lookup','Forward LSTM layer 2','Backward LSTM layer 2','Concatenated layer 2','Sense mixture','Causal Transformer'])
    f.colorbar(im,ax=ax,label='Maximum absolute coordinate change')
    f.savefig(fig/'05-same-prefix.png');plt.close(f)
    return [str(p.relative_to(ROOT)).replace('\\','/') for p in sorted(fig.glob('*.png'))]

def run(steps=800,probe_steps=300,out=DEFAULT_OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(SEED)
    rows,vocab,tokens,splits,labels=build_data()
    dataset={'source':'Self-authored fixed templates. Three bank senses are experiment labels. No external corpus.',
             'split_rule':'128 (subject, action, time) groups shuffled once; 80 train / 24 dev / 24 test; all 12 continuations stay together.',
             'rows':rows,'vocabulary':vocab,'bank_index_zero_based':4}
    statistics={}
    for task,n in [('sense',3),('action',4)]:
        statistics[task]={s:np.bincount([x[task] for x in rows if x['split']==s],minlength=n).tolist() for s in ['train','dev','test']}
        majority=int(np.argmax(statistics[task]['train']))
        statistics[task]['train_majority_label']=majority
        statistics[task]['train_majority_test_correct']=statistics[task]['test'][majority]
    dump(out/'split-statistics.json',{'split_class_counts':statistics})
    dump(out/'dataset.json',dataset)
    np.savez_compressed(out/'data.npz',tokens=tokens.numpy(),**{s:ids.numpy() for s,ids in splits.items()},
                        **{s:y.numpy() for s,y in labels.items()})
    bilm,causal,initial,trace,elapsed=train_models(tokens,splits,len(vocab),out,steps)
    probes,models,features=train_probes(bilm,initial,tokens,splits,labels,out,probe_steps)
    cf=counterfactuals(bilm,causal,tokens,rows,vocab,models,features,out)
    generations=generate(causal,rows,vocab,out)
    config={'seed':SEED,'width':D,'vocab_size':len(vocab),'sequence_length':10,'lm_steps_each':steps,
            'probe_steps_each':probe_steps,'probe_count':len(probes),'device':'cpu','threads':2,'torch':torch.__version__,
            'bilm_parameters':sum(p.numel() for p in bilm.parameters()),'causal_parameters':sum(p.numel() for p in causal.parameters()),
            'training_elapsed_seconds':elapsed,
            'evaluation':'Train/dev monitored at 0 and every 100 steps. Fixed final checkpoint; test scores reported on same schedule for the saved teaching trace. No selection.',
            'architecture':'BiLM: shared word lookup/output, two separate unidirectional LSTMs per direction. 24 dimensions; token representation duplicated for 48-dim mixture. Causal Transformer: two pre-LN blocks, two heads, width 24, FFN 48, learned positions, no dropout, separate output weights.'}
    dump(out/'config.json',config)
    results={'config':config,'dataset':dataset,'training_trace':trace,'probes':probes,'counterfactual':cf,'generations':generations}
    results['figures']=make_figures(results,out, FIG if out.resolve()==DEFAULT_OUT.resolve() else out/'figures')
    dump(out/'results.json',results)
    print(json.dumps({'complete':True,'config':config,'test':trace[-1]['test'],
                      'probes':[{'task':r['task'],'stage':r['stage'],'mode':r['mode'],'accuracy':r['test']['accuracy']} for r in probes]},ensure_ascii=False),flush=True)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=800);parser.add_argument('--probe-steps',type=int,default=300);parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();run(args.steps,args.probe_steps,args.output)
