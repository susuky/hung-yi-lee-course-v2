"""Recursive Network lesson: six controlled SST routes, real CPU training.
Run from repository root:
.qa/torch-env/Scripts/python.exe experiments/recursive_network2018.py
"""
from __future__ import annotations
import argparse, collections, copy, json, math, pathlib, re, time
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=pathlib.Path(__file__).resolve().parents[1]
DATA=ROOT/'sources/datasets/recursive2018-sst'
OUT=ROOT/'experiments/output/recursive-network-2018'
ROUTES=['mean_root','tree_rnn_root','chain_rnn_root','tree_rnn_all','rntn_all','tree_lstm_all']
D=16
@dataclass
class Node:
    label:int
    word:str|None=None
    left:'Node|None'=None
    right:'Node|None'=None
    def tokens(self):
        return [self.word] if self.word is not None else self.left.tokens()+self.right.tokens()
def parse_tree(line):
    toks=re.findall(r'\(|\)|[^ \t\r\n()]+',line);p=0
    def rec():
        nonlocal p
        assert toks[p]=='(';p+=1;y=int(toks[p]);p+=1
        if toks[p]!='(':
            n=Node(y,word=toks[p]);p+=1
        else:
            left=rec();right=rec();n=Node(y,left=left,right=right)
        assert toks[p]==')';p+=1
        return n
    n=rec();assert p==len(toks);return n
def left_chain(node):
    leaves=[]
    def rec(n):
        if n.word is not None:leaves.append(Node(n.label,n.word))
        else:rec(n.left);rec(n.right)
    rec(node);n=leaves[0]
    for leaf in leaves[1:]:n=Node(2,left=n,right=leaf)
    n.label=node.label
    return n
def prepare():
    selected={};manifest={}
    for split,cap,offset in [('train',1800,0),('dev',300,1),('test',500,2)]:
        lines=(DATA/(split+'.txt')).read_text(encoding='utf-8').splitlines()
        records=[(i,parse_tree(line),line)for i,line in enumerate(lines)]
        eligible=[r for r in records if 2<=len(r[1].tokens())<=24]
        ix=np.random.default_rng(20261114+offset).permutation(len(eligible))[:cap]
        chosen=[eligible[int(i)]for i in ix];selected[split]=chosen
        manifest[split]={'full_count':len(records),'eligible_count':len(eligible),'count':len(chosen),'original_indices':[r[0]for r in chosen],'root_label_counts':dict(sorted(collections.Counter(r[1].label for r in chosen).items()))}
    counts=collections.Counter(w.lower()for _,t,_ in selected['train']for w in t.tokens())
    vocab={'<pad>':0,'<unk>':1}
    for w in sorted(w for w,c in counts.items()if c>=2):vocab[w]=len(vocab)
    for split,records in selected.items():
        words=[w.lower()for _,t,_ in records for w in t.tokens()]
        manifest[split]['token_count']=len(words)
        manifest[split]['oov_token_count']=sum(w not in vocab for w in words)
        manifest[split]['node_count']=sum(2*len(t.tokens())-1 for _,t,_ in records)
        manifest[split]['mean_length']=float(np.mean([len(t.tokens())for _,t,_ in records]))
    return selected,vocab,manifest
def collate(nodes,vocab):
    rows=[];roots=[];depths=[];starts=[];ends=[];all_words=[]
    def add(n):
        start=len(all_words)
        if n.word is not None:
            word_id=vocab.get(n.word.lower(),1);all_words.append(word_id)
            idx=len(rows);rows.append([word_id,-1,-1,n.label]);depth=0
        else:
            li,ld=add(n.left);ri,rd=add(n.right)
            idx=len(rows);rows.append([0,li,ri,n.label]);depth=1+max(ld,rd)
        depths.append(depth);starts.append(start);ends.append(len(all_words));return idx,depth
    for n in nodes:roots.append(add(n)[0])
    a=torch.tensor(rows,dtype=torch.long)
    levels=[torch.tensor([i for i,d in enumerate(depths)if d==dep],dtype=torch.long)for dep in range(1,max(depths)+1)]
    return {'a':a,'roots':torch.tensor(roots,dtype=torch.long),'leaf':torch.where(a[:,1]<0)[0],'levels':levels,'starts':torch.tensor(starts),'ends':torch.tensor(ends),'words':torch.tensor(all_words,dtype=torch.long)}
class Model(nn.Module):
    def __init__(self,route,nv,d=D):
        super().__init__();self.route=route;self.d=d
        self.embedding=nn.Embedding(nv,d,padding_idx=0)
        nn.init.normal_(self.embedding.weight,0,.08)
        with torch.no_grad():self.embedding.weight[0].zero_()
        self.classifier=nn.Linear(d,5)
        if route=='mean_root':self.mean_project=nn.Linear(d,d)
        elif route=='tree_lstm_all':
            self.leaf_gate=nn.Linear(d,3*d)
            self.compose=nn.Linear(2*d,5*d)
            with torch.no_grad():self.compose.bias[d:3*d].fill_(1.)
        else:
            self.compose=nn.Linear(2*d,d)
            if route=='rntn_all':self.tensor=nn.Parameter(torch.randn(d,2*d,2*d)*.01)
    def forward(self,b,return_states=False):
        a=b['a'];n=len(a);d=self.d
        if self.route=='mean_root':
            emb=self.embedding(b['words']);cs=torch.cat([emb.new_zeros(1,d),emb.cumsum(0)])
            means=(cs[b['ends']]-cs[b['starts']])/(b['ends']-b['starts']).unsqueeze(1)
            h=torch.tanh(self.mean_project(means));c=None
        else:
            h=self.embedding.weight.new_zeros(n,d);leaf=b['leaf'];emb=self.embedding(a[leaf,0])
            c=None
            if self.route=='tree_lstm_all':
                i,o,u=self.leaf_gate(emb).chunk(3,1);cl=torch.sigmoid(i)*torch.tanh(u);hl=torch.sigmoid(o)*torch.tanh(cl)
                c=h.new_zeros(n,d).index_copy(0,leaf,cl);h=h.index_copy(0,leaf,hl)
            else:h=h.index_copy(0,leaf,emb)
            for idx in b['levels']:
                left=a[idx,1];right=a[idx,2];z=torch.cat([h[left],h[right]],1)
                if self.route=='tree_lstm_all':
                    i,fl,fr,o,u=self.compose(z).chunk(5,1)
                    ci=torch.sigmoid(i)*torch.tanh(u)+torch.sigmoid(fl)*c[left]+torch.sigmoid(fr)*c[right]
                    hi=torch.sigmoid(o)*torch.tanh(ci);c=c.index_copy(0,idx,ci)
                else:
                    pre=self.compose(z)
                    if self.route=='rntn_all':pre=pre+torch.einsum('bi,kij,bj->bk',z,self.tensor,z)
                    hi=torch.tanh(pre)
                h=h.index_copy(0,idx,hi)
        logits=self.classifier(h)
        return (logits,h,c)if return_states else logits
def confusion_metrics(y,p,k=5):
    cm=np.zeros((k,k),dtype=int)
    np.add.at(cm,(np.asarray(y),np.asarray(p)),1)
    den=cm.sum(0)+cm.sum(1);f1=np.divide(2*np.diag(cm),den,out=np.zeros(k),where=den!=0)
    return {'accuracy':float(np.trace(cm)/max(cm.sum(),1)),'macro_f1':float(f1.mean()),'confusion':cm.tolist()}
def batches(records,vocab,chain=False,bs=32):
    return [collate([left_chain(t)if chain else t for _,t,_ in records[i:i+bs]],vocab)for i in range(0,len(records),bs)]
@torch.no_grad()
def evaluate(model,bs):
    model.eval();ys=[];ps=[];probs=[];all_y=[];all_p=[];loss_sum=0
    for b in bs:
        logits=model(b);r=b['roots'];y=b['a'][r,3];z=logits[r]
        loss_sum+=F.cross_entropy(z,y,reduction='sum').item();p=z.softmax(1).cpu().numpy()
        ys.extend(y.tolist());ps.extend(p.argmax(1).tolist());probs.extend(p.tolist())
        all_y.extend(b['a'][:,3].tolist());all_p.extend(logits.argmax(1).tolist())
    out=confusion_metrics(ys,ps);out['nll']=loss_sum/len(ys);out['all_node_accuracy']=float(np.mean(np.array(all_y)==all_p))
    return out,{'labels':ys,'predictions':ps,'probabilities':probs}
def model_parameters(model):
    return {'total':sum(p.numel()for p in model.parameters()),'embedding':model.embedding.weight.numel(),'composition':sum(p.numel()for k,p in model.named_parameters()if not k.startswith(('embedding.','classifier.'))),'classifier':sum(p.numel()for p in model.classifier.parameters())}
def probe_trees():
    def leaf(w):return Node(2,word=w)
    def c(a,b):return Node(2,left=a,right=b)
    return {'good':leaf('good'),'bad':leaf('bad'),'not good':c(leaf('not'),leaf('good')),'not bad':c(leaf('not'),leaf('bad')),'very good':c(leaf('very'),leaf('good')),'not (very good)':c(leaf('not'),c(leaf('very'),leaf('good'))),'(not very) good':c(c(leaf('not'),leaf('very')),leaf('good')),'good but boring':c(leaf('good'),c(leaf('but'),leaf('boring'))),'boring but good':c(leaf('boring'),c(leaf('but'),leaf('good')))}
def train_one(route,seed,selected,vocab,epochs=14):
    started=time.perf_counter();torch.manual_seed(seed);model=Model(route,len(vocab))
    opt=torch.optim.Adam(model.parameters(),lr=.006,weight_decay=1e-5)
    is_chain=route=='chain_rnn_root';all_nodes=route.endswith('_all')
    db=batches(selected['dev'],vocab,is_chain);tb=batches(selected['test'],vocab,is_chain)
    initial,_=evaluate(model,db);history=[];best_key=(-1.,float('-inf'));best=None;best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();order=np.random.default_rng(seed*1000+epoch).permutation(len(selected['train']));loss_n=0.;seen=0
        for j in range(0,len(order),32):
            nodes=[selected['train'][int(i)][1]for i in order[j:j+32]]
            b=collate([left_chain(t)for t in nodes]if is_chain else nodes,vocab)
            opt.zero_grad();logits=model(b);idx=torch.arange(len(logits))if all_nodes else b['roots']
            loss=F.cross_entropy(logits[idx],b['a'][idx,3]);loss.backward()
            gradnorm=nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();loss_n+=loss.item()*len(idx);seen+=len(idx)
        dm,_=evaluate(model,db);h={'epoch':epoch,'train_loss':loss_n/seen,'dev_accuracy':dm['accuracy'],'dev_macro_f1':dm['macro_f1'],'dev_nll':dm['nll']}
        history.append(h);key=(dm['accuracy'],-dm['nll'])
        if key>best_key:best_key=key;best=copy.deepcopy(model.state_dict());best_epoch=epoch
        if epoch in [1,epochs]or epoch%4==0:print(json.dumps({'route':route,'seed':seed,**h}),flush=True)
    model.load_state_dict(best);dev,_=evaluate(model,db);test,preds=evaluate(model,tb)
    pred_y=np.array(preds['predictions']);gold=np.array(preds['labels'])
    neg_mask=np.array([any(w.lower()in['not',"n't",'never','no']for w in t.tokens())for _,t,_ in selected['test']])
    test['negation_subset_count']=int(neg_mask.sum());test['negation_subset_accuracy']=float((pred_y[neg_mask]==gold[neg_mask]).mean())if neg_mask.any()else None
    alternative=None
    if route in ['tree_rnn_root','tree_rnn_all','rntn_all','tree_lstm_all']:
        am,ap=evaluate(model,batches(selected['test'],vocab,True))
        alternative={'forced_left_chain':am,'prediction_flip_fraction':float(np.mean(pred_y!=np.array(ap['predictions'])))}
    probes={}
    for name,node in probe_trees().items():
        b=collate([left_chain(node)if is_chain else node],vocab)
        with torch.no_grad():logits,h,c=model(b,True);r=b['roots'][0]
        probes[name]={'probabilities':logits[r].softmax(0).tolist(),'predicted_label':int(logits[r].argmax()),'root_h':h[r].tolist()}
    np.savez_compressed(OUT/f'{route}-seed-{seed}.npz',**{k:v.cpu().numpy()for k,v in best.items()})
    result={'route':route,'seed':seed,'epochs':epochs,'best_epoch':best_epoch,'parameters':model_parameters(model),'initial_dev':initial,'dev':dev,'test':test,'history':history,'test_predictions':preds,'structure_intervention':alternative,'probes':probes,'elapsed_seconds':time.perf_counter()-started}
    (OUT/f'{route}-seed-{seed}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'finished':route,'seed':seed,'best_epoch':best_epoch,'test_acc':test['accuracy'],'seconds':result['elapsed_seconds']}),flush=True)
    return result
def mechanisms():
    a=np.array([.4,-.2]);b=np.array([-.3,.5]);z=np.r_[a,b]
    W=np.array([[.2,-.4,.3,.1],[-.1,.5,.2,-.3]]);bias=np.array([.05,-.02])
    V=(np.arange(32).reshape(2,4,4)-15.5)/100
    q=np.einsum('i,kij,j->k',z,V,z);lin=W@z+bias;h=np.tanh(lin+q)
    blocks={key:np.einsum('i,kij,j->k',u,V[:,i:j,k:l],v).tolist()for key,u,v,i,j,k,l in [('aa',a,a,0,2,0,2),('ab',a,b,0,2,2,4),('ba',b,a,2,4,0,2),('bb',b,b,2,4,2,4)]}
    jac=np.stack([(V[k]+V[k].T)@z for k in range(2)])
    grad=(1-h*h)@(W+jac)
    def f(x):return np.tanh(W@x+bias+np.einsum('i,kij,j->k',x,V,x)).sum()
    eps=1e-6;fd=np.array([(f(z+np.eye(4)[i]*eps)-f(z-np.eye(4)[i]*eps))/(2*eps)for i in range(4)])
    def mv(scale,word):
        av=np.zeros(2);A=scale*np.eye(2);bv=np.array(word);B=np.eye(2);wm=.5*np.concatenate([np.eye(2),np.eye(2)],axis=1)
        transformed=np.r_[B@av,A@bv];p=np.tanh(np.c_[np.eye(2),np.eye(2)]@transformed);P=wm@np.r_[A,B]
        return {'a':av.tolist(),'A':A.tolist(),'b':bv.tolist(),'B':B.tolist(),'Ba':(B@av).tolist(),'Ab':(A@bv).tolist(),'parent_vector':p.tolist(),'parent_matrix':P.tolist()}
    i=np.array([.4,.6]);fl=np.array([.8,.2]);fr=np.array([.1,.7]);o=np.array([.9,.5]);u=np.array([.3,-.2]);cl=np.array([1.2,-.4]);cr=np.array([-.2,.9]);c=i*u+fl*cl+fr*cr;ht=o*np.tanh(c)
    # Least-squares training: an additive function cannot reproduce the interaction on this balanced grid.
    xs=np.linspace(-1,1,21);scales=np.array([-1.,1.,1.5]);xx=np.tile(xs,3);op=np.repeat(np.eye(3),len(xs),axis=0);target=np.repeat(scales,len(xs))*xx
    feat_add=np.c_[op,xx,np.ones(len(xx))];feat_inter=np.c_[feat_add,op*xx[:,None]]
    fit_add=np.linalg.lstsq(feat_add,target,rcond=None)[0];fit_inter=np.linalg.lstsq(feat_inter,target,rcond=None)[0]
    xt=np.linspace(-.95,.95,20);xxt=np.tile(xt,3);opt=np.repeat(np.eye(3),len(xt),axis=0);yt=np.repeat(scales,len(xt))*xxt
    fa=np.c_[opt,xxt,np.ones(len(xxt))];fi=np.c_[fa,opt*xxt[:,None]]
    return {'rntn':{'a':a.tolist(),'b':b.tolist(),'W':W.tolist(),'bias':bias.tolist(),'V':V.tolist(),'linear':lin.tolist(),'quadratic':q.tolist(),'blocks':blocks,'h':h.tolist(),'jacobian_quadratic':jac.tolist(),'gradient':grad.tolist(),'finite_difference':fd.tolist(),'gradient_max_error':float(np.max(abs(grad-fd)))},'mvrnn':{'not_good':mv(-1,[.8,-.3]),'not_bad':mv(-1,[-.8,.3]),'very_good':mv(1.5,[.8,-.3])},'tree_lstm':{'i':i.tolist(),'f_left':fl.tolist(),'f_right':fr.tolist(),'o':o.tolist(),'u':u.tolist(),'c_left':cl.tolist(),'c_right':cr.tolist(),'new':(i*u).tolist(),'left':(fl*cl).tolist(),'right':(fr*cr).tolist(),'c':c.tolist(),'h':ht.tolist()},'operator_fit':{'training_count':len(xx),'test_count':len(xxt),'scales':scales.tolist(),'x_test':xt.tolist(),'target':yt.reshape(3,-1).tolist(),'additive_predictions':(fa@fit_add).reshape(3,-1).tolist(),'interaction_predictions':(fi@fit_inter).reshape(3,-1).tolist(),'additive_coefficients':fit_add.tolist(),'interaction_coefficients':fit_inter.tolist(),'additive_test_mse':float(np.mean((fa@fit_add-yt)**2)),'interaction_test_mse':float(np.mean((fi@fit_inter-yt)**2))}}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--routes',nargs='+',default=ROUTES);ap.add_argument('--seeds',nargs='+',type=int,default=[11,29,47]);ap.add_argument('--epochs',type=int,default=14);ap.add_argument('--threads',type=int,default=2);args=ap.parse_args()
    torch.set_num_threads(args.threads);OUT.mkdir(parents=True,exist_ok=True)
    selected,vocab,manifest=prepare()
    (OUT/'data-manifest.json').write_text(json.dumps({'sampling_seed':20261114,'length_range':[2,24],'vocabulary_min_count':2,'vocab':vocab,'splits':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    mechanism=mechanisms();(OUT/'mechanisms.json').write_text(json.dumps(mechanism,indent=2),encoding='utf-8')
    results=[]
    for route in args.routes:
        for seed in args.seeds:results.append(train_one(route,seed,selected,vocab,args.epochs))
    summary={'config':{'dimension':D,'epochs':args.epochs,'seeds':args.seeds,'batch_size':32,'optimizer':'Adam','learning_rate':.006,'weight_decay':1e-5,'gradient_clip_norm':5.,'device':'cpu','threads':args.threads,'selection':'max dev root accuracy; dev root NLL breaks ties','training':'root mean CE for *_root; node mean CE for *_all','embeddings':'random normal std .08; train split vocabulary, lowercased, frequency >= 2','seed_scope':'same initialization seed and epoch batch order for matched TreeRNN variants'},'data':manifest,'vocabulary_size':len(vocab),'routes':{}}
    for route in args.routes:
        rr=[r for r in results if r['route']==route];metrics={}
        for metric in ['accuracy','macro_f1','nll','negation_subset_accuracy']:
            vals=[r['test'][metric]for r in rr];metrics[metric]={'values':vals,'mean':float(np.mean(vals)),'std_population':float(np.std(vals))}
        summary['routes'][route]={'parameters':rr[0]['parameters'],'best_epochs':[r['best_epoch']for r in rr],'metrics':metrics,'elapsed_seconds':sum(r['elapsed_seconds']for r in rr)}
    (OUT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'complete':True,'summary':summary},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
