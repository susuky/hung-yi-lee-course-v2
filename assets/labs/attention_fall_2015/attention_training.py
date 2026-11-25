"""Saved, reproducible teaching experiments for Attention (2015 fall).

Three task families, seven models. CPU float64, explicit Adam. All raw gradients,
batches, candidate checkpoints and initial/best/last predictions are saved.
"""
from __future__ import annotations
from pathlib import Path
import copy,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
HERE=Path(__file__).resolve().parent
DEFAULT={
 'seed':20160108,'threads':1,'steps':1500,'eval_every':50,'batch_size':32,
 'learning_rates':{'sequence':.003,'reading':.01,'spatial':.003},
 'clip_norm':2.,'adam_beta1':.9,'adam_beta2':.999,'adam_epsilon':1e-8,
 'families':['sequence','reading','spatial'],'probe_indices':[0,1,2,3],
 'sequence':{'train':1024,'valid':128,'test':128,'long_test':64,'min_length':3,'max_length':8,
             'long_lengths':[12,20],'vocab':8,'embed':8,'encoder_hidden':8},
 'reading':{'train':1024,'valid':128,'test':128,'entities':6,'hidden':16,'extra_facts':12},
 'spatial':{'train':512,'valid':128,'test':128,'side':16,'crop':8,'hidden':12,
            'localizer_hidden':12,'crop_scale':.6,'translation_bound':.7}}
MODEL_SPECS=[('sequence-fixed','sequence','fixed'),('sequence-attention','sequence','attention'),
             ('reading-mean','reading','mean'),('reading-1hop','reading',1),('reading-2hop','reading',2),
             ('spatial-fixed','spatial','fixed'),('spatial-attention','spatial','attention')]

def jsonable(v):
    if isinstance(v,torch.Tensor):return v.detach().cpu().numpy().tolist()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
    return v

def deep_update(a,b):
    a=copy.deepcopy(a)
    for k,v in b.items():
        a[k]=deep_update(a[k],v) if isinstance(v,dict) and isinstance(a.get(k),dict) else copy.deepcopy(v)
    return a

def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(jsonable(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def first_argmax(logits):
    return (logits >= logits.amax(-1,keepdim=True)-1e-10).to(torch.int64).argmax(-1)

def seq_arrays(rows,V):
    # Rows are (task 0/1, content tokens). Source includes a task token.
    lengths=np.array([len(tokens) for task,tokens in rows],dtype=np.int64)
    width=int(lengths.max()+1);N=len(rows);src=np.zeros((N,width),np.int64)
    target=np.zeros((N,width),np.int64);teacher=np.zeros((N,width),np.int64)
    tasks=np.array([r[0] for r in rows],np.int64)
    for i,(task,tokens) in enumerate(rows):
        src[i,:len(tokens)+1]=[V+3+task]+tokens
        out=tokens if task==0 else tokens[::-1]
        target[i,:len(tokens)+1]=out+[V+1]
        teacher[i,:len(tokens)+1]=[V+2]+out
    return {'source':src,'source_lengths':lengths+1,'targets':target,'teacher_inputs':teacher,
            'target_lengths':lengths+1,'content_lengths':lengths,'tasks':tasks}

def make_sequence(cfg,seed):
    rng=np.random.default_rng(seed);V=cfg['vocab'];seen=set();out={}
    def sample(n,length=None):
        rows=[]
        while len(rows)<n:
            L=int(rng.integers(cfg['min_length'],cfg['max_length']+1)) if length is None else int(length)
            tokens=tuple(int(x) for x in rng.integers(1,V+1,size=L))
            if tokens in seen:continue
            seen.add(tokens)
            for task in [0,1]:
                if len(rows)<n:rows.append((task,list(tokens)))
        return seq_arrays(rows,V)
    for split in ['train','valid','test']:out[split]=sample(cfg[split])
    for L in cfg['long_lengths']:out['length'+str(L)]=sample(cfg['long_test'],L)
    L=cfg['long_lengths'][0];patterns=[]
    for i in range(1,V+1):patterns.append([i]*L)
    for i in range(1,V+1):
        for j in range(1,V+1):
            if i!=j:patterns.append(([i,j]*((L+1)//2))[:L])
    out['repeated']=seq_arrays([(task,t) for t in patterns for task in [0,1]],V)
    return out,{'vocabulary':{str(0):'<PAD>',**{str(i):chr(64+i) for i in range(1,V+1)},
        str(V+1):'<EOS>',str(V+2):'<BOS>',str(V+3):'<COPY>',str(V+4):'<REVERSE>'},
        'paired_rows':'consecutive task0/task1 rows share content; base token sequences disjoint across train/valid/test/long splits',
        'teacher_forcing':'all gold previous tokens; target loss includes EOS',
        'decode_cap':'content length + 3 generated symbols; PAD is excluded without renormalizing model probabilities'}

def make_reading(cfg,seed):
    rng=np.random.default_rng(seed);E=cfg['entities'];seen=set();out={}
    def sample(n):
        keys=[];vals=[];queries=[];targets=[];perms=[]
        while len(keys)<n:
            p=rng.permutation(E);r=rng.permutation(E);q=int(rng.integers(E))
            sig=tuple(p.tolist()+r.tolist()+[q])
            if sig in seen:continue
            seen.add(sig)
            k=np.r_[np.arange(E),np.arange(E,2*E)]
            v=np.r_[E+p,2*E+r];order=rng.permutation(2*E)
            keys.append(k[order]);vals.append(v[order]);queries.append(q);targets.append(r[p[q]])
            perms.append(np.r_[p,r])
        return {'keys':np.array(keys,np.int64),'values':np.array(vals,np.int64),
                'queries':np.array(queries,np.int64),'targets':np.array(targets,np.int64),
                'source_permutations':np.array(perms,np.int64)}
    for split in ['train','valid','test']:out[split]=sample(cfg[split])
    test=out['test'];n=len(test['queries'])
    order=np.array([rng.permutation(2*E) for _ in range(n)])
    out['permuted']={k:v.copy() for k,v in test.items()}
    out['permuted']['keys']=np.take_along_axis(test['keys'],order,axis=1)
    out['permuted']['values']=np.take_along_axis(test['values'],order,axis=1)
    out['permuted']['row_permutation']=order
    extra=cfg['extra_facts'];dk=[];dv=[]
    for i,q in enumerate(test['queries']):
        obj=E+test['source_permutations'][i,q]
        allowed=[x for x in range(2*E) if x not in [q,obj]]
        ek=rng.choice(allowed,size=extra,replace=True)
        ev=np.array([int(rng.integers(E,2*E)) if k<E else int(rng.integers(2*E,3*E)) for k in ek])
        k=np.r_[test['keys'][i],ek];v=np.r_[test['values'][i],ev];pi=rng.permutation(len(k))
        dk.append(k[pi]);dv.append(v[pi])
    out['distractors']={k:v.copy() for k,v in test.items()}
    out['distractors']['keys']=np.array(dk,np.int64);out['distractors']['values']=np.array(dv,np.int64)
    return out,{'entities':E,'vocabulary':[f'person{i}' for i in range(E)]+[f'object{i}' for i in range(E)]+[f'room{i}' for i in range(E)],
        'rule':'person -> object -> room; answer is room index in 0..E-1',
        'distractors':'extra facts exclude both query-person key and its object key; target path remains unique',
        'permuted':'exact same test facts in a new row order',
        'mean_scope':'each original memory contains all object values and all room values once; their mean is invariant across stories'}

def glyphs():
    G=np.zeros((4,5,5),dtype=np.float64)
    G[0,:,0]=1;G[0,4,:]=1
    G[1,0,:]=1;G[1,:,2]=1
    for i in range(5):G[2,i,i]=1;G[2,i,4-i]=1
    G[3,2,:]=1;G[3,:,2]=1
    return G

def render_glyph(base,cx,cy,angle,scale,side):
    yy,xx=np.mgrid[0:side,0:side];dx=xx-cx;dy=yy-cy
    u=(np.cos(angle)*dx+np.sin(angle)*dy)/scale+2
    v=(-np.sin(angle)*dx+np.cos(angle)*dy)/scale+2
    x0=np.floor(u).astype(int);y0=np.floor(v).astype(int);out=np.zeros((side,side))
    for oy in [0,1]:
        for ox in [0,1]:
            xi=x0+ox;yi=y0+oy;valid=(xi>=0)&(xi<5)&(yi>=0)&(yi<5)
            coeff=(1-np.abs(u-xi))*(1-np.abs(v-yi))
            out[valid]+=base[yi[valid],xi[valid]]*coeff[valid]
    return out

def make_spatial(cfg,seed):
    rng=np.random.default_rng(seed);side=cfg['side'];G=glyphs();out={}
    def rerender(d):
        clean=np.array([render_glyph(G[y],*xy,ang,scale,side) for y,xy,ang,scale in zip(d['targets'],d['centers'],d['angles'],d['scales'])])
        d['images']=np.clip(.05+d['contrasts'][:,None,None]*clean+d['noise'],0,1)[:,None,:,:]
        d['clean_glyph']=clean
        return d
    for split in ['train','valid','test']:
        n=cfg[split];d={'targets':rng.integers(0,4,n,dtype=np.int64),
          'centers':rng.uniform(.32*(side-1),.68*(side-1),(n,2)),
          'angles':rng.uniform(-15,15,n)*np.pi/180,'scales':rng.uniform(.9,1.1,n),
          'contrasts':rng.uniform(.75,1.,n),'noise':rng.normal(0,.035,(n,side,side))}
        out[split]=rerender(d)
    test=out['test'];shift={k:v.copy() for k,v in test.items() if k not in ['images','clean_glyph']}
    n=len(test['targets']);centers=[]
    for _ in range(n):
        while True:
            xy=rng.uniform(.16*(side-1),.84*(side-1),2)
            if np.any((xy<.28*(side-1))|(xy>.72*(side-1))):break
        centers.append(xy)
    shift['centers']=np.array(centers);out['shifted']=rerender(shift)
    low={k:v.copy() for k,v in test.items() if k not in ['images','clean_glyph']}
    low['contrasts']*=.35;out['low_contrast']=rerender(low)
    return out,{'glyphs':G,'labels':['L','T','X','+'],'input_shape':[1,side,side],
      'pose_scope':'position/angle/scale retained for analysis; training receives only image and class label',
      'matched_tests':'shifted changes only centers; low_contrast multiplies test contrast by0.35; same labels, angles, scales and noise',
      'render':'inverse-rotation coordinates, 5x5 template bilinear interpolation, zero beyond template, then background/noise and clipping'}

def make_data(config,outdir):
    data={};metadata={}
    for j,fam in enumerate(['sequence','reading','spatial']):
        if fam not in config['families']:continue
        d,m={'sequence':make_sequence,'reading':make_reading,'spatial':make_spatial}[fam](config[fam],config['seed']+1000*(j+1))
        data[fam]=d;metadata[fam]=m
        folder=outdir/'data'/fam;folder.mkdir(parents=True,exist_ok=True)
        for split,arrays in d.items():np.savez_compressed(folder/(split+'.npz'),**arrays)
    write_json(outdir/'data'/'metadata.json',metadata)
    return data,metadata

def tensor_batch(arrays,indices=None):
    return {k:torch.as_tensor(v if indices is None else v[indices],dtype=torch.long if v.dtype.kind in 'iu' else torch.float64)
            for k,v in arrays.items()}

class SequenceModel(nn.Module):
    def __init__(self,cfg,attention):
        super().__init__();self.cfg=cfg;self.attention=attention
        V,E,H=cfg['vocab'],cfg['embed'],cfg['encoder_hidden'];self.H=2*H;self.eos=V+1;self.bos=V+2
        self.embedding=nn.Embedding(V+5,E,padding_idx=0)
        self.encoder=nn.GRU(E,H,batch_first=True,bidirectional=True)
        self.initial=nn.Linear(2*H,2*H)
        self.decoder=nn.GRUCell(E+2*H,2*H)
        self.output=nn.Linear(4*H,V+2)
        if attention:
            self.key=nn.Linear(2*H,2*H,bias=False)
            self.query=nn.Linear(2*H,2*H,bias=True)
            self.energy=nn.Linear(2*H,1,bias=False)
    def encode(self,b):
        emb=self.embedding(b['source']);packed=pack_padded_sequence(emb,b['source_lengths'].cpu(),batch_first=True,enforce_sorted=False)
        output,last=self.encoder(packed);annotations,_=pad_packed_sequence(output,batch_first=True,total_length=b['source'].shape[1])
        final=torch.cat([last[0],last[1]],dim=-1);h=torch.tanh(self.initial(final))
        mask=torch.arange(b['source'].shape[1])[None,:]<b['source_lengths'][:,None]
        return emb,annotations,final,h,mask
    def step(self,token,h,annotations,final,mask):
        prev=h
        if self.attention:
            score=self.energy(torch.tanh(self.key(annotations)+self.query(prev)[:,None,:])).squeeze(-1)
            score=score.masked_fill(~mask,-1e30);alpha=torch.softmax(score,-1);context=torch.einsum('bt,bth->bh',alpha,annotations)
        else:
            score=torch.zeros(mask.shape,dtype=annotations.dtype);alpha=torch.zeros_like(score);context=final
        embedded=self.embedding(token);dec_input=torch.cat([embedded,context],-1)
        h=self.decoder(dec_input,prev);logits=self.output(torch.cat([h,context],-1))
        return h,logits,{'previous_hidden':prev,'input_embedding':embedded,'decoder_input':dec_input,
          'scores':score,'alpha':alpha,'context':context,'hidden':h,'logits':logits}
    def forward(self,b,trace=False):
        emb,annotations,final,h,mask=self.encode(b);rows=[];logits=[]
        for t in range(b['teacher_inputs'].shape[1]):
            h,l,r=self.step(b['teacher_inputs'][:,t],h,annotations,final,mask);logits.append(l)
            if trace:rows.append(r)
        out={'logits':torch.stack(logits,1)}
        if trace:out.update(embeddings=emb,annotations=annotations,encoder_final=final,steps=rows)
        return out
    def generate(self,b,trace=False):
        emb,annotations,final,h,mask=self.encode(b);N=len(b['source']);caps=b['content_lengths']+3;T=int(caps.max())
        token=torch.full((N,),self.bos,dtype=torch.long);done=torch.zeros(N,dtype=torch.bool)
        result=torch.zeros((N,T),dtype=torch.long);lengths=caps.clone();found=torch.zeros(N,dtype=torch.bool);rows=[]
        for t in range(T):
            h,l,r=self.step(token,h,annotations,final,mask);allowed=l.clone();allowed[:,0]=-1e30
            pred=first_argmax(allowed);active=(~done)&(t<caps)
            result[:,t]=torch.where(active,pred,torch.zeros_like(pred))
            newly=active&(pred==self.eos);lengths=torch.where(newly,torch.full_like(lengths,t+1),lengths)
            found|=newly;done|=newly|(t+1>=caps);token=torch.where(done,torch.full_like(pred,self.eos),pred)
            if trace:r['active']=active;r['predicted']=pred;rows.append(r)
        out={'tokens':result,'lengths':lengths,'eos_found':found,'caps':caps}
        if trace:out.update(steps=rows,annotations=annotations)
        return out

class ReadingModel(nn.Module):
    def __init__(self,cfg,hops):
        super().__init__();self.hops=hops
        V,D=3*cfg['entities'],cfg['hidden']
        self.value=nn.Embedding(V,D);self.query=nn.Embedding(V,D)
        self.transform=nn.Parameter(torch.eye(D)*.1);self.output=nn.Linear(D,cfg['entities'])
        if hops!='mean':self.key=nn.Embedding(V,D)
    def forward(self,b,trace=False):
        values=self.value(b['values']);u=self.query(b['queries']);initial=u;rows=[]
        if self.hops=='mean':
            alpha=torch.full(b['values'].shape,1/b['values'].shape[1],dtype=values.dtype)
            read=values.mean(1);new=u@self.transform+read
            rows.append({'query':u,'alpha':alpha,'read':read,'next_query':new});u=new;keys=None
        else:
            keys=self.key(b['keys'])
            for k in range(self.hops):
                score=torch.einsum('bnd,bd->bn',keys,u);alpha=torch.softmax(score,1)
                read=torch.einsum('bn,bnd->bd',alpha,values);new=u@self.transform+read
                rows.append({'query':u,'scores':score,'alpha':alpha,'read':read,'next_query':new});u=new
        out={'logits':self.output(u)}
        if trace:out.update(keys=keys,values=values,initial_query=initial,steps=rows,final_query=u)
        return out

class SpatialModel(nn.Module):
    def __init__(self,cfg,attention):
        super().__init__();self.cfg=cfg;self.attention=attention
        self.classifier=nn.Sequential(nn.Linear(cfg['crop']**2,cfg['hidden']),nn.Tanh(),nn.Linear(cfg['hidden'],4))
        if attention:self.localizer=nn.Sequential(nn.Linear(cfg['side']**2,cfg['localizer_hidden']),nn.Tanh(),nn.Linear(cfg['localizer_hidden'],2))
    def forward(self,b,trace=False):
        images=b['images'];N=len(images)
        if self.attention:
            local_hidden=torch.tanh(self.localizer[0](images.flatten(1)));raw=self.localizer[2](local_hidden)
            shift=self.cfg['translation_bound']*torch.tanh(raw)
        else:shift=torch.zeros((N,2),dtype=images.dtype);local_hidden=None;raw=None
        zero=torch.zeros_like(shift[:,0]);scale=torch.full_like(zero,self.cfg['crop_scale'])
        theta=torch.stack([scale,zero,shift[:,0],zero,scale,shift[:,1]],1).reshape(N,2,3)
        grid=F.affine_grid(theta,[N,1,self.cfg['crop'],self.cfg['crop']],align_corners=True)
        crop=F.grid_sample(images,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        hidden=torch.tanh(self.classifier[0](crop.flatten(1)));logits=self.classifier[2](hidden)
        out={'logits':logits}
        if trace:out.update(theta=theta,grid=grid,crop=crop,classifier_hidden=hidden,
                            localizer_hidden=local_hidden,localizer_raw=raw,translation=shift)
        return out

def create_model(family,variant,config):
    cfg=config[family]
    return {'sequence':lambda:SequenceModel(cfg,variant=='attention'),
            'reading':lambda:ReadingModel(cfg,variant),
            'spatial':lambda:SpatialModel(cfg,variant=='attention')}[family]().double()


def parameter_layout(model):
    rows=[];offset=0
    for name,p in model.named_parameters():
        rows.append({'name':name,'shape':list(p.shape),'offset':offset,'size':p.numel()})
        offset+=p.numel()
    return rows

def flat_parameters(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()

def flat_gradient(model):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                      for p in model.parameters()]).detach().clone()

def set_flat(model,flat):
    with torch.no_grad():
        start=0
        for p in model.parameters():
            p.copy_(flat[start:start+p.numel()].reshape(p.shape));start+=p.numel()

def initialize(model,family,seed,common):
    g=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if p.ndim>=2:p.copy_(torch.randn(p.shape,generator=g,dtype=torch.float64)*.15)
            else:p.zero_()
        if family=='reading':model.transform.copy_(torch.eye(model.transform.shape[0],dtype=torch.float64)*.1)
        if family=='sequence':model.embedding.weight[0].zero_()
        if family=='spatial' and model.attention:
            model.localizer[2].weight.zero_();model.localizer[2].bias.zero_()
        for name,p in model.named_parameters():
            if name in common and tuple(common[name].shape)==tuple(p.shape):p.copy_(common[name])
            else:common[name]=p.detach().clone()
    return model

def objective(family,output,b):
    if family=='sequence':
        return F.cross_entropy(output['logits'].reshape(-1,output['logits'].shape[-1]),
                               b['targets'].reshape(-1),ignore_index=0,reduction='mean')
    return F.cross_entropy(output['logits'],b['targets'])

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+int(x!=y)))
        row=new
    return row[-1]

def evaluate(model,family,arrays,generate=False,batch_size=128):
    model.eval();logits=[];generated={}
    with torch.no_grad():
        for start in range(0,len(arrays['targets']),batch_size):
            b=tensor_batch(arrays,slice(start,start+batch_size))
            logits.append(model(b)['logits'])
            if family=='sequence' and generate:
                for k,v in model.generate(b).items():generated.setdefault(k,[]).append(v)
        l=torch.cat(logits);probs=torch.softmax(l,-1);pred=first_argmax(l)
        targets=torch.as_tensor(arrays['targets'],dtype=torch.long)
        if family=='sequence':
            loss_each=F.cross_entropy(l.reshape(-1,l.shape[-1]),targets.reshape(-1),ignore_index=0,reduction='none').reshape(targets.shape)
            mask=targets!=0;n=int(mask.sum());loss=float(loss_each.sum()/n)
            metrics={'teacher_cross_entropy':loss,'teacher_perplexity':math.exp(loss),
                     'teacher_token_accuracy':float(((pred==targets)&mask).sum()/n),
                     'target_tokens':n,'examples':len(targets)}
            out={'logits':l.numpy(),'probabilities':probs.numpy(),'teacher_predictions':pred.numpy(),
                 'token_losses':loss_each.numpy()}
            if generate:
                # Batches can have different maximum decoding caps; pad to the split's cap.
                width=int(arrays['content_lengths'].max()+3)
                tokens=torch.zeros((len(targets),width),dtype=torch.long);at=0
                for x in generated['tokens']:tokens[at:at+len(x),:x.shape[1]]=x;at+=len(x)
                lengths=torch.cat(generated['lengths']);found=torch.cat(generated['eos_found'])
                caps=torch.cat(generated['caps']);exact=[];edits=[];eos=model.eos
                for i,row in enumerate(tokens.numpy()):
                    yy=arrays['targets'][i,:arrays['target_lengths'][i]].tolist()
                    rr=row[:int(lengths[i])].tolist()
                    exact.append(rr==yy)
                    content=[v for v in rr if v not in [0,eos]]
                    edits.append(edit_distance(content,yy[:-1]))
                exact=np.array(exact,bool);edits=np.array(edits,np.int64)
                metrics.update(greedy_sequence_accuracy=float(exact.mean()),
                               greedy_content_edit_rate=float(edits.sum()/arrays['content_lengths'].sum()),
                               eos_found_fraction=float(found.to(torch.float64).mean()))
                metrics['by_task']={}
                for task in [0,1]:
                    ix=arrays['tasks']==task
                    if ix.any():metrics['by_task'][str(task)]={'examples':int(ix.sum()),
                      'greedy_sequence_accuracy':float(exact[ix].mean()),
                      'greedy_content_edit_rate':float(edits[ix].sum()/arrays['content_lengths'][ix].sum())}
                out.update(greedy_tokens=tokens.numpy(),greedy_lengths=lengths.numpy(),
                           greedy_eos_found=found.numpy(),decode_caps=caps.numpy(),
                           greedy_exact=exact,greedy_content_edits=edits)
        else:
            loss_each=F.cross_entropy(l,targets,reduction='none')
            metrics={'cross_entropy':float(loss_each.mean()),'accuracy':float((pred==targets).to(torch.float64).mean()),
                     'examples':len(targets)}
            out={'logits':l.numpy(),'probabilities':probs.numpy(),'predictions':pred.numpy(),
                 'example_losses':loss_each.numpy()}
    return metrics,out

def flatten_trace(value,prefix='',out=None):
    if out is None:out={}
    if value is None:return out
    if isinstance(value,torch.Tensor):out[prefix]=value.detach().cpu().numpy()
    elif isinstance(value,np.ndarray):out[prefix]=value
    elif isinstance(value,dict):
        for k,v in value.items():flatten_trace(v,(prefix+'/' if prefix else '')+str(k),out)
    elif isinstance(value,(list,tuple)):
        for i,v in enumerate(value):flatten_trace(v,(prefix+'/' if prefix else '')+str(i),out)
    elif isinstance(value,(float,int,bool)):out[prefix]=np.array(value)
    return out

def save_probes(model,family,arrays,indices,path):
    path.mkdir(parents=True,exist_ok=True);saved=[]
    for i in indices:
        if not 0<=i<len(arrays['targets']):continue
        model.zero_grad(set_to_none=True);b=tensor_batch(arrays,slice(i,i+1))
        if family=='spatial':b['images'].requires_grad_(True)
        output=model(b,trace=True)
        retained={}
        for name in ['embeddings','annotations','initial_query','values','keys','crop','theta']:
            t=output.get(name)
            if isinstance(t,torch.Tensor) and t.requires_grad:t.retain_grad();retained[name]=t
        loss=objective(family,output,b);loss.backward()
        flat=flatten_trace(output)
        flat['loss']=np.array(float(loss.detach()))
        flat['parameter_gradient']=flat_gradient(model).numpy()
        for name,t in retained.items():
            if t.grad is not None:flat['gradients/'+name]=t.grad.detach().numpy()
        if family=='spatial':flat['gradients/images']=b['images'].grad.detach().numpy()
        if family=='sequence':
            with torch.no_grad():flatten_trace(model.generate(b,trace=True),'greedy',flat)
        np.savez_compressed(path/(f'sample-{i:03}.npz'),**flat)
        saved.append({'sample':i,'file':f'sample-{i:03}.npz','loss':float(loss.detach()),
                      'arrays':{k:list(v.shape) for k,v in flat.items()}})
    write_json(path/'manifest.json',saved)

def load_saved_model(training_dir,model_id,stage='best'):
    root=Path(training_dir);cfg=json.loads((root/'config.json').read_text(encoding='utf8'))
    spec=next(x for x in MODEL_SPECS if x[0]==model_id)
    model=create_model(spec[1],spec[2],cfg)
    folder=root/'models'/model_id
    if stage=='initial':flat=np.load(folder/'initial.npz')['theta']
    elif stage in ['best','last']:
        r=json.loads((folder/'results.json').read_text(encoding='utf8'))
        c=np.load(folder/'checkpoints.npz');idx=int(np.flatnonzero(c['steps']==r[stage+'_step'])[0]);flat=c['theta'][idx]
    else:
        c=np.load(folder/'checkpoints.npz');idx=int(np.flatnonzero(c['steps']==int(stage))[0]);flat=c['theta'][idx]
    set_flat(model,torch.as_tensor(flat,dtype=torch.float64));model.eval()
    return model,cfg,spec

def run_training(output_dir,config=None):
    cfg=deep_update(DEFAULT,config or {});root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(cfg['threads']));torch.set_default_dtype(torch.float64)
    start_all=time.perf_counter()
    cfg['dtype']='float64';cfg['device']='cpu'
    cfg['selection']='minimum full validation mean negative log likelihood over step0 and every eval_every saved checkpoint, including the final step; exact equal values retain the earlier step'
    cfg['ties']='logits within1e-10 of the maximum use the first vocabulary/class index; sequence PAD is excluded during free decoding'
    cfg['optimizer']='explicit Adam: global L2 clip on the complete raw gradient, then bias-corrected first/second moments; no weight decay'
    cfg['reconstruction']='initial theta plus every saved raw gradient and config reconstruct all theta/m/v states; first20 optimizer states are also saved directly'
    cfg['software']={'torch':torch.__version__,'numpy':np.__version__}
    write_json(root/'config.json',cfg)
    datasets,metadata=make_data(cfg,root)
    batches={}
    for j,fam in enumerate(['sequence','reading','spatial']):
        if fam not in datasets:continue
        n=len(datasets[fam]['train']['targets'])
        batches[fam]=np.random.default_rng(cfg['seed']+10000+j).integers(0,n,size=(cfg['steps'],cfg['batch_size']))
        folder=root/'batches';folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/(fam+'.npz'),indices=batches[fam])
    common={fam:{} for fam in datasets};models={}
    for mi,(mid,fam,variant) in enumerate(MODEL_SPECS):
        if fam not in datasets:continue
        t0=time.perf_counter();folder=root/'models'/mid;folder.mkdir(parents=True,exist_ok=True)
        model=initialize(create_model(fam,variant,cfg),fam,cfg['seed']+20000+mi,common[fam])
        layout=parameter_layout(model);theta=flat_parameters(model);initial=theta.clone();P=theta.numel()
        write_json(folder/'parameters.json',{'count':P,'layout':layout,
                   'initialization':'N(0,.15^2) matrices and zero biases; reading H=.1I; sequence PAD embedding=0; spatial final localizer layer=0; common named parameters copied within each family',
                   'variant':variant,'family':fam})
        np.savez_compressed(folder/'initial.npz',theta=initial.numpy())
        steps=int(cfg['steps']);raw=np.empty((steps,P),np.float64)
        losses=np.empty(steps);norms=np.empty(steps);factors=np.empty(steps)
        m=torch.zeros_like(theta);v=torch.zeros_like(theta);lr=cfg['learning_rates'][fam]
        b1=cfg['adam_beta1'];b2=cfg['adam_beta2'];eps=cfg['adam_epsilon']
        history=[];cksteps=[];cktheta=[];first=[];best_loss=float('inf');best_step=0
        def checkpoint(step):
            nonlocal best_loss,best_step
            train,_=evaluate(model,fam,datasets[fam]['train']);valid,_=evaluate(model,fam,datasets[fam]['valid'])
            key='teacher_cross_entropy' if fam=='sequence' else 'cross_entropy'
            if valid[key]<best_loss:best_loss=valid[key];best_step=step
            history.append({'step':step,'train':train,'valid':valid,'best_step_so_far':best_step})
            cksteps.append(step);cktheta.append(flat_parameters(model).numpy())
        checkpoint(0)
        for step in range(1,steps+1):
            model.train();model.zero_grad(set_to_none=True)
            b=tensor_batch(datasets[fam]['train'],batches[fam][step-1])
            loss=objective(fam,model(b),b);loss.backward();g=flat_gradient(model)
            if not bool(torch.isfinite(g).all()):raise ArithmeticError(f'non-finite gradient: {mid} step{step}')
            norm=float(torch.linalg.vector_norm(g));factor=min(1.,cfg['clip_norm']/norm) if norm else 1.
            gc=g*factor;before=theta.clone()
            m=b1*m+(1-b1)*gc;v=b2*v+(1-b2)*gc.square()
            mh=m/(1-b1**step);vh=v/(1-b2**step)
            theta=theta-lr*mh/(torch.sqrt(vh)+eps);set_flat(model,theta)
            raw[step-1]=g.numpy();losses[step-1]=float(loss.detach());norms[step-1]=norm;factors[step-1]=factor
            if step<=20:first.append({'theta_before':before.numpy(),'theta_after':theta.numpy(),
                                     'm_after':m.numpy(),'v_after':v.numpy(),'gradient_clipped':gc.numpy()})
            if step%cfg['eval_every']==0 or step==steps:
                checkpoint(step)
                print(json.dumps({'model':mid,'step':step,'valid':history[-1]['valid'],'best':best_step,
                                  'seconds':round(time.perf_counter()-t0,3)}),flush=True)
        np.savez_compressed(folder/'updates.npz',raw_gradient=raw,loss=losses,
                            gradient_norm=norms,clip_factor=factors,final_m=m.numpy(),final_v=v.numpy())
        np.savez_compressed(folder/'checkpoints.npz',steps=np.array(cksteps,np.int64),theta=np.array(cktheta))
        if first:np.savez_compressed(folder/'first20.npz',**{k:np.array([r[k] for r in first]) for k in first[0]})
        write_json(folder/'history.json',history)
        stage_metrics={};stage_vectors={'initial':initial.numpy(),
          'best':cktheta[cksteps.index(best_step)],'last':theta.numpy()}
        for stage,vec in stage_vectors.items():
            set_flat(model,torch.as_tensor(vec,dtype=torch.float64))
            dst=folder/'stages'/stage;dst.mkdir(parents=True,exist_ok=True)
            stage_metrics[stage]={}
            for split,arrays in datasets[fam].items():
                metrics,outputs=evaluate(model,fam,arrays,generate=True)
                np.savez_compressed(dst/(split+'.npz'),**outputs);stage_metrics[stage][split]=metrics
                save_probes(model,fam,arrays,cfg['probe_indices'],folder/'probes'/stage/split)
        result={'id':mid,'family':fam,'variant':variant,'parameter_count':P,'best_step':best_step,
          'last_step':steps,'best_validation_loss':best_loss,'checkpoint_steps':cksteps,
          'metrics':stage_metrics,'elapsed_seconds':time.perf_counter()-t0,
          'updates':steps,'probes':cfg['probe_indices']}
        write_json(folder/'results.json',result);models[mid]=result
        write_json(root/'results.json',{'config':cfg,'models':models,'complete':False})
        print(json.dumps({'completed':mid,'best_step':best_step,'test':stage_metrics['best']['test'],
                          'seconds':round(result['elapsed_seconds'],3)}),flush=True)
    result={'schema_version':1,'config':cfg,'models':models,'complete':True,
            'elapsed_seconds':time.perf_counter()-start_all}
    write_json(root/'results.json',result)
    write_json(root/'manifest.json',{'models':list(models),'families':list(datasets),
      'data':{f:{s:{k:list(v.shape) for k,v in d.items()} for s,d in splits.items()} for f,splits in datasets.items()},
      'artifacts':'config/data/batches/models/<id>/{parameters,initial,updates,first20,checkpoints,history,results,stages,probes}',
      'rebuild':"import attention_training as t; t.run_training(output_dir, config)",
      'models_read':"t.load_saved_model(training_dir, model_id, stage='best')",
      'no_test_selection':'all model checkpoint choices use validation mean NLL; shifted/long/distractor test metrics are read after selection'})
    print(json.dumps({'complete':True,'models':len(models),'seconds':result['elapsed_seconds']}),flush=True)
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=str(HERE/'training'))
    parser.add_argument('--config')
    args=parser.parse_args()
    run_training(args.output,json.loads(Path(args.config).read_text(encoding='utf8')) if args.config else {})
