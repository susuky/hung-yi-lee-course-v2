"""Small, executed SeqGAN experiment for the MLDS 2017 lecture.
python train.py
The fixed random LSTM is the oracle. This teaching-scale experiment uses
20 symbols and length 8; all reported results come from this script.
"""
from pathlib import Path
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
CONFIG=dict(seed=2017,vocab=20,length=8,embedding=32,hidden=32,
            train_count=4096,valid_count=1024,test_count=4096,batch=128,
            pretrain_epochs=30,discriminator_pretrain_epochs=3,
            adversarial_rounds=120,d_steps=5,rollouts=8,
            generator_pretrain_lr=.003,generator_pg_lr=.001,
            discriminator_lr=.001,gradient_clip=5.,
            baseline_decay=.9,baseline_initial=.5,
            eval_count=4096,eval_interval=20,
            d_embedding=24,d_channels=32,d_widths=[1,2,3,5,8],
            d_dropout=.25,threads=1)

def configure_runtime():
    torch.set_num_threads(CONFIG['threads'])
    torch.use_deterministic_algorithms(True)

class Generator(nn.Module):
    def __init__(self,vocab=20,embedding=32,hidden=32,length=8):
        super().__init__()
        self.vocab=vocab;self.length=length;self.start=vocab
        self.embedding=nn.Embedding(vocab+1,embedding)
        self.rnn=nn.LSTM(embedding,hidden,batch_first=True)
        self.output=nn.Linear(hidden,vocab)

    def logits(self,x):
        # input: BOS,x_1,...,x_(T-1); targets: x_1,...,x_T
        bos=torch.full((x.shape[0],1),self.start,dtype=torch.long,device=x.device)
        shifted=torch.cat([bos,x[:,:-1]],dim=1)
        hidden,_=self.rnn(self.embedding(shifted))
        return self.output(hidden)

    def token_logp(self,x):
        return self.logits(x).log_softmax(-1).gather(-1,x[...,None]).squeeze(-1)

    @torch.no_grad()
    def sample(self,n,rng,prefix=None):
        if prefix is None:
            prefix=torch.empty((n,0),dtype=torch.long)
        elif len(prefix)!=n:
            raise ValueError('prefix batch differs from n')
        t=prefix.shape[1]
        if not 0<=t<=self.length:
            raise ValueError('prefix must fit in the sequence')
        if t==self.length:
            return prefix.clone()
        if t:
            bos=torch.full((n,1),self.start,dtype=torch.long)
            warm=torch.cat([bos,prefix[:,:-1]],1)
            _,state=self.rnn(self.embedding(warm))
            current=prefix[:,-1:]
        else:
            state=None
            current=torch.full((n,1),self.start,dtype=torch.long)
        out=[prefix]
        for _ in range(t,self.length):
            hidden,state=self.rnn(self.embedding(current),state)
            prob=self.output(hidden[:,-1]).softmax(-1)
            current=torch.multinomial(prob,1,generator=rng)
            out.append(current)
        return torch.cat(out,1)

class Discriminator(nn.Module):
    def __init__(self,vocab=20,embedding=24,channels=32,widths=(1,2,3,5,8),dropout=.25):
        super().__init__()
        self.embedding=nn.Embedding(vocab,embedding)
        self.convs=nn.ModuleList([nn.Conv1d(embedding,channels,k) for k in widths])
        total=channels*len(widths)
        self.highway=nn.Linear(total,total)
        self.gate=nn.Linear(total,total)
        self.dropout=nn.Dropout(dropout)
        self.output=nn.Linear(total,1)

    def forward(self,x):
        e=self.embedding(x).transpose(1,2)
        pooled=torch.cat([F.relu(conv(e)).amax(-1) for conv in self.convs],dim=1)
        gate=self.gate(pooled).sigmoid()
        h=gate*F.relu(self.highway(pooled))+(1-gate)*pooled
        return self.output(self.dropout(h)).squeeze(1)

def new_generator(cfg=CONFIG):
    return Generator(cfg['vocab'],cfg['embedding'],cfg['hidden'],cfg['length'])

def new_discriminator(cfg=CONFIG):
    return Discriminator(cfg['vocab'],cfg['d_embedding'],cfg['d_channels'],
                         cfg['d_widths'],cfg['d_dropout'])

@torch.no_grad()
def generate_in_batches(model,n,rng,batch=512):
    return torch.cat([model.sample(min(batch,n-i),rng) for i in range(0,n,batch)])

@torch.no_grad()
def nll_per_sequence(model,x,batch=256):
    return torch.cat([-model.token_logp(x[i:i+batch]).mean(1)
                      for i in range(0,len(x),batch)]).double().numpy()

def frequency(x,vocab):
    x=np.asarray(x)
    un=np.bincount(x.ravel(),minlength=vocab).astype(float)
    bi=np.bincount((x[:,:-1]*vocab+x[:,1:]).ravel(),minlength=vocab*vocab).astype(float)
    return un/un.sum(),bi/bi.sum()

def js_divergence(p,q):
    m=(p+q)/2
    def kl(a):
        pos=a>0
        return float(np.sum(a[pos]*np.log(a[pos]/m[pos])))
    return (kl(p)+kl(q))/2

@torch.no_grad()
def evaluate(g,oracle,test,d=None,seed=2017999,cfg=CONFIG):
    g.eval()
    rng=torch.Generator().manual_seed(seed)
    samples=generate_in_batches(g,cfg['eval_count'],rng)
    oracle_nll=nll_per_sequence(oracle,samples)
    real_nll=nll_per_sequence(g,test)
    unigram,bigram=frequency(samples.numpy(),cfg['vocab'])
    true_uni,true_bi=frequency(test.numpy(),cfg['vocab'])
    metrics=dict(oracle_nll_per_token=float(oracle_nll.mean()),
                 oracle_nll_standard_error=float(oracle_nll.std(ddof=1)/np.sqrt(len(oracle_nll))),
                 real_test_nll_per_token=float(real_nll.mean()),
                 unigram_js=js_divergence(true_uni,unigram),
                 bigram_js=js_divergence(true_bi,bigram),
                 unigram_entropy=float(-np.sum(unigram[unigram>0]*np.log(unigram[unigram>0]))),
                 unique_sequence_fraction=float(len(np.unique(samples.numpy(),axis=0))/len(samples)),
                 adjacent_repeat_fraction=float((samples[:,1:]==samples[:,:-1]).float().mean()),
                 generated_count=len(samples))
    if d is not None:
        d.eval()
        real_logits=d(test[:1024])
        fake_logits=d(samples[:1024])
        metrics.update(d_real_accuracy=float((real_logits>=0).float().mean()),
                       d_fake_accuracy=float((fake_logits<0).float().mean()),
                       d_balanced_accuracy=float(((real_logits>=0).sum()+(fake_logits<0).sum())/2048),
                       d_real_mean=float(real_logits.sigmoid().mean()),
                       d_fake_mean=float(fake_logits.sigmoid().mean()))
    return metrics,samples,dict(oracle_nll=oracle_nll,real_nll=real_nll,
                               unigram=unigram,bigram=bigram)

def mle_step(g,opt,x,cfg=CONFIG):
    g.train();opt.zero_grad(set_to_none=True)
    loss=-g.token_logp(x).mean()
    loss.backward()
    grad=nn.utils.clip_grad_norm_(g.parameters(),cfg['gradient_clip'])
    opt.step()
    return float(loss.detach()),float(grad)

def d_step(d,opt,real,fake):
    d.train();opt.zero_grad(set_to_none=True)
    # One average over balanced real/fake examples.
    logits=d(torch.cat([real,fake]))
    labels=torch.cat([torch.ones(len(real)),torch.zeros(len(fake))])
    loss=F.binary_cross_entropy_with_logits(logits,labels)
    loss.backward();opt.step()
    return float(loss.detach())

@torch.no_grad()
def rollout_rewards(g,d,samples,rng,rollouts=8):
    """Q for the selected token includes the fixed prefix THROUGH that token."""
    d.eval()
    b,t=samples.shape; result=torch.empty((b,t))
    for keep in range(1,t):
        prefix=samples[:,:keep].repeat_interleave(rollouts,dim=0)
        completed=g.sample(len(prefix),rng,prefix=prefix)
        score=d(completed).sigmoid().reshape(b,rollouts)
        result[:,keep-1]=score.mean(1)
    result[:,-1]=d(samples).sigmoid()
    return result

def save_model(path,g,cfg=CONFIG):
    torch.save(dict(config=cfg,state=g.state_dict()),path)

def load_generator(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=new_generator(ck['config']);model.load_state_dict(ck['state']);model.eval()
    return model

def run():
    started=time.perf_counter();configure_runtime()
    cfg=copy.deepcopy(CONFIG)
    out=ROOT/'outputs';weights=out/'weights'
    weights.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(2017000)
    oracle=new_generator()
    # A fixed, untrained random LSTM supplies the synthetic data distribution.
    with torch.no_grad():
        for p in oracle.parameters():p.normal_(mean=0.,std=1.)
    oracle.eval()
    for p in oracle.parameters():p.requires_grad_(False)
    data_rng=torch.Generator().manual_seed(2017001)
    train=generate_in_batches(oracle,cfg['train_count'],data_rng)
    valid=generate_in_batches(oracle,cfg['valid_count'],data_rng)
    test=generate_in_batches(oracle,cfg['test_count'],data_rng)
    np.savez_compressed(out/'data.npz',train=train.numpy(),valid=valid.numpy(),test=test.numpy())
    save_model(weights/'oracle.pt',oracle)
    torch.manual_seed(2017002);g=new_generator()
    pre_opt=torch.optim.Adam(g.parameters(),lr=cfg['generator_pretrain_lr'])
    order_rng=torch.Generator().manual_seed(2017004)
    pre_rows=[]
    initial,_,_=evaluate(g,oracle,test)
    for epoch in range(1,cfg['pretrain_epochs']+1):
        perm=torch.randperm(len(train),generator=order_rng)
        losses=[]
        for ix in perm.split(cfg['batch']):
            loss,_=mle_step(g,pre_opt,train[ix]);losses.append(loss)
        row=dict(epoch=epoch,train_nll=float(np.mean(losses)),
                 valid_nll=float(nll_per_sequence(g,valid).mean()))
        pre_rows.append(row)
        if epoch%5==0:print('pretrain',row,flush=True)
    save_model(weights/'pretrained.pt',g)
    pretrained_state=copy.deepcopy(g.state_dict())

    torch.manual_seed(2017003);d=new_discriminator()
    dopt=torch.optim.Adam(d.parameters(),lr=cfg['discriminator_lr'])
    drng=torch.Generator().manual_seed(2017005)
    dpre=[]
    for epoch in range(cfg['discriminator_pretrain_epochs']):
        fake=generate_in_batches(g,len(train),drng)
        perm=torch.randperm(len(train),generator=drng)
        losses=[]
        for ix in perm.split(cfg['batch']):
            losses.append(d_step(d,dopt,train[ix],fake[ix]))
        dpre.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
    d_state=copy.deepcopy(d.state_dict())
    # Copy optimizer state as well as weights so adversarial branches share their starting state.
    dopt_state=copy.deepcopy(dopt.state_dict())
    torch.save(dict(config=cfg,state=d_state),weights/'discriminator-pretrained.pt')
    base,base_samples,base_arrays=evaluate(g,oracle,test,d)
    generated=dict(pretrained=base_samples.numpy())
    evaluation_arrays={('pretrained_'+k):v for k,v in base_arrays.items()}
    oracle_self=nll_per_sequence(oracle,test)
    results=dict(config=cfg,versions=dict(torch=str(torch.__version__),numpy=np.__version__),
                 data_counts=dict(train=len(train),valid=len(valid),test=len(test)),
                 initial=initial,pretraining=pre_rows,discriminator_pretraining=dpre,
                 pretrained=base,oracle_self_nll_per_token=float(oracle_self.mean()),
                 oracle_adjacent_repeat_fraction=float((test[:,1:]==test[:,:-1]).float().mean()),
                 branches={})
    for branch in ['mle','whole','rollout','rollout_mle']:
        torch.manual_seed(2017100)
        model=new_generator();model.load_state_dict(pretrained_state)
        disc=new_discriminator();disc.load_state_dict(d_state)
        learning_rate=cfg['generator_pretrain_lr'] if branch=='mle' else cfg['generator_pg_lr']
        gopt=torch.optim.Adam(model.parameters(),lr=learning_rate)
        anchor_opt=torch.optim.Adam(model.parameters(),lr=cfg['generator_pretrain_lr'])
        discopt=torch.optim.Adam(disc.parameters(),lr=cfg['discriminator_lr'])
        discopt.load_state_dict(copy.deepcopy(dopt_state))
        rng=torch.Generator().manual_seed(2017200)
        batch_rng=torch.Generator().manual_seed(2017300)
        baseline=cfg['baseline_initial'];rows=[];checkpoints=[dict(round=0,**base)]
        for round_id in range(1,cfg['adversarial_rounds']+1):
            ids=torch.randint(len(train),(cfg['batch'],),generator=batch_rng)
            if branch=='mle':
                loss,gnorm=mle_step(model,gopt,train[ids])
                row=dict(round=round_id,training_loss=loss,gradient_norm=gnorm)
            else:
                model.train();samples=model.sample(cfg['batch'],rng)
                disc.eval()
                if branch=='whole':
                    with torch.no_grad():
                        q=disc(samples).sigmoid()[:,None].expand(-1,cfg['length'])
                else:
                    q=rollout_rewards(model,disc,samples,rng,cfg['rollouts'])
                # Baseline is the scalar from PREVIOUS batches; it does not depend on this action.
                old_baseline=baseline
                advantage=(q-old_baseline).detach()
                gopt.zero_grad(set_to_none=True)
                loss=-(advantage*model.token_logp(samples)).sum(1).mean()
                loss.backward()
                gnorm=nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
                gopt.step()
                baseline=cfg['baseline_decay']*baseline+(1-cfg['baseline_decay'])*float(q.mean())
                row=dict(round=round_id,training_loss=float(loss.detach()),
                         gradient_norm=float(gnorm),baseline=old_baseline,
                         reward_mean=float(q.mean()),reward_std=float(q.std(unbiased=False)),
                         advantage_mean=float(advantage.mean()))
                if branch=='rollout_mle':
                    # Additional supervised step, with its own Adam moments.
                    anchor_loss,_=mle_step(model,anchor_opt,train[ids])
                    row['anchor_nll']=anchor_loss
                dloss=[]
                for _ in range(cfg['d_steps']):
                    rid=torch.randint(len(train),(cfg['batch'],),generator=batch_rng)
                    fake=model.sample(cfg['batch'],rng)
                    dloss.append(d_step(disc,discopt,train[rid],fake))
                row['d_loss']=float(np.mean(dloss))
            rows.append(row)
            if round_id%cfg['eval_interval']==0:
                met,samples_eval,arrays=evaluate(model,oracle,test,
                                                None if branch=='mle' else disc)
                checkpoints.append(dict(round=round_id,**met))
                print(branch,round_id,met,flush=True)
        save_model(weights/(branch+'.pt'),model)
        if branch!='mle':
            torch.save(dict(config=cfg,state=disc.state_dict()),weights/(branch+'-discriminator.pt'))
        final,samples_eval,arrays=evaluate(model,oracle,test,None if branch=='mle' else disc)
        generated[branch]=samples_eval.numpy()
        evaluation_arrays.update({branch+'_'+k:v for k,v in arrays.items()})
        results['branches'][branch]=dict(history=rows,evaluations=checkpoints,final=final,
                                        pg_updates=0 if branch=='mle' else cfg['adversarial_rounds'],
                                        mle_updates=cfg['adversarial_rounds'] if branch in ['mle','rollout_mle'] else 0,
                                        d_updates=0 if branch=='mle' else cfg['adversarial_rounds']*cfg['d_steps'])
        if branch=='rollout':
            probe_rng=torch.Generator().manual_seed(2017800)
            chosen=model.sample(1,probe_rng)
            q=rollout_rewards(model,disc,chosen,probe_rng,32)
            keep=3;prefix=chosen[:,:keep].repeat_interleave(8,dim=0)
            endings=model.sample(8,probe_rng,prefix=prefix)
            with torch.no_grad():score=disc(endings).sigmoid()
            results['rollout_probe']=dict(sequence=chosen.tolist()[0],
                                          q_estimates_32_rollouts=q.tolist()[0],
                                          prefix_length=keep,
                                          completions=endings.tolist(),
                                          discriminator_scores=score.tolist(),
                                          completion_mean=float(score.mean()))
        results['elapsed_seconds']=time.perf_counter()-started
        (out/'training.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        np.savez_compressed(out/'generated.npz',**generated)
        np.savez_compressed(out/'evaluation-arrays.npz',**evaluation_arrays)
    print('FINISHED',results['elapsed_seconds'],'seconds',flush=True)
    return results

if __name__=='__main__':
    run()
