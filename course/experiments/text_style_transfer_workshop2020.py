"""HW5: run the original Style Transformer core on controlled unpaired sentences.
Artifacts: experiments/output/text-style-transfer-workshop-2020/
Figures: assets/diagrams/text-style-transfer-workshop-2020/
The original course repository is preserved under sources/code/.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import importlib.util, sys, json, math, random, time, warnings
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'sources/code/dlhlp2020-hw5-text-style-transfer'
OUT = ROOT/'experiments/output/text-style-transfer-workshop-2020'
FIG = ROOT/'assets/diagrams/text-style-transfer-workshop-2020'
SEED = 20261114
PAD, UNK, EOS = 1, 0, 2
POS = ['great', 'excellent', 'lovely', 'wonderful']
NEG = ['bad', 'awful', 'poor', 'terrible']
NOUNS = ['food', 'soup', 'pizza', 'coffee', 'service', 'staff']
TEMPLATES = ['the {n} is {a} .', 'i think the {n} is {a} .',
             'what {a} {n} .', 'i found the {n} {a} .', 'their {n} was {a} .']

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)

def load_source():
    """Import the preserved core; override its embedding factory in memory."""
    if str(SOURCE) not in sys.path: sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location('hw5_original_transformer', SOURCE/'models/transformer.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    original = mod.Embedding
    def fixed_embedding(n, d, padding_idx=None):
        e = nn.Embedding(n, d, padding_idx=padding_idx)
        nn.init.xavier_uniform_(e.weight)
        if padding_idx is not None:
            with torch.no_grad(): e.weight[padding_idx].zero_()
        return e
    mod.Embedding = fixed_embedding
    return mod, original

class Vocab:
    def __init__(self, words):
        self.itos = list(words); self.stoi = {s:i for i,s in enumerate(words)}
    def __len__(self): return len(self.itos)

def make_data():
    rows = []
    test_contexts, dev_contexts = {0,7,14,21,28}, {3,9,17}
    for ti, template in enumerate(TEMPLATES):
        for ni, noun in enumerate(NOUNS):
            context = ti*len(NOUNS)+ni
            split = 'test' if context in test_contexts else 'dev' if context in dev_contexts else 'train'
            for style, adjectives in [(0,NEG),(1,POS)]:
                for ai, adjective in enumerate(adjectives):
                    text = template.format(n=noun, a=adjective)
                    target = template.format(n=noun, a=(POS if style==0 else NEG)[ai])
                    rows.append(dict(index=len(rows), split=split, context=context, template=ti,
                                     noun=noun, style=style, text=text, reference=target))
    words = ['<unk>','<pad>','<eos>'] + sorted({w for r in rows if r['split']=='train' for w in r['text'].split()})
    vocab = Vocab(words)
    max_length = 10
    tokens, lengths = [], []
    for r in rows:
        ids = [vocab.stoi.get(w,UNK) for w in r['text'].split()] + [EOS]
        lengths.append(len(ids)); tokens.append(ids+[PAD]*(max_length-len(ids)))
    return rows, vocab, torch.tensor(tokens), torch.tensor(lengths), torch.tensor([r['style'] for r in rows])

def get_lengths(tokens):
    """First EOS inclusive; if EOS is absent, use the available number of frames."""
    t=tokens.shape[1]; positions=torch.arange(t).expand_as(tokens)
    first=torch.where(tokens==EOS,positions,torch.full_like(positions,t)).min(1).values
    return torch.minimum(first+1,torch.full_like(first,t))

def render(vocab, ids):
    words=[]
    for i in ids:
        i=int(i)
        if i==EOS: break
        if i!=PAD: words.append(vocab.itos[i])
    return ' '.join(words)

def lexical_style(text):
    words=set(text.split()); pos=bool(words & set(POS)); neg=bool(words & set(NEG))
    if pos and not neg: return 1
    if neg and not pos: return 0
    return -1

def skeleton(text):
    return ' '.join('<style>' if w in POS+NEG else w for w in text.split())

def nll_per_sentence(logp, gold):
    return (F.nll_loss(logp.transpose(1,2),gold,reduction='none')*(gold!=PAD)).sum()/gold.shape[0]

def make_config(vocab, **updates):
    vals=dict(num_styles=2,num_layers=1,d_model=32,max_length=10,h=2,dropout=.1,
              learned_pos_embed=False,load_pretrained_embed=False,use_gumbel=False,
              num_classes=3,discriminator_method='Multi')
    vals.update(updates)
    return SimpleNamespace(**vals)

def mechanisms():
    seed_all()
    mod, original = load_source()
    orig=original(6,4).weight.detach().clone()
    fixed=mod.Embedding(6,4).weight.detach().clone()
    v=Vocab(['<unk>','<pad>','<eos>','bad','good','.','!','?','food'])
    import utils as original_utils
    rows=[[3,2,4,5],[4,4,8,2,1]]
    render_probe=[]
    for ids in rows:
        render_probe.append(dict(ids=ids, original=original_utils.tensor2text(v,torch.tensor([ids]))[0],
                                 first_eos=render(v,ids)))
    cfg=make_config(v,d_model=16,max_length=7)
    d=mod.Discriminator(cfg,v).eval()
    x=torch.tensor([[4,8,5,2,1,1,1]]); lengths=get_lengths(x); style=torch.ones(1,dtype=torch.long)
    with torch.no_grad():
        without=d(x,lengths); with_style=d(x,lengths,style)
        wrong_length=d(x,torch.tensor([2]))
    logits=torch.tensor([math.log(.2),math.log(.3),math.log(.5)],dtype=torch.float64,requires_grad=True)
    embeddings=torch.tensor([[1.,0.],[0.,2.],[-1.,1.]],dtype=torch.float64)
    target=torch.tensor([.4,.2],dtype=torch.float64)
    p=logits.softmax(0); mean=p@embeddings; loss=.5*((mean-target)**2).sum(); loss.backward()
    de=mean.detach()-target
    dp=embeddings@de
    analytic=p.detach()*(dp-(p.detach()*dp).sum())
    ce_logits=torch.tensor([0.,1.,2.],dtype=torch.float64,requires_grad=True)
    prob=ce_logits.softmax(0); ce=-prob[0].log()
    cegrad=torch.autograd.grad(ce,ce_logits,retain_graph=True)[0]
    negpgrad=torch.autograd.grad(-prob[0],ce_logits)[0]
    return dict(
        initialization=dict(original_nonzero=int(torch.count_nonzero(orig)), corrected_nonzero=int(torch.count_nonzero(fixed)), shape=list(orig.shape)),
        rendering=render_probe,
        discriminator_signature=dict(without_style=without[0].tolist(), with_style=with_style[0].tolist(),
            wrong_length=wrong_length[0].tolist(), max_delta_style=float((without-with_style).abs().max()),
            max_delta_length=float((without-wrong_length).abs().max()), without_input_length=8, with_input_length=9),
        soft_embedding=dict(p=p.detach().tolist(), embeddings=embeddings.tolist(), target=target.tolist(),
            mean=mean.detach().tolist(), loss=float(loss.detach()), gradient=logits.grad.tolist(), analytical=analytic.tolist(),
            hard_token=int(p.argmax()), hard_embedding=embeddings[p.argmax()].tolist()),
        loss_notation=dict(probabilities=prob.detach().tolist(), nll=float(ce.detach()), negative_probability=float(-prob[0].detach()),
            nll_gradient=cegrad.tolist(), negative_probability_gradient=negpgrad.tolist()),
        normalization=dict(lengths=[3,5],correct_token_probability=.25,
            summed_tokens_per_sentence=8*math.log(4)/2,token_mean=math.log(4),
            multi_three_groups=-3*math.log(.8),conditional_four_groups=-4*math.log(.8)),
        original_default_updates=dict(pretrain_F=500,outer=2000,D_per_outer=10,F_per_outer=5,total_F=10500,total_D=20000,total=30500),
        original_source=str(SOURCE.relative_to(ROOT)))

def sample_indices(rows, split, n_per_style, rng):
    candidates=[[i for i,r in enumerate(rows) if r['split']==split and r['style']==s] for s in [0,1]]
    return torch.tensor(np.concatenate([rng.choice(c,n_per_style,replace=True) for c in candidates]))

def step_d(model,disc,opt,x,lengths,styles,temperature):
    model.eval();disc.train()
    with torch.no_grad():
        same=model(x,None,lengths,styles,generate=True,differentiable_decode=True,temperature=temperature).exp()
        rev=model(x,None,lengths,1-styles,generate=True,differentiable_decode=True,temperature=temperature).exp()
    score=torch.cat([disc(x,lengths),disc(same,get_lengths(same.argmax(-1))),
                     disc(rev,get_lengths(rev.argmax(-1)))])
    label=torch.cat([styles+1,styles+1,torch.zeros_like(styles)])
    loss=F.nll_loss(score,label,reduction='sum')/len(x)
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(disc.parameters(),5);opt.step()
    return float(loss.detach())

def step_f(model,disc,opt,x,lengths,styles,temperature,cycle=True,drop=.1):
    model.train();disc.eval()
    for p in disc.parameters(): p.requires_grad_(False)
    noisy=x.clone()
    mask=(torch.rand(x.shape)<drop)&(x!=PAD)&(x!=EOS)
    noisy[mask]=UNK
    lp=model(noisy,x,lengths,styles,temperature=temperature)
    self_loss=nll_per_sentence(lp,x)
    cycle_loss,adv_loss=x.new_zeros((),dtype=torch.float),x.new_zeros((),dtype=torch.float)
    if cycle:
        soft=model(x,None,lengths,1-styles,generate=True,differentiable_decode=True,temperature=temperature).exp()
        gl=get_lengths(soft.argmax(-1))
        back=model(soft,x,gl,styles,temperature=temperature)
        cycle_loss=nll_per_sentence(back,x)
        # Multi D receives [CLS, sentence] in BOTH D and F steps.
        adv_loss=F.nll_loss(disc(soft,gl),1-styles+1)
    total=self_loss+cycle_loss+adv_loss
    opt.zero_grad();total.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
    for p in disc.parameters(): p.requires_grad_(True)
    return dict(self_nll=float(self_loss.detach()),cycle_nll=float(cycle_loss.detach()),
                adversarial_nll=float(adv_loss.detach()),total=float(total.detach()))

@torch.no_grad()
def evaluate(model,disc,rows,vocab,x,lengths,styles,split):
    model.eval();disc.eval();idx=torch.tensor([i for i,r in enumerate(rows) if r['split']==split])
    xx,ll,ss=x[idx],lengths[idx],styles[idx]
    source_lp=model(xx,xx,ll,ss)
    transferred=model(xx,None,ll,1-ss,generate=True,temperature=.7).argmax(-1)
    same=model(xx,None,ll,ss,generate=True,temperature=.7).argmax(-1)
    pred=[render(vocab,t) for t in transferred]; rec=[render(vocab,t) for t in same]
    details=[]
    for j,i in enumerate(idx.tolist()):
        r=rows[i]
        details.append(dict(index=i,source=r['text'],source_style=r['style'],target_style=1-r['style'],
            output=pred[j],reconstruction=rec[j],reference=r['reference'],
            target_style_correct=lexical_style(pred[j])==1-r['style'],
            content_skeleton_correct=skeleton(pred[j])==skeleton(r['text']),
            noun_preserved=r['noun'] in pred[j].split(),exact_reference=pred[j]==r['reference'],
            reconstruction_exact=rec[j]==r['text']))
    metrics={k:sum(d[k] for d in details)/len(details) for k in [
        'target_style_correct','content_skeleton_correct','noun_preserved','exact_reference','reconstruction_exact']}
    metrics.update(n=len(details),self_nll_per_sentence=float(nll_per_sentence(source_lp,xx)),
                   self_nll_per_token=float(nll_per_sentence(source_lp,xx)*len(xx)/(xx!=PAD).sum()))
    return dict(metrics=metrics,examples=details,indices=idx.tolist(),transferred=transferred.tolist(),same=same.tolist())

def train_model(pretrain_steps=400,adversarial_steps=500):
    seed_all();OUT.mkdir(parents=True,exist_ok=True)
    rows,vocab,x,lengths,styles=make_data()
    mod,_=load_source();cfg=make_config(vocab)
    model=mod.StyleTransformer(cfg,vocab);disc=mod.Discriminator(cfg,vocab)
    optf=torch.optim.Adam(model.parameters(),lr=8e-4,weight_decay=0)
    optd=torch.optim.Adam(disc.parameters(),lr=4e-4,weight_decay=0)
    rng=np.random.default_rng(SEED)
    history=[];start=time.monotonic()
    torch.save(dict(F=model.state_dict(),D=disc.state_dict()),OUT/'initial-weights.pt')
    for step in range(pretrain_steps):
        idx=sample_indices(rows,'train',8,rng)
        losses=step_f(model,disc,optf,x[idx],lengths[idx],styles[idx],1.,cycle=False)
        if step==0 or (step+1)%25==0:
            history.append(dict(phase='pretrain',step=step+1,temperature=1.,D_nll=None,**losses))
    pretrain=evaluate(model,disc,rows,vocab,x,lengths,styles,'test')
    torch.save(dict(F=model.state_dict(),D=disc.state_dict()),OUT/'pretrain-weights.pt')
    print(json.dumps({'phase':'pretrain_done','metrics':pretrain['metrics'],'elapsed':time.monotonic()-start}),flush=True)
    # Fixed budget. No checkpoint selection or stopping is based on dev/test scores.
    for step in range(adversarial_steps):
        temperature=1.-.3*step/max(1,adversarial_steps-1)
        idx=sample_indices(rows,'train',8,rng)
        dloss=step_d(model,disc,optd,x[idx],lengths[idx],styles[idx],temperature)
        idx=sample_indices(rows,'train',8,rng)
        losses=step_f(model,disc,optf,x[idx],lengths[idx],styles[idx],temperature)
        if step==0 or (step+1)%25==0:
            history.append(dict(phase='adversarial',step=step+1,temperature=temperature,D_nll=dloss,**losses))
        if (step+1)%100==0:
            print(json.dumps({'phase':'adversarial','step':step+1,**losses,'elapsed':time.monotonic()-start}),flush=True)
    elapsed=time.monotonic()-start
    torch.save(dict(F=model.state_dict(),D=disc.state_dict()),OUT/'final-weights.pt')
    evaluations={s:evaluate(model,disc,rows,vocab,x,lengths,styles,s) for s in ['train','dev','test']}
    np.savez_compressed(OUT/'controlled-data.npz',tokens=x.numpy(),lengths=lengths.numpy(),styles=styles.numpy())
    dump(OUT/'dataset.json',dict(vocab=vocab.itos,rows=rows))
    dump(OUT/'training-history.json',history)
    info=dict(seed=SEED,config=vars(cfg),pretrain_steps=pretrain_steps,adversarial_steps=adversarial_steps,
              F_updates=pretrain_steps+adversarial_steps,D_updates=adversarial_steps,batch_size=16,
              lr_F=8e-4,lr_D=4e-4,self_weight=1.,cycle_weight=1.,adversarial_weight=1.,word_drop=.1,
              freeze_D_in_F_step=True,eos_preserved_during_noise=True,
              decoder_temperature_evaluation=.7,elapsed_seconds=elapsed,
              params_F=sum(p.numel() for p in model.parameters()),params_D=sum(p.numel() for p in disc.parameters()),
              parameter_groups_F={n:sum(p.numel() for p in m.parameters()) for n,m in model.named_children()},
              parameter_groups_D={n:sum(p.numel() for p in m.parameters()) for n,m in disc.named_children()},
              pretrain_test=pretrain,final=evaluations,history=history)
    dump(OUT/'training.json',info)
    return model,disc,rows,vocab,x,lengths,styles,info

def self_only_control(pretrain_steps=400, continuation_steps=500):
    """Same initial seed, architecture, F-update count and temperature schedule."""
    seed_all();rows,vocab,x,ll,ss=make_data();mod,_=load_source();cfg=make_config(vocab)
    model=mod.StyleTransformer(cfg,vocab);disc=mod.Discriminator(cfg,vocab)
    opt=torch.optim.Adam(model.parameters(),lr=8e-4,weight_decay=0)
    rng=np.random.default_rng(SEED);history=[];started=time.monotonic()
    for step in range(pretrain_steps+continuation_steps):
        temp=1. if step<pretrain_steps else 1.-.3*(step-pretrain_steps)/max(1,continuation_steps-1)
        if step>=pretrain_steps:
            sample_indices(rows,'train',8,rng)  # match the main run's discarded D minibatch indices
        idx=sample_indices(rows,'train',8,rng)
        losses=step_f(model,disc,opt,x[idx],ll[idx],ss[idx],temp,cycle=False)
        if step==0 or (step+1)%25==0:history.append(dict(step=step+1,temperature=temp,**losses))
    evaluation={s:evaluate(model,disc,rows,vocab,x,ll,ss,s) for s in ['train','dev','test']}
    torch.save(dict(F=model.state_dict(),D=disc.state_dict()),OUT/'self-only-weights.pt')
    result=dict(F_updates=pretrain_steps+continuation_steps,D_updates=0,
                same_initial_seed=True,same_F_minibatch_indices=True,
                dropout_and_noise_stream_differ_after_pretraining=True,
                final=evaluation,history=history,elapsed_seconds=time.monotonic()-started)
    dump(OUT/'self-only-control.json',result)
    return result

def load_trained(stage='final'):
    rows,vocab,x,lengths,styles=make_data();mod,_=load_source();cfg=make_config(vocab)
    model=mod.StyleTransformer(cfg,vocab);disc=mod.Discriminator(cfg,vocab)
    ckpt=torch.load(OUT/f'{stage}-weights.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ckpt['F']);disc.load_state_dict(ckpt['D'])
    model.eval();disc.eval()
    return model,disc,rows,vocab,x,lengths,styles

def analysis_probes(model,disc,rows,vocab,x,lengths,styles):
    model.eval();disc.eval()
    test_idx=[i for i,r in enumerate(rows) if r['split']=='test']
    chosen=test_idx[0]
    with torch.no_grad():
        lp=model(x[chosen:chosen+1],None,lengths[chosen:chosen+1],1-styles[chosen:chosen+1],generate=True,temperature=.7)
        generated=lp.argmax(-1)
        attn=np.stack([a.numpy() for a in model.get_decode_src_attn_weight()])
        selflp=model(x[chosen:chosen+1],None,lengths[chosen:chosen+1],styles[chosen:chosen+1],generate=True,temperature=.7)
        selfattn=np.stack([a.numpy() for a in model.get_decode_src_attn_weight()])
        gold_generated=generated.clone()
        gold_length=int(get_lengths(generated)[0])
        gold_generated[:,gold_length:]=PAD
        base_tf=model(x[chosen:chosen+1],gold_generated,lengths[chosen:chosen+1],1-styles[chosen:chosen+1],temperature=.7)
        base_mean_nll=float(nll_per_sentence(base_tf,gold_generated)/gold_length)
        mask_cases=[]
        for position in range(int(lengths[chosen])-1):
            xx=x[chosen:chosen+1].clone();xx[0,position]=UNK
            changed=model(xx,None,lengths[chosen:chosen+1],1-styles[chosen:chosen+1],generate=True,temperature=.7)
            fixed_target=model(xx,gold_generated,lengths[chosen:chosen+1],1-styles[chosen:chosen+1],temperature=.7)
            fixed_mean_nll=float(nll_per_sentence(fixed_target,gold_generated)/gold_length)
            mask_cases.append(dict(position=position,word=vocab.itos[int(x[chosen,position])],
                 fixed_output_mean_nll=fixed_mean_nll,fixed_output_delta_nll=fixed_mean_nll-base_mean_nll,
                 output=render(vocab,changed.argmax(-1)[0]),
                 logprob_max_delta=float((lp-changed).abs().max())))
        # All 40 held-out sentences and their 40 conversions.
        ti=torch.tensor(test_idx);tx=x[ti];tl=lengths[ti];ts=styles[ti]
        tg=model(tx,None,tl,1-ts,generate=True,temperature=.7).argmax(-1);gl=get_lengths(tg)
        d_real,f_real=disc(tx,tl,return_features=True)
        d_gen,f_gen=disc(tg,gl,return_features=True)
        _,f_wrong=disc(tg,tl,return_features=True)
    feats=torch.cat([f_real,f_gen]).numpy()
    # High dimensional features and the entire t-SNE input are saved.
    labels=np.concatenate([ts.numpy(),2+ts.numpy()])
    coords=TSNE(n_components=2,perplexity=12,learning_rate='auto',init='pca',
                max_iter=750,random_state=SEED).fit_transform(feats)
    pca=PCA(n_components=2).fit(feats)
    pcoords=pca.transform(feats)
    centroids=np.stack([feats[labels==k].mean(0) for k in range(4)])
    dist=np.linalg.norm(centroids[:,None,:]-centroids[None,:,:],axis=2)
    np.savez_compressed(OUT/'representations.npz',features=feats,labels=labels,tsne=coords,pca=pcoords,
                        target_lengths=gl.numpy(),source_lengths=tl.numpy(),
                        real_scores=d_real.exp().numpy(),generated_scores=d_gen.exp().numpy(),
                        wrong_length_features=f_wrong.numpy())
    np.savez_compressed(OUT/'attention.npz',transfer=attn,reconstruction=selfattn,
                        source=x[chosen].numpy(),output=generated[0].numpy(),reconstruction_output=selflp.argmax(-1)[0].numpy())
    # Repeated word probe: input-position gradients differ, shared table rows coincide.
    sentence='the food food is great .'
    ids=[vocab.stoi[w] for w in sentence.split()]+[EOS]
    xx=torch.tensor([ids+[PAD]*(10-len(ids))]);ll=torch.tensor([len(ids)])
    gold=[vocab.stoi[w] for w in 'the food is bad .'.split()]+[EOS]
    yy=torch.tensor([gold+[PAD]*(10-len(gold))])
    calls=[]
    def hook(module,inputs,output):
        output.retain_grad();calls.append(output)
    handle=model.embed.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    lps=model(xx,yy,ll,torch.tensor([0]))
    loss=-lps[0,3,vocab.stoi['bad']];loss.backward();handle.remove()
    table=model.embed.token_embed.weight.grad.detach()
    position=calls[0].grad.detach()[0,:len(ids)]
    table_rows=table[xx[0,:len(ids)]]
    np.savez_compressed(OUT/'input-gradients.npz',position=position.numpy(),table_rows=table_rows.numpy(),
                        input_ids=xx[0,:len(ids)].numpy(),target_ids=yy[0,:len(gold)].numpy())
    grad=dict(sentence=sentence,target='the food is bad .',selected_target_index=3,
              selected_word='bad',loss=float(loss.detach()),
              repeated_positions=[1,2],table_row_difference=float((table_rows[1]-table_rows[2]).abs().max()),
              position_gradient_difference=float((position[1]-position[2]).abs().max()),
              position_norms=position.norm(dim=-1).tolist(),shared_table_norms=table_rows.norm(dim=-1).tolist())
    result=dict(chosen_global_index=chosen,chosen_source=rows[chosen]['text'],
                chosen_source_style=rows[chosen]['style'],chosen_target_style=1-rows[chosen]['style'],
                chosen_output=render(vocab,generated[0]),chosen_reconstruction=render(vocab,selflp.argmax(-1)[0]),
                source_length=int(lengths[chosen]),output_length=int(get_lengths(generated)[0]),
                attention_shape=list(attn.shape),fixed_output_base_mean_nll=base_mean_nll,mask_cases=mask_cases,gradient=grad,
                representation=dict(n=len(feats),dimension=feats.shape[1],groups=['real neg','real pos','neg to pos','pos to neg'],
                    tsne_seed=SEED,perplexity=12,max_iter=750,centroid_distances=dist.tolist(),
                    wrong_length_feature_max_difference=float((f_gen-f_wrong).abs().max()),
                    changed_length_count=int((gl!=tl).sum()),pca_explained_variance=pca.explained_variance_ratio_.tolist(),
                    exact_sentence_multiset_equal={
                        'neg_to_pos_vs_real_pos':Counter(render(vocab,t) for t,s in zip(tg,ts) if int(s)==0)==Counter(rows[i]['text'] for i in test_idx if rows[i]['style']==1),
                        'pos_to_neg_vs_real_neg':Counter(render(vocab,t) for t,s in zip(tg,ts) if int(s)==1)==Counter(rows[i]['text'] for i in test_idx if rows[i]['style']==0)}))
    dump(OUT/'analysis.json',result)
    return result

def corpus_audit():
    data=SOURCE/'data/yelp';results={}
    for split in ['train','dev','test']:
        for style in ['neg','pos']:
            p=data/f'{split}.{style}';lines=p.read_text(encoding='utf-8').splitlines()
            counts=[len(s.split()) for s in lines]
            results[f'{split}.{style}']=dict(sentences=len(lines),mean_words=float(np.mean(counts)),
                                           longer_than_15_words=sum(n>15 for n in counts))
    return results

def make_figures(results=None):
    if results is None: results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,n):
        fig.savefig(FIG/n,dpi=145,bbox_inches='tight');plt.close(fig)
    m=results['mechanisms'];t=results['training'];a=results['analysis']
    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    z=m['soft_embedding'];E=np.array(z['embeddings']);p=np.array(z['p'])
    ax[0].scatter(E[:,0],E[:,1],s=70,label='Word embeddings')
    for i,(xx,yy) in enumerate(E):ax[0].annotate(f'{i}: p={p[i]:.1f}',(xx,yy),xytext=(5,7),textcoords='offset points')
    ax[0].scatter(*z['mean'],marker='*',s=180,label='Soft mixture')
    ax[0].scatter(*z['target'],marker='x',s=90,label='Target')
    ax[0].legend(loc='lower left');ax[0].set(xlabel='Embedding dimension 1',ylabel='Embedding dimension 2',title='Soft tokens form an average embedding',xlim=(-1.15,1.45),ylim=(-.1,2.35))
    ax[1].bar(np.arange(3),z['gradient']);ax[1].axhline(0,color='black',lw=.8)
    ax[1].set(xticks=range(3),xlabel='Input logit',ylabel='d loss / d logit',title='Gradient through p @ E')
    fig.tight_layout();save(fig,'01-soft-embedding.png')
    hist=t['history'];fig,ax=plt.subplots(1,2,figsize=(11,3.7))
    pre=[r for r in hist if r['phase']=='pretrain'];adv=[r for r in hist if r['phase']=='adversarial']
    ax[0].plot([r['step'] for r in pre],[r['self_nll'] for r in pre]);ax[0].set(xlabel='Pretraining F updates',ylabel='NLL sum / sentence',title='Same-style reconstruction')
    for key,label in [('self_nll','Self'),('cycle_nll','Cycle'),('adversarial_nll','Style'),('D_nll','D, three groups')]:
        ax[1].plot([r['step'] for r in adv],[r[key] for r in adv],label=label)
    ax[1].legend();ax[1].set(xlabel='Adversarial round (one D + one F)',ylabel='Loss',title='Fixed training budget')
    fig.tight_layout();save(fig,'02-training-losses.png')
    fig,ax=plt.subplots(figsize=(10,3.8));keys=['target_style_correct','content_skeleton_correct','noun_preserved','reconstruction_exact']
    labels=['Target style','Content skeleton','Source noun','Exact reconstruction'];xx=np.arange(4)
    for offset,metrics,label in [(-.25,t['pretrain_test']['metrics'],f"Self pretrain: {t['pretrain_steps']} F updates"),(0,results['self_only']['final']['test']['metrics'],f"Self only: {results['self_only']['F_updates']} F updates"),(.25,t['final']['test']['metrics'],f"Three losses: {t['F_updates']} F updates")]:
        vals=[metrics[k] for k in keys];bars=ax.bar(xx+offset,vals,.25,label=label)
        ax.bar_label(bars,labels=[f'{v:.0%}' for v in vals],padding=3)
    ax.set(xticks=xx,xticklabels=labels,ylim=(0,1.2),ylabel='Fraction of 40 held-out sentences',title='Synthetic unpaired experiment: seen words, held-out template/noun contexts')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=1);save(fig,'03-heldout-results.png')
    att=np.load(OUT/'attention.npz');vocab=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))['vocab']
    sl=a['source_length'];ol=a['output_length']
    src=['STYLE']+[vocab[i] for i in att['source'][:sl]];dst=[vocab[i] for i in att['output'][:ol]]
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for head,ax in enumerate(axs):
        im=ax.imshow(att['transfer'][0,0,head,:ol,:sl+1],vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set(xticks=range(len(src)),xticklabels=src,yticks=range(len(dst)),yticklabels=dst,title=f'Cross-attention, head {head+1}')
        ax.tick_params(axis='x',rotation=40);ax.set_xlabel('Encoder memory position');ax.set_ylabel('Generated token')
    fig.colorbar(im,ax=axs,label='Attention weight');save(fig,'04-cross-attention.png')
    rep=np.load(OUT/'representations.npz');fig,axs=plt.subplots(1,2,figsize=(11,4.1))
    colors=['#d55e00','#0072b2','#e69f00','#009e73']
    for j,k in enumerate(['tsne','pca']):
        for group,label in enumerate(a['representation']['groups']):
            z=rep[k][rep['labels']==group];axs[j].scatter(z[:,0],z[:,1],s=24,alpha=.8,c=colors[group],label=label)
        axs[j].set(title='t-SNE (perplexity 12)' if j==0 else 'PCA of the same 32-dimensional CLS vectors',xlabel='Coordinate 1',ylabel='Coordinate 2')
    axs[1].legend(loc='upper left',bbox_to_anchor=(1.01,1));fig.tight_layout();save(fig,'05-cls-representations.png')
    g=a['gradient'];fig,ax=plt.subplots(figsize=(10,3.8));xx=np.arange(len(g['position_norms']))
    ax.bar(xx-.17,g['position_norms'],.34,label='Gradient at each encoder input position')
    ax.bar(xx+.17,g['shared_table_norms'],.34,label='Gradient of the shared word-table row')
    words=g['sentence'].split()+['<eos>'];ax.set(xticks=xx,xticklabels=[f'{i}: {w}' for i,w in enumerate(words)],
        ylabel='L2 norm',title='The two occurrences of “food” share a table row')
    ax.legend();fig.tight_layout();save(fig,'06-position-vs-table-gradient.png')
    fig,ax=plt.subplots(figsize=(11,3.4));cases=a['mask_cases'];xx=np.arange(len(cases))
    ax.bar(xx,[r['fixed_output_delta_nll'] for r in cases]);ax.set(xticks=xx,xticklabels=[f"{r['position']}: {r['word']}" for r in cases],
         ylabel='Change in original output NLL / token',title='Mask one source token; score the same original generated sentence')
    fig.tight_layout();save(fig,'07-input-masking.png')
    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    sig=m['discriminator_signature'];xx=np.arange(3)
    for off,key,label in [(-.25,'without_style','D training signature'),(0,'with_style','Original F-step signature'),(.25,'wrong_length','Shortened input mask')]:
        ax[0].bar(xx+off,np.exp(sig[key]),.25,label=label)
    ax[0].set(xticks=xx,xticklabels=['fake','negative','positive'],ylabel='Class probability',title='Same small D, different input contract');ax[0].legend(fontsize=8)
    q=m['loss_notation']
    ax[1].bar(xx-.17,q['nll_gradient'],.34,label='−log p(target)')
    ax[1].bar(xx+.17,q['negative_probability_gradient'],.34,label='−p(target)')
    ax[1].set(xticks=xx,xlabel='Logit index',ylabel='Gradient',title='Probability and log probability change the update');ax[1].legend()
    fig.tight_layout();save(fig,'08-source-code-probes.png')
    return [p.relative_to(ROOT).as_posix() for p in sorted(FIG.glob('*.png'))]

def run(pretrain_steps=400,adversarial_steps=500):
    OUT.mkdir(parents=True,exist_ok=True)
    mech=mechanisms()
    model,disc,rows,vocab,x,ll,ss,training=train_model(pretrain_steps,adversarial_steps)
    analysis=analysis_probes(model,disc,rows,vocab,x,ll,ss)
    control=self_only_control(pretrain_steps,adversarial_steps)
    result=dict(mechanisms=mech,training=training,analysis=analysis,self_only=control,original_yelp_corpus=corpus_audit())
    dump(OUT/'results.json',result)
    result['figures']=make_figures(result);dump(OUT/'results.json',result)
    print(json.dumps({'finished':True,'F_parameters':training['params_F'],'D_parameters':training['params_D'],
         'test':training['final']['test']['metrics'],'seconds':training['elapsed_seconds']}),flush=True)
    return result

if __name__=='__main__':
    run()
