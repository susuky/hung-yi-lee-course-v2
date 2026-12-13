"""Worked numerical examples and figures for the coreference lesson."""
from pathlib import Path
import json, math, sys
import numpy as np
import torch
from torch import nn
from coreference2020 import OUT,ROOT,dump,metric_counts,aggregate,scores_numpy,gold_clusters
FIG=ROOT/'assets/diagrams/coreference-2020'

def softmax(x):
    z=np.asarray(x,dtype=float);q=np.exp(z-z.max(axis=-1,keepdims=True))
    return q/q.sum(axis=-1,keepdims=True)

def mechanisms():
    counts=[]
    for n in [4,10,100,1000]:
        spans=n*(n+1)//2;limit=min(10,n);limited=n*limit-limit*(limit-1)//2
        k=min(400,limited)
        counts.append({'tokens':n,'all_spans':spans,'width_limit':limit,'limited_spans':limited,
                       'all_pairs':spans*(spans-1)//2,'kept':k,'kept_pairs':k*(k-1)//2})
    lexical=np.array([[1.,0.],[.3,.1],[0.,.2],[.1,1.]])
    head_logits=np.array([-1.,-.5,.2,1.3]);weights=softmax(head_logits);attended=weights@lexical
    cases=[]
    for mention in [-3.,0.,3.]:
        logits=np.array([0.,mention+1.1,mention+1.2]);p=softmax(logits)
        scores=torch.tensor(logits,dtype=torch.float64,requires_grad=True)
        loss=torch.logsumexp(scores,0)-torch.logsumexp(scores[1:],0)
        loss.backward()
        posterior=np.r_[0.,softmax(logits[1:])]
        cases.append({'current_mention_score':mention,'antecedent_mention_scores':[.4,-.2],
                      'pair_scores':[.7,1.4],'logits':logits.tolist(),'probabilities':p.tolist(),
                      'conditional_nonnull':softmax(logits[1:]).tolist(),
                      'gold_antecedents':[1,2],'marginal_loss':float(loss.detach()),
                      'forced_first_loss':float(-np.log(p[1])),
                      'gradient_autograd':scores.grad.tolist(),'gradient_formula':(p-posterior).tolist(),
                      'current_mention_gradient':float(scores.grad[1:].sum())})
    # An explicit one-step, two-dimensional instance of the higher-order update.
    g=np.array([[1.,0.],[0.,1.],[.6,.4]])
    expectation=.6*g[0]+.4*g[1];gate=np.array([.25,.75])
    current_span=np.array([.2,.8]);updated=gate*current_span+(1-gate)*expectation
    # Entity equalization: columns are possible first mentions, rows are mentions.
    p=np.array([[1.,0.,0.,0.],[.1,.9,0.,0.],[.1,.45,.45,0.]])
    q=np.zeros((3,3))
    for i in range(3):
        q[i,i]=p[i,0]
        for j in range(i):q[i,j]=sum(p[i,k+1]*q[k,j] for k in range(j,i))
    prefix_entities=[];equalized=[]
    for i in range(3):
        e=q[:i+1].T@g[:i+1];prefix_entities.append(e.tolist());equalized.append((q[i]@e).tolist())
    direct=p[2,0]*g[2]+p[2,1]*g[0]+p[2,2]*g[1]
    key=[list('abc'),list('defg')];response=[list('ab'),list('cd'),list('fghi')]
    metric=aggregate([metric_counts(key,response)])
    overlaps=[[len(set(a)&set(b)) for b in response] for a in key]
    wikicrem={'candidate_one_token':[.24],'candidate_two_tokens':[.35,.35],
              'mean_log_scores':[float(np.mean(np.log([.24]))),float(np.mean(np.log([.35,.35])))],
              'products':[.24,.35*.35],
              'training_example':{'correct_probability':.2,'wrong_probability':.3,'alpha':10.,'beta':.2,
                                  'loss':float(-np.log(.2)+10*max(0,np.log(.3)-np.log(.2)+.2))}}
    history_tokens=['Messi','how','tall','Messi'];history_attention=[.2,.1,.2,.5]
    current_tokens=['he','and','Ronaldo'];current_attention=[.4,.35,.25];lam=.6;copied={}
    for w,a in zip(history_tokens,history_attention):copied[w]=copied.get(w,0)+lam*a
    for w,a in zip(current_tokens,current_attention):copied[w]=copied.get(w,0)+(1-lam)*a
    source_g=np.array([[1.,0.]]+[[0.,1.]]*9);current=np.array([1.,0.])
    cheap=source_g@current
    result={'candidate_counts':counts,
            'span_example':{'tokens':['lake','side','small','house'],'lexical':lexical.tolist(),
                            'head_logits':head_logits.tolist(),'attention':weights.tolist(),'weighted_head':attended.tolist()},
            'dummy_antecedent':cases,
            'higher_order':{'span_vectors':g.tolist(),'antecedent_probabilities':[.6,.4],'expected_antecedent':expectation.tolist(),
                            'gate':gate.tolist(),'current_span':current_span.tolist(),'updated_span':updated.tolist()},
            'entity_equalization':{'antecedent_probabilities':p.tolist(),'q':q.tolist(),'span_vectors':g.tolist(),
                                   'prefix_entity_vectors':prefix_entities,'equalized':equalized,
                                   'direct_expected_third':direct.tolist()},
            'coarse_pruning':{'antecedent_vectors':source_g.tolist(),'current_vector':current.tolist(),
                              'bilinear_matrix':np.eye(2).tolist(),'cheap_scores':cheap.tolist(),
                              'nearest_three':[7,8,9],'coarse_three':np.argsort(-cheap,kind='stable')[:3].tolist(),'correct_antecedent':0},
            'metric_example':{'gold':key,'predicted':response,'intersection_sizes':overlaps,'scores':metric},
            'wikicrem':wikicrem,
            'pointer_copy':{'lambda_history':lam,'history_tokens':history_tokens,'history_attention':history_attention,
                            'current_tokens':current_tokens,'current_attention':current_attention,'word_probabilities':copied}}
    dump(OUT/'arithmetic.json',result)
    print(json.dumps({'arithmetic_written':True,'metric_example':metric,'dummy':cases,'wikicrem':wikicrem},ensure_ascii=False))
    return result

def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'figure.facecolor':'#f5f7fb','axes.facecolor':'white',
                         'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'#f5f7fb','axes.titleweight':'bold'})
    FIG.mkdir(parents=True,exist_ok=True)
    metrics=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    corpus=json.loads((OUT/'corpus.json').read_text(encoding='utf-8'))
    history=json.loads((OUT/'training-log.json').read_text(encoding='utf-8'))
    ar=json.loads((OUT/'arithmetic.json').read_text(encoding='utf-8'))
    arrays=np.load(OUT/'test-forward-arrays.npz')
    colors=['#176b87','#df8243','#3a8b70','#8e68ac']
    made=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=16,fontweight='bold')
        fig.savefig(FIG/(name+'.png'),dpi=145);plt.close(fig);made.append(name+'.png')
    fig,ax=plt.subplots(figsize=(7.5,5.2),layout='constrained')
    words=['Ada','showed','her','book']
    for i in range(4):
        for j in range(i,4):
            ax.add_patch(Rectangle((j-.42,i-.35),.84,.7,facecolor=colors[(j-i)%4],alpha=.85))
            ax.text(j,i,f'[{i}, {j}]',ha='center',va='center',color='white',fontsize=13)
    ax.set_xticks(range(4),[f'{i}: {w}' for i,w in enumerate(words)]);ax.set_yticks(range(4),[f'{i}: {w}' for i,w in enumerate(words)])
    ax.set_xlim(-.6,3.6);ax.set_ylim(3.55,-.55);ax.set_xlabel('Last token');ax.set_ylabel('First token')
    save(fig,'01-ten-spans','Four tokens, ten contiguous spans')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
    axes[0].semilogy([h['step'] for h in history],[h['loss'][1] for h in history],'o-',ms=3,color=colors[0])
    joint=[h for h in history if h['phase']=='joint']
    axes[1].semilogy([h['step'] for h in joint],[h['loss'][2] for h in joint],'o-',ms=3,color=colors[1])
    for ax in axes:ax.set_xlabel('Completed optimizer updates');ax.grid(alpha=.2)
    axes[0].axvline(400,color='#778',ls='--');axes[0].set_title('Mention loss');axes[1].set_title('Antecedent marginal loss')
    save(fig,'02-training-loss','400 mention updates, then 1,000 joint updates')
    fig,ax=plt.subplots(figsize=(9.5,4.8),layout='constrained')
    states=['initial','mention','final'];xx=np.arange(3)
    recalls=[100*metrics[s+'-k18']['candidate_mention_recall'] for s in states]
    f1=[100*metrics[s+'-k18']['conll_f1'] for s in states]
    ax.bar(xx-.18,recalls,.36,label='Gold mentions retained',color=colors[0])
    ax.bar(xx+.18,f1,.36,label='Mean cluster F1',color=colors[1])
    for i in range(3):
        ax.text(i-.18,recalls[i]+2,f'{recalls[i]:.1f}',ha='center',fontsize=10)
        ax.text(i+.18,f1[i]+2,f'{f1[i]:.1f}',ha='center',fontsize=10)
    ax.set_xticks(xx,['Initial','Mention only (400)','Joint (1,400)']);ax.set_ylim(0,116);ax.set_ylabel('Percent');ax.legend(loc='upper left',fontsize=9)
    save(fig,'03-stages','Mention recall and cluster F1 across training')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.6),layout='constrained')
    keeps=[6,12,18,'all'];xx=np.arange(4)
    axes[0].plot(xx,[100*metrics['final-k'+str(k)]['candidate_mention_recall'] for k in keeps],'o-',color=colors[0],label='Mention recall')
    axes[0].plot(xx,[100*metrics['final-k'+str(k)]['conll_f1'] for k in keeps],'s-',color=colors[1],label='Mean cluster F1')
    axes[0].set_ylabel('Percent');axes[0].set_ylim(0,108);axes[0].legend(fontsize=9);axes[0].grid(alpha=.2)
    pair_counts=[15,66,153,np.mean([47*46/2,50*49/2])]
    axes[1].bar(xx,pair_counts,color=colors[0])
    for i,v in enumerate(pair_counts):axes[1].text(i,v+20,str(int(v)),ha='center')
    axes[1].set_ylim(0,1320);axes[1].set_ylabel('Antecedent pairs per document')
    for ax in axes:ax.set_xticks(xx,['6','12','18','All (47 / 50)']);ax.set_xlabel('Kept candidate spans')
    save(fig,'04-pruning','A smaller candidate list changes both cost and errors')
    d=corpus['documents']['test'][0]
    spans=arrays['final_0000_spans']
    object_span=next((a,b) for a,b,c in d['mentions'] if c=='O' and b-a==2)
    span_index=next(i for i,s in enumerate(spans) if tuple(s)==object_span)
    word_range=np.arange(object_span[0],object_span[1]+1)
    att=np.stack([arrays[s+'_0000_attention'][span_index,word_range] for s in states])
    fig,ax=plt.subplots(figsize=(7.8,4.3),layout='constrained')
    heat=ax.imshow(att,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    for (i,j),v in np.ndenumerate(att):ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.6 else '#223')
    ax.set_xticks(range(3),[d['tokens'][i] for i in word_range]);ax.set_yticks(range(3),['Initial','Mention only','Joint'])
    fig.colorbar(heat,ax=ax,label='Within-span attention weight')
    save(fig,'05-span-attention','The saved models weight the words inside the same span')
    gold_set={s for c in gold_clusters(d) for s in c}
    gi=np.array([i for i,s in enumerate(spans) if tuple(s) in gold_set])
    m=arrays['final_0000_mention'][gi];pair=arrays['final_0000_pair'][np.ix_(gi,gi)]
    kept,score,ant=scores_numpy(m,pair,'all');prob=softmax(score)
    labels=[' '.join(d['tokens'][a:b+1])+f' [{a}:{b}]' for a,b in spans[gi]]
    fig,ax=plt.subplots(figsize=(11.8,7.8),layout='constrained')
    heat=ax.imshow(prob,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    for (i,j),v in np.ndenumerate(prob):
        if v>.035:ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v>.6 else '#223')
    ax.set_yticks(range(len(labels)),labels,fontsize=9);ax.set_xticks(range(len(labels)+1),['null']+labels,rotation=65,ha='right',fontsize=9)
    ax.set_xlabel('Antecedent choice');ax.set_ylabel('Current mention')
    fig.colorbar(heat,ax=ax,label='Probability')
    save(fig,'06-antecedent-probabilities','Gold-mention input: each row chooses an earlier mention or null')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
    grid=np.linspace(-5,4,100);prob=softmax(np.stack([np.zeros_like(grid),grid+1.1,grid+1.2],1))
    for i,label in enumerate(['null','antecedent 1','antecedent 2']):axes[0].plot(grid,prob[:,i],label=label,color=colors[i])
    axes[0].set_ylabel('Probability with null');axes[0].legend(fontsize=9)
    conditional=prob[:,1:]/prob[:,1:].sum(1,keepdims=True)
    for i in range(2):axes[1].plot(grid,conditional[:,i],label=f'antecedent {i+1}',color=colors[i+1])
    axes[1].set_ylabel('Probability conditional on making a link');axes[1].set_ylim(0,1);axes[1].legend(fontsize=9)
    for ax in axes:ax.set_xlabel('Current mention score');ax.grid(alpha=.2)
    save(fig,'07-null-choice','One shared score changes null versus link')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7),layout='constrained')
    overlap=np.array(ar['metric_example']['intersection_sizes'])
    heat=axes[0].imshow(overlap,vmin=0,vmax=2,cmap='Blues',aspect='auto')
    for (i,j),v in np.ndenumerate(overlap):axes[0].text(j,i,str(v),ha='center',va='center',color='white' if v==2 else '#223',fontsize=14)
    axes[0].set_xticks(range(3),['{a,b}','{c,d}','{f,g,h,i}']);axes[0].set_yticks(range(2),['{a,b,c}','{d,e,f,g}'])
    axes[0].set_xlabel('Predicted clusters');axes[0].set_ylabel('Gold clusters');fig.colorbar(heat,ax=axes[0],ticks=[0,1,2],label='Shared mentions')
    values=[ar['metric_example']['scores'][k]['f1']*100 for k in ['muc','b3','ceafe']]
    axes[1].bar(['MUC','B3','CEAF e'],values,color=colors[:3]);axes[1].set_ylim(0,64);axes[1].set_ylabel('F1 (%)')
    for i,v in enumerate(values):axes[1].text(i,v+1.5,f'{v:.2f}',ha='center')
    save(fig,'08-cluster-metrics','A missed mention, two extra mentions, and three different scores')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
    q=np.array(ar['entity_equalization']['q']);heat=axes[0].imshow(q,vmin=0,vmax=1,cmap='Blues')
    for (i,j),v in np.ndenumerate(q):axes[0].text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.6 else '#223')
    axes[0].set_xticks(range(3),['Entity 1','Entity 2','Entity 3']);axes[0].set_yticks(range(3),['Mention 1','Mention 2','Mention 3'])
    fig.colorbar(heat,ax=axes[0],label='Entity membership probability')
    direct=ar['entity_equalization']['direct_expected_third'];equal=ar['entity_equalization']['equalized'][2];xx=np.arange(2)
    axes[1].bar(xx-.18,direct,.36,label='Direct antecedent average',color=colors[0])
    axes[1].bar(xx+.18,equal,.36,label='Entity equalization sum',color=colors[1])
    axes[1].set_xticks(xx,['Feature 1','Feature 2']);axes[1].set_ylabel('Representation value');axes[1].legend(fontsize=8)
    save(fig,'09-entity-equalization','Earlier mentions contribute through a soft entity assignment')
    dump(OUT/'figures.json',{'figures':made,'count':len(made),'source':'Saved training arrays and arithmetic.json'})
    print(json.dumps({'figures':made}))
    return made

if __name__=='__main__':
    mechanisms();plots()
