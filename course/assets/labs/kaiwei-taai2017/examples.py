from pathlib import Path
from itertools import product
from collections import defaultdict
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
ROOT=Path.cwd()
OUT=ROOT/'assets/labs/kaiwei-taai2017'
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
results={'description':'TAAI2017 原表實算與新增教學小例；所有新增資料均明列在程式。'}

# 1. Original page 10, additive local scores.
entity=np.array([[.05,.85,.10],[.10,.60,.30],[.05,.50,.45]])
relation=np.array([[.05,.45,.50],[.10,.05,.85]])
enames=['other','PER','LOC']; rnames=['irrelevant','spouse_of','born_in']
def er_valid(v):
    a,b,c,r,s=v
    for u,w,t in [(a,b,r),(b,c,s)]:
        if t==1 and (u!=1 or w!=1):return False
        if t==2 and (u!=1 or w!=2):return False
    return True
er=[]
for v in product(range(3),repeat=5):
    sc=sum(entity[i,v[i]] for i in range(3))+sum(relation[i,v[i+3]] for i in range(2))
    er.append({'ids':list(v),'labels':[enames[x] for x in v[:3]]+[rnames[x] for x in v[3:]],'score':float(sc),'valid':er_valid(v)})
er.sort(key=lambda x:x['score'],reverse=True)
results['original_entity_relation']={'total':len(er),'feasible':sum(x['valid'] for x in er),'local_best':er[0],'joint_best':next(x for x in er if x['valid']),'all_candidates':er}

# 2. Original pages 54-59; hard domain versus finite violation feature.
states=np.array(list(product([0,1],repeat=3)),dtype=int)
hard=[{'labels':''.join('B' if v else 'A' for v in y),'B_count':int(y.sum()),'allowed':bool(y.sum()<=1),'violation_feature':int(0 if y.sum()<=1 else -1),'score_with_B_bonus_2':int(2*y.sum()-(y.sum()>1))}for y in states]
coeff=np.array([.5,.3,.2,.6,.1,.3,.7,.1,.1,.1])
ilp=[]
for a,b,r in product(range(3),range(3),range(4)):
    y=np.zeros(10,dtype=int);y[a]=1;y[3+b]=1;y[6+r]=1
    valid=bool(2*y[6]-y[0]-y[3]<=0)
    ilp.append({'y':y.tolist(),'score':float(coeff@y),'spouse_constraint_lhs':int(2*y[6]-y[0]-y[3]),'valid':valid})
best=max((x for x in ilp if x['valid']),key=lambda x:x['score'])
results['hard_constraints']={'three_labels':hard,'original_ilp_total':len(ilp),'original_ilp_feasible':sum(x['valid'] for x in ilp),'original_ilp_best':best}

# 3. Five-mention L3M. Dummy link weight is exp(0)=1.
weights=[np.array(x,float)for x in [[1],[1,4],[1,.3,.2],[1,3,4,.5],[1,.2,.2,5,.3]]]
probs=[a/a.sum()for a in weights]
gold=((1,2,4),(3,5))
def clustering(parents):
    roots={}
    for i,j in enumerate(parents,1):roots[i]=i if j==0 else roots[j]
    groups=defaultdict(list)
    for i,r in roots.items():groups[r].append(i)
    return tuple(sorted(tuple(g)for g in groups.values()))
forests=[];cluster_probs=defaultdict(float)
for parents in product(*[range(i)for i in range(1,6)]):
    pr=math.prod(probs[i-1][j]for i,j in enumerate(parents,1))
    c=clustering(parents);cluster_probs[c]+=pr
    forests.append({'parents':list(parents),'clusters':[list(t)for t in c],'probability':pr})
gold_forests=[f for f in forests if tuple(tuple(x)for x in f['clusters'])==gold]
gold_sets=[[0],[1],[0],[1,2],[3]]
factorized=math.prod(sum(probs[i][j]for j in js)for i,js in enumerate(gold_sets))
# Gradient of row 4: p minus re-normalized correct mass; dummy logit fixed at 0.
s=torch.tensor(np.log(weights[3][1:]),dtype=torch.float64,requires_grad=True)
z=torch.cat([torch.zeros(1,dtype=torch.float64),s])
loss=torch.logsumexp(z,0)-torch.logsumexp(z[1:3],0)
loss.backward()
before=float(loss.detach());grad=s.grad.detach().numpy()
new_z=torch.cat([torch.zeros(1,dtype=torch.float64),s.detach()-.5*s.grad])
after=float(torch.logsumexp(new_z,0)-torch.logsumexp(new_z[1:3],0))
q=np.array([0,3/7,4/7,0]);analytic=probs[3]-q
results['l3m_five_mentions']={'names':['Chris1','Chris2','his father3','him4','Mr. Robin5'],'unnormalized_weights':[x.tolist()for x in weights],'probabilities':[x.tolist()for x in probs],'gold_clusters':[list(t)for t in gold],'forest_count':len(forests),'partition_count':len(cluster_probs),'total_probability':sum(cluster_probs.values()),'gold_forests':gold_forests,'gold_probability_enumeration':cluster_probs[gold],'gold_probability_factorization':factorized,'gold_nll':-math.log(factorized),'best_cluster':{'clusters':[list(t)for t in max(cluster_probs,key=cluster_probs.get)],'probability':max(cluster_probs.values())},'row4_gradient':{'analytic_all_logits':analytic.tolist(),'autograd_trainable_logits':grad.tolist(),'learning_rate':.5,'loss_before':before,'loss_after':after},'all_forests':forests}
fig,ax=plt.subplots(figsize=(7.5,3.5))
vals=[x['probability'] for x in gold_forests]+[factorized]
ax.bar(['Forest A','Forest B','Same gold clustering'],vals,color=['#136c83','#4e9eb1','#d08b32'])
for i,v in enumerate(vals):ax.text(i,v+.006,f'{v:.6f}',ha='center')
ax.set(ylim=(0,max(vals)*1.2),ylabel='Probability',title='Two latent forests contribute to one clustering')
fig.tight_layout();fig.savefig(FIG/'01-latent-forest-mass.png');plt.close(fig)

# 4. At a fixed previous clustering, summed probability may beat best edge.
gamma_values=[.15,.25,.5,.75,1.]
temperature=[]
for g in gamma_values:
    scores=np.log([1,3,3,5])/g;scores-=scores.max()
    p=np.exp(scores);p/=p.sum()
    temperature.append({'gamma':g,'new_cluster':float(p[0]),'cluster_A_two_links':float(p[1]+p[2]),'cluster_B_one_link':float(p[3]),'choice':'A'if p[1]+p[2]>p[3]else'B'})
results['l3m_temperature']={'link_weights':[1,3,3,5],'switch_gamma':math.log(5/3)/math.log(2),'rows':temperature}
fig,ax=plt.subplots(figsize=(7.5,3.6))
for key,label,col in [('cluster_A_two_links','Cluster A: two links','#136c83'),('cluster_B_one_link','Cluster B: one link','#bc6543'),('new_cluster','New cluster','#687684')]:
    ax.plot(gamma_values,[r[key]for r in temperature],'o-',label=label,color=col)
ax.axvline(results['l3m_temperature']['switch_gamma'],ls=':',c='#555')
ax.set(xlabel='Temperature gamma',ylabel='Probability mass',ylim=(0,1));ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(FIG/'02-temperature-cluster-choice.png');plt.close(fig)

# 5. Original theorem's epsilon=0 condition on a four-state toy domain.
domain=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],int)
sequence=[np.array(x,float)for x in [[3,2,1],[4,1,.5],[2.5,2,1],[2,4,1]]]
cache=[];history=[]
for c in sequence:
    reused=None
    for cold,zold in cache:
        if np.all((2*zold-1)*(cold-c)<=1e-12):
            reused=zold.copy();break
    scores=domain@c
    if reused is None:
        z=domain[int(np.argmax(scores))].copy();cache.append((c.copy(),z.copy()))
    else:z=reused
    history.append({'c':c.tolist(),'cache_hit':reused is not None,'solution':z.tolist(),'score':float(c@z),'enumerated_best':float(max(scores)),'all_scores':scores.tolist()})
cold=sequence[0];cnew=sequence[-1];zold=np.array([1,0,0]);epsilon=1.
condition=(2*zold-1)*(cold-cnew)
M=(abs(cnew[0])+abs(cnew[1]))/(cnew@zold)
results['amortized_inference']={'feasible_vectors':domain.tolist(),'history':history,'solver_calls':sum(not r['cache_hit']for r in history),'cache_hits':sum(r['cache_hit']for r in history),'relaxed_example':{'epsilon':epsilon,'lhs':condition.tolist(),'rhs':(epsilon*abs(cnew)).tolist(),'passed':bool(np.all(condition<=epsilon*abs(cnew))),'cached_value':float(cnew@zold),'optimal_value':float(max(domain@cnew)),'M_for_this_pair':float(M),'guaranteed_ratio':float(1/(1+M*epsilon)),'actual_ratio':float(cnew@zold/max(domain@cnew))}}
fig,ax=plt.subplots(figsize=(8,3.7))
x=np.arange(4);labels=['000','100','010','001']
for i,r in enumerate(history):
    ax.plot(x,r['all_scores'],'o-',label=f'q{i+1}: '+str(r['c']))
ax.set_xticks(x,labels);ax.set(ylabel='Objective score',xlabel='Feasible binary vector');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(FIG/'03-amortized-objectives.png');plt.close(fig)

# 6. Original algebra question pages 92-96.
eq=[('wrong',[[1,1],[1,-1]],[4,6]),('age_problem',[[1,-4],[1,-6]],[0,-20]),('equivalent',[[1,-4],[1,-6]],[0,-20])]
results['implicit_supervision']=[{'name':n,'A':A,'b':b,'solution':np.linalg.solve(np.array(A,float),np.array(b,float)).tolist()}for n,A,b in eq]

# 7. Logged feedback: 80 common,20 descriptive; reward 1 versus3.
mu=np.array([.8,.2]);pi=np.array([.2,.8]);reward=np.array([1.,3.])
actions=np.array([0]*80+[1]*20);w=pi[actions]/mu[actions]
ips=float(np.mean(reward[actions]*w));naive=float(np.mean(reward[actions]))
clips=[{'M':m,'estimate':float(np.mean(reward[actions]*np.minimum(m,w)))}for m in [1,2,3,4,10]]
rng=np.random.default_rng(20261124);sim=[]
for mb in [.2,.02]:
    logging=np.array([1-mb,mb])
    for n in [10,50,100,1000]:
        a=(rng.random((1000,n))<mb).astype(int)
        est=(reward[a]*pi[a]/logging[a]).mean(axis=1)
        sim.append({'logging_B_probability':mb,'n':n,'replicates':1000,'mean':float(est.mean()),'std':float(est.std(ddof=1)),'true_reward':float(pi@reward),'q05':float(np.quantile(est,.05)),'q95':float(np.quantile(est,.95))})
results['counterfactual']={'logging_policy':mu.tolist(),'target_policy':pi.tolist(),'reward_per_action':reward.tolist(),'action_counts':[80,20],'naive':naive,'ips':ips,'true_target_reward':float(pi@reward),'importance_weights':(pi/mu).tolist(),'clipped':clips,'simulation':sim}
fig,ax=plt.subplots(figsize=(7.5,3.6))
for mb,col in[(.2,'#136c83'),(.02,'#bc6543')]:
    rr=[x for x in sim if x['logging_B_probability']==mb]
    ax.plot([r['n']for r in rr],[r['std']for r in rr],'o-',label=f'logging P(B)={mb}',color=col)
ax.set_xscale('log');ax.set_yscale('log');ax.set(xlabel='Logged samples',ylabel='SD across 1,000 repeated logs');ax.legend()
fig.tight_layout();fig.savefig(FIG/'04-ips-sampling-variation.png');plt.close(fig)
# 8. A three-mention counterexample for greedy cluster probabilities.
small_probs=[np.array([1.]),np.array([.55,.45]),np.array([.05,.475,.475])]
small_clusters=defaultdict(float)
for parents in product(range(1),range(2),range(3)):
    pr=math.prod(small_probs[i-1][j]for i,j in enumerate(parents,1))
    small_clusters[clustering(parents)]+=pr
results['l3m_greedy_counterexample']={'probabilities':[p.tolist()for p in small_probs],'greedy_partition':[[1,3],[2]],'greedy_partition_probability':small_clusters[((1,3),(2,))],'best_partition':[list(t)for t in max(small_clusters,key=small_clusters.get)],'best_partition_probability':max(small_clusters.values()),'all_partition_probabilities':[{'clusters':[list(t)for t in c],'probability':pr}for c,pr in small_clusters.items()]}

# Save actual results in plain JSON; no file-integrity mechanisms.
(OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in results.items() if k in ['amortized_inference','counterfactual','implicit_supervision']},ensure_ascii=False))
print('entity',results['original_entity_relation']['joint_best'])
print('ilp',best)
print('l3m',json.dumps({k:v for k,v in results['l3m_five_mentions'].items() if k not in ['all_forests']},ensure_ascii=False))
