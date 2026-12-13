# %%
from pathlib import Path
import math, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if ROOT.name == 'notebooks': ROOT = ROOT.parent
OUT = ROOT / 'experiments/output/gpt3-supplement-2020'
FIG = ROOT / 'assets/experiments/gpt3-supplement-2020'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
results = {'kind':'authored mathematical teaching examples','source_video':'DOG1L9lvsDY'}
print('Output folder:', OUT.relative_to(ROOT))

# %%
parameters = 175_000_000_000
storage = {'parameters':parameters,'turing_nlg_ratio':parameters / 17_000_000_000,
           'fp32_GB':parameters * 4 / 1e9,'fp16_GB':parameters * 2 / 1e9,
           'fp16_GiB':parameters * 2 / 2**30}
results['storage'] = storage
print(json.dumps(storage, indent=2))

# %%
budget = 2048
instruction, query, answer_reserved = 80, 48, 64
remaining = budget - instruction - query - answer_reserved
budgets = [{'demo_tokens':d,'max_K':remaining // d,'used_tokens':instruction + query + answer_reserved + (remaining // d)*d} for d in [64,128]]
results['context_budget'] = {'window':budget,'instruction':instruction,'query':query,'answer_reserved':answer_reserved,'cases':budgets}
print('Available for demonstrations:', remaining)
for row in budgets: print(row)

# %%
candidate_probs = {'A':[0.30], 'B':[0.40,0.90], 'C':[0.30,0.95,0.95]}
likelihood_rows=[]
for name, ps in candidate_probs.items():
    logp=sum(math.log(p) for p in ps)
    likelihood_rows.append({'candidate':name,'tokens':len(ps),'probabilities':ps,'sequence_probability':math.exp(logp),'mean_log_probability':logp/len(ps),'geometric_mean':math.exp(logp/len(ps))})
raw_winner=max(likelihood_rows,key=lambda r:r['sequence_probability'])['candidate']
normalized_winner=max(likelihood_rows,key=lambda r:r['mean_log_probability'])['candidate']
results['likelihood']={'rows':likelihood_rows,'raw_winner':raw_winner,'normalized_winner':normalized_winner}
for r in likelihood_rows: print(r)
print('Product winner:',raw_winner,'; per-token winner:',normalized_winner)

# %%
rule_names=['double','plus_three','square']
rules=[lambda x:2*x,lambda x:x+3,lambda x:x*x]
prior=np.array([1/3,1/3,1/3],dtype=float)
def posterior(demonstrations):
    weights=prior.copy()
    for x,y in demonstrations:
        weights *= np.array([0.9 if f(x)==y else 0.05 for f in rules])
    return weights / weights.sum()
def predict(demonstrations, x):
    post=posterior(demonstrations)
    candidates=sorted(set(f(x) for f in rules))
    masses={y:sum(float(p)*(0.9 if f(x)==y else 0.05) for p,f in zip(post,rules)) for y in candidates}
    total=sum(masses.values())
    probabilities={y:v/total for y,v in masses.items()}
    winner=max(candidates,key=lambda y:probabilities[y])
    return {'x':x,'posterior':post.tolist(),'probabilities':probabilities,'prediction':winner}
contexts={'zero':[],'one':[(2,4)],'two':[(2,4),(3,6)],'changed_second':[(2,4),(3,9)]}
context_results={name:predict(examples,4) for name,examples in contexts.items()}
results['context_rule_inference']={'rules':rule_names,'prior':prior.tolist(),'contexts':contexts,'results':context_results}
for name,r in context_results.items(): print(name, json.dumps(r))
print('Prior after all calls:',prior.tolist())

# %%
def evaluate(K, query_values):
    records=[]
    for task_name,f in zip(rule_names,rules):
        demos=[(x,f(x)) for x in [2,3][:K]]
        for x in query_values:
            item=predict(demos,x)
            records.append({'task':task_name,'K':K,'demonstrations':demos,'query':x,'gold':f(x),'prediction':item['prediction'],'correct':item['prediction']==f(x)})
    return {'accuracy':sum(r['correct'] for r in records)/len(records),'correct':sum(r['correct'] for r in records),'count':len(records),'records':records}
dev={K:evaluate(K,[4,5]) for K in [0,1,2]}
chosen_K=max(dev,key=lambda K:(dev[K]['accuracy'],-K))
test=evaluate(chosen_K,[6,7,8])
results['selection']={'dev':dev,'chosen_K':chosen_K,'test':test}
for K,row in dev.items(): print('dev',K,row['correct'],'/',row['count'],row['accuracy'])
print('chosen K:',chosen_K)
print('test',test['correct'],'/',test['count'],test['accuracy'])
for row in test['records']:print(row)

# %%
tasks=[{'name':'A','correct':90,'total':100},{'name':'B','correct':2,'total':10},{'name':'C','correct':9,'total':10}]
macro=sum(t['correct']/t['total'] for t in tasks)/len(tasks)
micro=sum(t['correct'] for t in tasks)/sum(t['total'] for t in tasks)
results['aggregation']={'tasks':tasks,'macro':macro,'micro':micro}
print('macro:',macro,'; micro:',micro)

# %%
all_correct,all_n,clean_correct,clean_n=50,100,18,40
all_accuracy=all_correct/all_n
clean_accuracy=clean_correct/clean_n
contamination_example={'clean_fraction':clean_n/all_n,'all_accuracy':all_accuracy,'clean_accuracy':clean_accuracy,'percentage_point_change':100*(clean_accuracy-all_accuracy),'relative_percent_change':100*(clean_accuracy/all_accuracy-1),'flagged_accuracy':(all_correct-clean_correct)/(all_n-clean_n)}
results['contamination_example']=contamination_example
print(json.dumps(contamination_example,indent=2))

# %%
grid=np.array([[0,0,1,1],[0,1,2,2],[1,2,3,3]],dtype=int)
sequence=grid.reshape(-1)
index_map=[{'index':i,'row':i//4,'column':i%4,'value':int(sequence[i])} for i in range(len(sequence))]
length_rgb=32*32*3
length_palette=32*32
image_example={'grid':grid.tolist(),'sequence':sequence.tolist(),'index_map':index_map,'known_prefix_length':8,'continuation_positions':[8,9,10,11],'rgb_32_length':length_rgb,'palette_32_length':length_palette,'attention_matrix_element_ratio':(length_rgb/length_palette)**2}
results['image_sequence']=image_example
print('Raster sequence:',sequence.tolist())
print('Prefix:',sequence[:8].tolist(),'remaining positions:',list(range(8,12)))
print('32x32 RGB sequence:',length_rgb,'; palette sequence:',length_palette,'; dense attention matrix ratio:',(length_rgb/length_palette)**2)

# %%
fig,ax=plt.subplots(figsize=(8.4,4.8))
labels=list(context_results)
x=np.arange(len(labels)); width=.24
for j,name in enumerate(rule_names):
    vals=[context_results[k]['posterior'][j] for k in labels]
    bars=ax.bar(x+(j-1)*width,vals,width,label=name)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=3,fontsize=8)
ax.set_xticks(x,labels=['No examples','2 -> 4','2 -> 4; 3 -> 6','2 -> 4; 3 -> 9'])
ax.set_ylim(0,1.08);ax.set_ylabel('Posterior probability');ax.legend(ncol=3,loc='upper left');ax.set_title('Same rules, different context')
fig.tight_layout();fig.savefig(FIG/'context-rule-posterior.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(9.2,5.3),gridspec_kw={'height_ratios':[3,1]})
axes[0].imshow(grid,cmap='Blues',vmin=0,vmax=4)
for r in range(3):
    for c in range(4):axes[0].text(c,r,f'{r*4+c}: value {grid[r,c]}',ha='center',va='center',fontsize=11,color='black')
axes[0].set_xticks(range(4));axes[0].set_yticks(range(3));axes[0].set_xlabel('Column');axes[0].set_ylabel('Row');axes[0].set_title('Raster order: left to right, then the next row')
axes[1].imshow(sequence[None,:],cmap='Blues',vmin=0,vmax=4,aspect='auto')
for i,v in enumerate(sequence):axes[1].text(i,0,str(v),ha='center',va='center')
axes[1].set_xticks(range(12));axes[1].set_yticks([]);axes[1].set_xlabel('Sequence position');axes[1].axvline(7.5,color='crimson',linewidth=2);axes[1].set_title('Known prefix (0-7) | Continue generating (8-11)')
fig.tight_layout();fig.savefig(FIG/'raster-order.png',dpi=160);plt.close(fig)
results['figures']=['assets/experiments/gpt3-supplement-2020/context-rule-posterior.png','assets/experiments/gpt3-supplement-2020/raster-order.png']
(OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved results.json and 2 figures.')
