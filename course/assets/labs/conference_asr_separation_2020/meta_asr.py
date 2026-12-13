"""Enumerated CTC and small, fully displayed MetaASR examples.

All gradients use column vectors. M02/M04 task losses and M03 sample/task
losses are arithmetic means. M03's language heads are supplied local
initializations; the outer update changes only the three encoder values.
"""
from itertools import product
from pathlib import Path
import json
import numpy as np


def a(x): return np.asarray(x, dtype=float)


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x


def collapse(path):
    merged=[x for i,x in enumerate(path) if i==0 or x!=path[i-1]]
    return [x for x in merged if x!=0]


def edit_distance(reference,hypothesis):
    n,m=len(reference),len(hypothesis)
    d=np.zeros((n+1,m+1),dtype=int)
    d[:,0]=np.arange(n+1);d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i,j]=min(d[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]),d[i-1,j]+1,d[i,j-1]+1)
    operations=[];i,j=n,m
    # Equal-cost priority: diagonal match/substitution, deletion, insertion.
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]):
            operations.append({'operation':'match' if reference[i-1]==hypothesis[j-1] else 'substitute',
                               'reference':reference[i-1],'hypothesis':hypothesis[j-1]});i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            operations.append({'operation':'delete','reference':reference[i-1],'hypothesis':''});i-=1
        else:
            operations.append({'operation':'insert','reference':'','hypothesis':hypothesis[j-1]});j-=1
    operations.reverse()
    counts={k:sum(z['operation']==k for z in operations) for k in ['substitute','delete','insert']}
    return {'reference':reference,'hypothesis':hypothesis,'dp':d,'operations':operations,**counts,
            'errors':int(d[n,m]),'reference_characters':n,'cer':float(d[n,m])/n}


def m01(c):
    logits=a(c['logits']);p=np.exp(logits-logits.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    T,V=p.shape;rows=[];mass=0.;occupation=np.zeros_like(p)
    for path in product(range(V),repeat=T):
        factors=[p[t,s] for t,s in enumerate(path)];prob=float(np.prod(factors));out=collapse(path)
        match=out==c['target']
        rows.append({'alignment':list(path),'collapsed':out,'factors':factors,'probability':prob,'matches_target':match})
        if match:
            mass+=prob
            for t,s in enumerate(path): occupation[t,s]+=prob
    posterior=occupation/mass
    for row in rows: row['conditional_probability']=row['probability']/mass if row['matches_target'] else 0.
    edits=[edit_distance(x['reference'],x['hypothesis']) for x in c['cer_cases']]
    errors=sum(x['errors'] for x in edits);characters=sum(x['reference_characters'] for x in edits)
    return {'probabilities':p,'all_alignments':rows,'valid_alignment_count':sum(x['matches_target'] for x in rows),
            'target_probability':mass,'negative_log_likelihood':-np.log(mass),'occupation_joint':occupation,
            'occupation_conditional':posterior,'gradient_logits':p-posterior,
            'greedy_alignment':np.argmax(p,axis=1),'greedy_collapsed':collapse(np.argmax(p,axis=1).tolist()),
            'cer_cases':edits,'corpus_errors':errors,'corpus_reference_characters':characters,
            'corpus_cer':errors/characters,'macro_utterance_cer':float(np.mean([x['cer'] for x in edits])),
            'edit_tie_rule':'diagonal, deletion, insertion'}


def quad(theta,center,hessian):
    theta,center,H=a(theta),a(center),a(hessian);d=theta-center
    return {'difference':d,'loss':.5*d@H@d,'gradient':H@d,'hessian':H}


def quadratic_episode(theta,tasks,alpha):
    theta=a(theta);rows=[]
    for t in tasks:
        tr=quad(theta,t['train_center'],t['train_hessian'])
        adapted=theta-alpha*tr['gradient'];J=np.eye(len(theta))-alpha*tr['hessian']
        query=quad(adapted,t['query_center'],t['query_hessian'])
        rows.append({'name':t['name'],'train':tr,'adapted_theta':adapted,'inner_jacobian':J,'query':query,
                     'maml_gradient':J.T@query['gradient'],'fomaml_gradient':query['gradient'],
                     'multi_gradient':tr['gradient'],'maml_hessian':J.T@query['hessian']@J})
    return {'theta':theta,'tasks':rows,'mean_train_loss':np.mean([r['train']['loss'] for r in rows]),
            'mean_query_loss':np.mean([r['query']['loss'] for r in rows]),
            'maml_gradient':np.mean([r['maml_gradient'] for r in rows],axis=0),
            'fomaml_gradient':np.mean([r['fomaml_gradient'] for r in rows],axis=0),
            'multi_gradient':np.mean([r['multi_gradient'] for r in rows],axis=0)}


def m02(c):
    theta=a(c['theta']);ep=quadratic_episode(theta,c['tasks'],c['inner_lr']);n=len(theta)
    Am=np.zeros((n,n));bm=np.zeros(n);At=np.zeros((n,n));bt=np.zeros(n)
    for t in c['tasks']:
        Ht,Hq=a(t['train_hessian']),a(t['query_hessian']);v,w=a(t['train_center']),a(t['query_center'])
        J=np.eye(n)-c['inner_lr']*Ht
        Am+=J.T@Hq@J;bm+=J.T@Hq@(w-c['inner_lr']*Ht@v)
        At+=Ht;bt+=Ht@v
    k=len(c['tasks']);Am/=k;bm/=k;At/=k;bt/=k
    optm=np.linalg.solve(Am,bm);optt=np.linalg.solve(At,bt)
    updates={}
    for method in ['maml','fomaml','multi']:
        nxt=theta-c['outer_lr']*ep[method+'_gradient']
        updates[method]={'gradient':ep[method+'_gradient'],'updated_theta':nxt,
                         'after':quadratic_episode(nxt,c['tasks'],c['inner_lr'])}
    return {'episode':ep,'updates':updates,'maml_normal_matrix':Am,'maml_normal_rhs':bm,
            'multi_normal_matrix':At,'multi_normal_rhs':bt,'maml_optimum':optm,'multi_optimum':optt,
            'at_maml_optimum':quadratic_episode(optm,c['tasks'],c['inner_lr']),
            'at_multi_optimum':quadratic_episode(optt,c['tasks'],c['inner_lr'])}


def binary_head_dataset(parameters,data):
    """v=[u0,u1,b,a,c]; h=tanh(x.u+b), z=a*h+c; mean BCE."""
    v=a(parameters);u,b,scale,bias=v[:2],v[2],v[3],v[4];rows=[]
    for x,y in zip(data['x'],data['y']):
        x=a(x);r=x@u+b;h=np.tanh(r);s=1-h*h;z=scale*h+bias;p=1/(1+np.exp(-z))
        q=np.r_[x,1.];dz=np.r_[scale*s*q,h,1.]
        Hz=np.zeros((5,5));Hz[:3,:3]=scale*(-2*h*s)*np.outer(q,q)
        Hz[:3,3]=s*q;Hz[3,:3]=s*q
        gz=p-y;g=gz*dz;H=p*(1-p)*np.outer(dz,dz)+gz*Hz
        rows.append({'x':x,'y':y,'encoder_preactivation':r,'hidden':h,'hidden_derivative':s,
                     'logit':z,'probability':p,'loss':np.logaddexp(0,z)-y*z,'gradient_logit':gz,
                     'logit_jacobian':dz,'logit_hessian':Hz,'gradient_parameters':g,'hessian_parameters':H})
    return {'parameters':v,'samples':rows,'loss':np.mean([r['loss'] for r in rows]),
            'gradient':np.mean([r['gradient_parameters'] for r in rows],axis=0),
            'hessian':np.mean([r['hessian_parameters'] for r in rows],axis=0)}


def neural_episode(encoder,tasks,alpha):
    rows=[]
    for task in tasks:
        parameters=np.r_[a(encoder),a(task['head'])]
        support=binary_head_dataset(parameters,task['support'])
        adapted=parameters-alpha*support['gradient'];J=np.eye(5)-alpha*support['hessian']
        query=binary_head_dataset(adapted,task['query'])
        grad=J.T@query['gradient'];via_encoder=J[:3,:3].T@query['gradient'][:3]
        via_head=J[3:,:3].T@query['gradient'][3:]
        rows.append({'name':task['name'],'initial_parameters':parameters,'support':support,
                     'adapted_parameters':adapted,'inner_jacobian':J,'query':query,
                     'maml_full_initial_gradient':grad,'maml_encoder_via_encoder':via_encoder,
                     'maml_encoder_via_head':via_head,'maml_encoder_gradient':grad[:3],
                     'fomaml_encoder_gradient':query['gradient'][:3]})
    return {'encoder':a(encoder),'tasks':rows,'mean_query_loss':np.mean([r['query']['loss'] for r in rows]),
            'maml_encoder_gradient':np.mean([r['maml_encoder_gradient'] for r in rows],axis=0),
            'fomaml_encoder_gradient':np.mean([r['fomaml_encoder_gradient'] for r in rows],axis=0)}


def m03(c):
    ep=neural_episode(c['encoder'],c['tasks'],c['inner_lr']);updates={}
    for method in ['maml','fomaml']:
        grad=ep[method+'_encoder_gradient'];updated=a(c['encoder'])-c['outer_lr']*grad
        # A fresh local adaptation starts from each input head and the new encoder.
        updates[method]={'gradient_encoder':grad,'updated_encoder':updated,
                         'heads_after_outer':[a(t['head']) for t in c['tasks']],
                         'after':neural_episode(updated,c['tasks'],c['inner_lr'])}
    return {'parameter_order':['u0','u1','b','a','c'],'episode':ep,'outer_updates':updates,
            'head_rule':'Each local adaptation starts at its supplied head; outer step changes encoder only.'}


def target_adapt(theta,c):
    theta=a(theta).copy();rows=[]
    for step in range(c['adapt_steps']+1):
        val=quad(theta,c['center'],c['hessian'])
        rows.append({'step':step,'theta':theta.copy(),**val})
        if step<c['adapt_steps']: theta=theta-c['learning_rate']*val['gradient']
    return {'trajectory':rows,'final_theta':theta,'final_loss':rows[-1]['loss']}


def m04(c):
    out={}
    for method in ['maml','fomaml','multi']:
        theta=a(c['theta']).copy();records=[]
        for step in range(c['pretrain_steps']+1):
            ep=quadratic_episode(theta,c['tasks'],c['inner_lr']);adapt=target_adapt(theta,c['target'])
            grad=ep[method+'_gradient'];after=theta-c['outer_lr']*grad if step<c['pretrain_steps'] else theta.copy()
            records.append({'checkpoint':step,'episode':ep,'target_adaptation':adapt,
                            'gradient_used':grad,'update_applied':step<c['pretrain_steps'],'theta_after':after})
            theta=after
        out[method]={'checkpoints':records,'final_theta':theta,'final_target_loss':records[-1]['target_adaptation']['final_loss'],
                     'final_source_train_loss':records[-1]['episode']['mean_train_loss']}
    return {'methods':out,'total_outer_updates':3*c['pretrain_steps'],
            'target_points_per_method':c['pretrain_steps']+1,
            'lowest_final_target_method':min(out,key=lambda m:(round(float(out[m]['final_target_loss']),12),m))}


def m05(c):
    errors=a(c['dev_errors']);N=a(c['reference_characters']);rates=errors/N
    testerrors=a(c['test_errors']);testN=a(c['test_reference_characters']);testrates=testerrors/testN
    heldout=[]
    for target,lang in enumerate(c['languages']):
        validators=[i for i in range(len(N)) if i!=target]
        macro=np.mean(rates[:,validators],axis=1);micro=errors[:,validators].sum(axis=1)/N[validators].sum()
        aggregates={'macro_cer':macro,'micro_cer':micro};chosen=min(range(len(macro)),key=lambda i:(round(float(aggregates[c['selection']][i]),12),i))
        individual=min(range(len(macro)),key=lambda i:(round(float(rates[i,target]),12),i))
        heldout.append({'target':lang,'validator_languages':[c['languages'][i] for i in validators],
                        'validation_macro_cer':macro,'validation_micro_cer':micro,'chosen_index':chosen,
                        'chosen_checkpoint':c['checkpoints'][chosen],'selected_test_errors':int(testerrors[chosen,target]),
                        'test_reference_characters':int(testN[target]),'selected_test_cer':testrates[chosen,target],
                        'target_own_dev_best_index_for_comparison':individual,
                        'target_own_dev_best_checkpoint_for_comparison':c['checkpoints'][individual]})
    sumerrors=sum(r['selected_test_errors'] for r in heldout);sumN=int(testN.sum())
    return {'dev_cer_matrix':rates,'test_cer_matrix':testrates,'heldout_targets':heldout,
            'selected_test_total_errors':sumerrors,'selected_test_total_characters':sumN,'pooled_test_cer':sumerrors/sumN,
            'macro_test_cer':np.mean([r['selected_test_cer'] for r in heldout]),'selection':c['selection'],
            'adapt_epochs':c['adapt_epochs']}


def m06(c):
    out={}
    for name,t in c['tables'].items():
        multi,meta,random=a(t['multi']),a(t['meta']),a(t['random']);ref=multi if c['reference']=='multi' else np.broadcast_to(random,multi.shape)
        rows=[]
        for k,g in enumerate(t['source_groups']):
            for j,lang in enumerate(t['targets']):
                diff=ref[k,j]-meta[k,j]
                rows.append({'source_group':g,'target':lang,'random':random[j],'multi':multi[k,j],'meta':meta[k,j],
                             'reference':ref[k,j],'reduction_percentage_points':diff,'relative_reduction_percent':100*diff/ref[k,j],
                             'meta_better_than_multi':bool(meta[k,j]<multi[k,j]),
                             'meta_better_than_random':bool(meta[k,j]<random[j]),
                             'multi_better_than_random':bool(multi[k,j]<random[j])})
        pertarget=[]
        for j,lang in enumerate(t['targets']):
            pertarget.append({'target':lang,'multi_mean':multi[:,j].mean(),'meta_mean':meta[:,j].mean(),
                              'multi_population_std':multi[:,j].std(ddof=0),'meta_population_std':meta[:,j].std(ddof=0)})
        out[name]={'comparisons':rows,'target_statistics':pertarget,
                   'meta_wins_multi':sum(r['meta_better_than_multi'] for r in rows),
                   'meta_wins_random':sum(r['meta_better_than_random'] for r in rows),
                   'multi_wins_random':sum(r['multi_better_than_random'] for r in rows),
                   'focus_rows':[r for r in rows if r['target']==c['focus_target']]}
    return {'reference':c['reference'],'focus_target':c['focus_target'],'tables':out,
            'original_cer_count':sum(len(t['random'])+sum(len(z) for z in t['multi'])+sum(len(z) for z in t['meta']) for t in c['tables'].values())}


def calculate(config):
    return plain({key:fn(config[key]) for key,fn in [('M01',m01),('M02',m02),('M03',m03),('M04',m04),('M05',m05),('M06',m06)]})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['default','custom'],default='default')
    args=parser.parse_args();base=Path(__file__).resolve().parent/'meta_asr'
    cfg=json.loads((base/f'inputs-{args.mode}.json').read_text(encoding='utf-8'))
    result=calculate(cfg);out=base/f'results-{args.mode}.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'mode':args.mode,'groups':list(result),'path':str(out),'outer_updates_M04':result['M04']['total_outer_updates']},ensure_ascii=False))
