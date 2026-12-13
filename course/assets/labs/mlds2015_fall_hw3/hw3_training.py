"""Small, fully saved training study for the Fall 2015 HW3 lesson."""
from pathlib import Path
from itertools import product
import argparse,json,time
import numpy as np
from scipy.special import logsumexp
import hw3_core as core
LAB=Path(__file__).resolve().parent
def write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(core.jsonable(obj),ensure_ascii=False,indent=2),encoding='utf-8')
def default_config():
    return dict(classes=['aa','b','sil'],hmm_smoothing=1.,ssvm_c=[.1,.7,2.],
        crf_l2=[0.,.05,.2],crf_steps=200,crf_learning_rate=.15,checkpoint_every=10,
        posterior_temperature=1.,loss_scale=1.,selection=['validation_mean_distance','validation_mean_sequence_nll','checkpoint_step','listed_model_order'],
        origin='本講義明列的三音素posteriorgram教學語料；train/validation/test各自列出完整frame與gold。',
        feature_order='3 by 3 unary blocks then3 by3 previous/current transition counts',
        tie_rule='lexicographic complete path among scores within1e-12')
def default_data():
    def row(uid,y,q):return dict(id=uid,y=y,posterior=q)
    return dict(origin='Explicit teaching data, authored for this lesson.',splits=dict(
        train=[
            row('train_u01',[2,0,0,2],[[.05,.05,.9],[.65,.25,.1],[.45,.45,.1],[.1,.1,.8]]),
            row('train_u02',[2,1,1,2],[[.1,.05,.85],[.3,.6,.1],[.45,.45,.1],[.05,.15,.8]]),
            row('train_u03',[0,0,1,1],[[.7,.2,.1],[.45,.45,.1],[.25,.65,.1],[.4,.5,.1]]),
            row('train_u04',[1,1,0,0],[[.2,.7,.1],[.45,.45,.1],[.65,.25,.1],[.5,.4,.1]]),
            row('train_u05',[2,0,1,2],[[.1,.1,.8],[.6,.3,.1],[.3,.6,.1],[.1,.1,.8]]),
            row('train_u06',[2,1,0,2],[[.1,.1,.8],[.3,.6,.1],[.6,.3,.1],[.1,.1,.8]])],
        validation=[
            row('valid_u01',[2,0,0,2],[[.08,.07,.85],[.6,.3,.1],[.48,.42,.1],[.08,.12,.8]]),
            row('valid_u02',[2,1,1,2],[[.07,.08,.85],[.3,.6,.1],[.42,.48,.1],[.12,.08,.8]]),
            row('valid_u03',[0,0,1,1],[[.65,.25,.1],[.45,.45,.1],[.3,.6,.1],[.44,.46,.1]])],
        test=[
            row('test_u01',[2,0,0,0,2],[[.1,.1,.8],[.6,.3,.1],[.45,.45,.1],[.45,.45,.1],[.1,.1,.8]]),
            row('test_u02',[2,1,1,2],[[.1,.1,.8],[.35,.55,.1],[.45,.45,.1],[.1,.1,.8]]),
            row('test_u03',[0,1,1,0,2],[[.6,.3,.1],[.35,.55,.1],[.45,.45,.1],[.6,.3,.1],[.1,.1,.8]])]))
def prepare(raw,cfg):
    out={}
    for split,rows in raw['splits'].items():
        seq=[]
        for r in rows:
            q=np.array(r['posterior'],float);q=q**(1/cfg['posterior_temperature']);q/=q.sum(1,keepdims=True)
            seq.append(dict(id=r['id'],X=q,y=np.array(r['y'],int)))
        out[split]=seq
    return out
def caches(examples,K):
    ans=[]
    for e in examples:
        paths,phi=core.candidate_features(e['X'],K);gold=core.joint_feature(e['X'],e['y'],K)
        ans.append(dict(id=e['id'],paths=paths,features=phi,gold_feature=gold))
    return ans
def crf_state(cache,w,l2):
    expected=[];probs=[];nll=[];logz=[]
    for e in cache:
        scores=e['features']@w;z=logsumexp(scores);p=np.exp(scores-z)
        probs.append(p);expected.append(p@e['features']);nll.append(z-e['gold_feature']@w);logz.append(z)
    empirical=np.array([e['gold_feature'] for e in cache]);expected=np.array(expected)
    g=(expected-empirical).mean(0);loss=float(np.mean(nll));reg=.5*l2*float(w@w)
    return dict(mean_nll=loss,regularizer=reg,objective=loss+reg,data_gradient=g,gradient=g+l2*w,
        expected_features=expected,empirical_features=empirical,probabilities=np.array(probs),
        per_sequence_nll=np.array(nll),logZ=np.array(logz))
def evaluate(examples,cfg,model):
    K=len(cfg['classes']);map39,chars,_=core.load_maps(LAB/'maps');rows=[];refs=[];preds=[];wrong=frames=0;nll=[]
    for e in examples:
        if model['kind']=='hmm':
            unary=np.log(e['X'])-np.log(np.array(model['prior']))[None,:]
            trans=np.log(np.array(model['transition']));start=np.log(np.array(model['pi']))
        else:unary,trans=core.chain_terms(e['X'],model['w'],K);start=np.zeros(K)
        enum=core.enumerate_chain(unary,trans,start);dec=core.viterbi(unary,trans,start);fb=core.forward_backward(unary,trans,start)
        y=np.array(dec['path']);gold=np.array(e['y'])
        pg=core.phone_pipeline([cfg['classes'][k] for k in gold],map39,chars)
        pp=core.phone_pipeline([cfg['classes'][k] for k in y],map39,chars)
        ed=core.edit_distance(pg['trimmed39'],pp['trimmed39']);refs.append(pg['trimmed39']);preds.append(pp['trimmed39'])
        gs=float(start[gold[0]]+sum(unary[t,k] for t,k in enumerate(gold))+sum(trans[a,b] for a,b in zip(gold[:-1],gold[1:])))
        sample_nll=float(fb['logZ']-gs);nll.append(sample_nll);wrong+=int(np.sum(y!=gold));frames+=len(y)
        rows.append(dict(id=e['id'],posterior=e['X'],gold=gold,prediction=y,frame_errors=int(np.sum(y!=gold)),
            gold_pipeline=pg,prediction_pipeline=pp,edit=ed,mean_distance=ed['distance'],
            gold_score=gs,nll=sample_nll,decode=dec,forward_backward=fb,enumeration=enum))
    metrics=core.evaluation_metrics(refs,preds);metrics.pop('rows')
    metrics.update(frames=frames,frame_errors=wrong,frame_accuracy=1-wrong/frames,
                   mean_sequence_nll=float(np.mean(nll)),exact_sequences=sum(r['edit']['distance']==0 for r in rows))
    return dict(metrics=metrics,utterances=rows)
def criterion(ev,step):return (ev['mean_distance'],ev['mean_sequence_nll'],step)
def save_stage(directory,stage,model,corpora,cfg):
    write(directory/(stage+'-model.json'),model);evaluations={}
    for split,examples in corpora.items():
        ev=evaluate(examples,cfg,model);write(directory/'evaluations'/(stage+'-'+split+'.json'),ev);evaluations[split]=ev['metrics']
        sub='id,phone_sequence\n'+''.join(r['id']+','+r['prediction_pipeline']['submission']+'\n' for r in ev['utterances'])
        (directory/'evaluations'/(stage+'-'+split+'.csv')).write_text(sub,encoding='utf-8')
    return evaluations
def run_training(output,config=None,data=None):
    t0=time.perf_counter();cfg=default_config();cfg.update(config or {})
    raw=default_data() if data is None else data;out=Path(output);out.mkdir(parents=True,exist_ok=True)
    write(out/'config.json',cfg);write(out/'data.json',raw);corpora=prepare(raw,cfg);K=len(cfg['classes']);D=corpora['train'][0]['X'].shape[1]
    ca={s:caches(rows,K) for s,rows in corpora.items()};write(out/'candidate-features.json',ca)
    write(out/'effective-data.json',corpora);models=[]
    # Count boundaries once per utterance. Posterior correction uses the saved state prior.
    h=core.hmm_counts([np.argmax(e['X'],axis=1) for e in corpora['train']],[e['y'] for e in corpora['train']],K,K,cfg['hmm_smoothing'])
    hm=dict(kind='hmm',pi=h['pi'],transition=h['transition'],prior=h['prior'])
    hd=out/'hmm';hd.mkdir(exist_ok=True);write(hd/'counts.json',h)
    hev=save_stage(hd,'estimated',hm,corpora,cfg)
    models.append(dict(name='hmm',kind='hmm',steps=0,selected_step=0,stages=dict(estimated=hev),selection='One count estimate with the configured additive smoothing.'))
    # Every wrong path is retained in each exact n-slack problem.
    constraints,P=core.ssvm_constraints(corpora['train'],K,cfg['loss_scale'])
    write(out/'ssvm-constraints.json',constraints)
    for c in cfg['ssvm_c']:
        name='ssvm-c'+format(c,'g').replace('.','p');md=out/name;md.mkdir(exist_ok=True)
        qp=core.solve_ssvm_qp(constraints,P,len(corpora['train']),c)
        if max(abs(qp['gap']),float(np.max(np.abs(qp['stationarity']))),float(np.max(np.abs(qp['complementarity']))))>1e-7 or np.min(qp['margins'])<-1e-7:raise AssertionError('QP failed '+name)
        write(md/'qp.json',qp);np.savez_compressed(md/'parameters.npz',w=qp['w'],slack=qp['slack'],alpha=qp['alpha'])
        model=dict(kind='ssvm',w=qp['w'],c=c,C_API=c*len(corpora['train']))
        ev=save_stage(md,'optimal',model,corpora,cfg)
        models.append(dict(name=name,kind='ssvm',c=c,C_API=c*len(corpora['train']),steps=1,selected_step=1,stages=dict(optimal=ev),
                           primal=qp['primal'],dual=qp['dual'],gap=qp['gap'],constraints=len(constraints)))
        print(name,'QP',qp['primal'],'VALID',ev['validation']['mean_distance'],flush=True)
    # Each update saves all parameters, expectations, gold statistics, probabilities, and gradients.
    for l2 in cfg['crf_l2']:
        name='crf-l2-'+format(l2,'g').replace('.','p');md=out/name;md.mkdir(exist_ok=True);w=np.zeros(P)
        trace={k:[] for k in ['step','before','after','mean_nll','regularizer','objective','gradient','data_gradient','expected_features','probabilities','per_sequence_nll','logZ']}
        hist=[];ckpt=[];bestw=w.copy();beststep=0;bestcriterion=None
        for step in range(cfg['crf_steps']+1):
            if step%cfg['checkpoint_every']==0 or step==cfg['crf_steps']:
                model=dict(kind='crf',w=w,l2=l2,step=step);train_ev=evaluate(corpora['train'],cfg,model)['metrics'];val_ev=evaluate(corpora['validation'],cfg,model)['metrics']
                ckpt.append(w.copy());crit=criterion(val_ev,step)
                if bestcriterion is None or crit<bestcriterion:bestcriterion=crit;bestw=w.copy();beststep=step
                hist.append(dict(step=step,train=train_ev,validation=val_ev,best_step_so_far=beststep))
            if step==cfg['crf_steps']:break
            q=crf_state(ca['train'],w,l2);after=w-cfg['crf_learning_rate']*q['gradient']
            trace['step'].append(step+1);trace['before'].append(w.copy());trace['after'].append(after.copy())
            for key in trace:
                if key not in ['step','before','after']:trace[key].append(q[key])
            if step==0:write(md/'first-update.json',dict(before=w,after=after,learning_rate=cfg['crf_learning_rate'],**q))
            w=after
        np.savez_compressed(md/'trace.npz',**{k:np.array(v) for k,v in trace.items()})
        np.savez_compressed(md/'checkpoints.npz',steps=np.array([r['step'] for r in hist]),weights=np.array(ckpt))
        write(md/'history.json',hist);stage={}
        for label,params,step in [('initial',np.zeros(P),0),('best',bestw,beststep),('last',w,cfg['crf_steps'])]:
            stage[label]=save_stage(md,label,dict(kind='crf',w=params,l2=l2,step=step),corpora,cfg)
        models.append(dict(name=name,kind='crf',l2=l2,steps=cfg['crf_steps'],selected_step=beststep,stages=stage,checkpoints=len(hist)))
        print(name,'BEST',beststep,'VALID',stage['best']['validation']['mean_distance'],flush=True)
    selected=[]
    for kind,label in [('hmm','estimated'),('ssvm','optimal'),('crf','best')]:
        rows=[m for m in models if m['kind']==kind]
        m=min(rows,key=lambda z:criterion(z['stages'][label]['validation'],z['selected_step']))
        selected.append(dict(kind=kind,name=m['name'],stage=label,selected_step=m['selected_step'],validation=m['stages'][label]['validation'],test=m['stages'][label]['test']))
    result=dict(status='completed',config=cfg,data=dict(splits={s:dict(utterances=len(v),frames=sum(len(e['y']) for e in v)) for s,v in corpora.items()},
                classes=cfg['classes'],features=D,parameters=P,origin=cfg['origin']),models=models,selected_models=selected,
                full_constraints=len(constraints),total_gradient_updates=len(cfg['crf_l2'])*cfg['crf_steps'],elapsed_seconds=time.perf_counter()-t0)
    write(out/'results.json',result);print('COMPLETE',json.dumps(core.jsonable(result),ensure_ascii=False),flush=True);return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=LAB/'training');ap.add_argument('--config',type=Path);ap.add_argument('--data',type=Path);a=ap.parse_args()
    run_training(a.output,json.loads(a.config.read_text(encoding='utf-8')) if a.config else None,json.loads(a.data.read_text(encoding='utf-8')) if a.data else None)
