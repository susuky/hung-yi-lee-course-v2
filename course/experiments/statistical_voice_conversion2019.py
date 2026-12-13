"""Statistical VC 2019: real 20-pair GMM/MLPG experiment on the author subset.

Run with .qa/statvc-env/Scripts/python.exe experiments/statistical_voice_conversion2019.py
The feature stage is experiments/statistical_voice_conversion2019_features.py.
The public original IS19 notebooks and Sprocket source remain in sources/repos/.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_banded
from scipy.io import wavfile
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from fastdtw import fastdtw
from statistical_voice_conversion2019_dsp import (
    delta_sprocket,world_synthesis,mlsa,mc2energy)

OUT=Path(__file__).resolve().parent/'output/statistical-voice-conversion-2019'
ASSETS=Path(__file__).resolve().parents[1]/'assets/audio/statistical-voice-conversion-2019'
SEED=20261114
TRAIN=[str(i) for i in range(10001,10021)]
TEST=[str(i) for i in range(30001,30006)]

def json_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def load_feature(speaker,uid):
    with np.load(OUT/'features'/f'{speaker}-{uid}.npz') as z:
        return {k:z[k] for k in z.files}

def log_source(model,x):
    lp=[]
    for k in range(len(model['weights'])):
        dx=x-model['mx'][k]; v=model['vx'][k]
        lp.append(np.log(model['weights'][k])-.5*np.sum(
            np.log(2*np.pi*v)+dx*dx/v,axis=1))
    return np.stack(lp,axis=1)

def log_joint(model,x,y):
    lp=[]
    for k in range(len(model['weights'])):
        dx=x-model['mx'][k];dy=y-model['my'][k]
        vx=model['vx'][k];vy=model['vy'][k];c=model['cxy'][k]
        det=vx*vy-c*c
        lp.append(np.log(model['weights'][k])-.5*np.sum(
            2*np.log(2*np.pi)+np.log(det)+
            (vy*dx*dx+vx*dy*dy-2*c*dx*dy)/det,axis=1))
    return np.stack(lp,axis=1)

def mstep(x,y,resp,floor=1e-6):
    nk=resp.sum(axis=0)+10*np.finfo(resp.dtype).eps
    mx=resp.T@x/nk[:,None];my=resp.T@y/nk[:,None]
    # Same diagonal/cross-diagonal moment equations and floor placement as
    # sprocket IS19 BlockDiagonalGaussianMixture._calculate_diag_covariances.
    ex=resp.T@x/nk[:,None];ey=resp.T@y/nk[:,None]
    vx=resp.T@(x*x)/nk[:,None]-2*mx*ex+mx*mx+floor
    vy=resp.T@(y*y)/nk[:,None]-2*my*ey+my*my+floor
    c=resp.T@(x*y)/nk[:,None]-my*ex-mx*ey+mx*my+floor
    return dict(weights=nk/len(x),mx=mx,my=my,vx=vx,vy=vy,cxy=c)

def fit_block_gmm(joint,components=16,updates=100,seed=SEED):
    n=joint.shape[1]//2;x,y=joint[:,:n],joint[:,n:]
    # Original IS19 first initializes a full-covariance sklearn GMM. Its first
    # E-step is full; subsequent M-steps enforce cross-diagonal 2x2 blocks.
    init=GaussianMixture(n_components=components,covariance_type='full',
                         reg_covar=1e-6,max_iter=updates)
    init._initialize_parameters(joint,np.random.RandomState(seed))
    ll,lr=init._e_step(joint)
    history=[{'update':0,'mean_log_likelihood':float(ll),
              'covariance':'full initialization'}]
    first_resp=np.exp(lr)
    model=mstep(x,y,first_resp)
    for u in range(1,updates):
        lp=log_joint(model,x,y);total=logsumexp(lp,axis=1)
        history.append({'update':u,'mean_log_likelihood':float(total.mean()),
                        'covariance':'cross-diagonal blocks'})
        model=mstep(x,y,np.exp(lp-total[:,None]))
    final=logsumexp(log_joint(model,x,y),axis=1).mean()
    history.append({'update':updates,'mean_log_likelihood':float(final),
                    'covariance':'cross-diagonal blocks'})
    return model,history,first_resp

def source_posterior(model,x):
    lp=log_source(model,x)
    return np.exp(lp-logsumexp(lp,axis=1)[:,None])

def conditional(model,x,difference=False):
    resp=source_posterior(model,x)
    e=model['my'][None,:,:]+model['cxy'][None,:,:]/model['vx'][None,:,:]*(
        x[:,None,:]-model['mx'][None,:,:])
    v=model['vy']-model['cxy']**2/model['vx']
    if difference:e=e-x[:,None,:]
    return resp,e,v

def mlpg(mean,var):
    """Solve the original IS19 W normal equations, each feature separately.

    At t=0 original construct_static_and_delta_matrix uses delta=y[0].
    At t>=1 it uses delta=y[t]-y[t-1]. This boundary differs from delta()
    used to extract training features; retained here and exposed in mechanisms.
    """
    T,twod=mean.shape;D=twod//2
    ps=1/var[:,:D];pd=1/var[:,D:]
    ms=mean[:,:D];md=mean[:,D:]
    diag=ps+pd;diag[:-1]+=pd[1:]
    rhs=ps*ms+pd*md;rhs[:-1]-=pd[1:]*md[1:]
    result=np.empty((T,D))
    for d in range(D):
        ab=np.zeros((3,T));ab[1]=diag[:,d]
        ab[0,1:]=-pd[1:,d];ab[2,:-1]=-pd[1:,d]
        result[:,d]=solve_banded((1,1),ab,rhs[:,d])
    return result

def convert(model,mcep,kind='mlpg',difference=False,diagnostics=False):
    x=delta_sprocket(mcep[:,1:])
    resp,e,v=conditional(model,x,difference)
    k=resp.argmax(axis=1)
    mean=e[np.arange(len(x)),k];var=v[k]
    if kind=='mmse':pred=np.sum(resp[:,:,None]*e[:,:,:mcep.shape[1]-1],axis=1)
    else:pred=mlpg(mean,var)
    if diagnostics:return pred,dict(posterior=resp,component=k,conditional_mean=mean,
                                   conditional_var=var,source_sd=x)
    return pred

def keep(feature,values=None):
    v=feature['mcep'][:,1:] if values is None else values
    return delta_sprocket(v)[feature['npow']>-15]

def align(x,y):
    # IS19 uses fastdtw default radius=1; Euclidean and MCD differ by a
    # positive constant and therefore choose the same path.
    _,path=fastdtw(x,y,dist=lambda a,b:float(np.linalg.norm(a-b)))
    return np.asarray(path,dtype=np.int64)

def mcd(x,y):
    return float(10/np.log(10)*np.sqrt(2)*np.linalg.norm(x-y,axis=1).mean())

def joint_data(source,target,previous=None):
    parts=[];paths={};stats=[]
    for uid,s,t in zip(TRAIN,source,target):
        xs=keep(s);yt=keep(t)
        if previous is None:xc=xs
        else:xc=keep(s,convert(previous,s['mcep']))
        path=align(xc,yt);parts.append(np.c_[xs[path[:,0]],yt[path[:,1]]])
        paths[uid]=path
        stats.append({'id':uid,'source_active_frames':len(xs),'target_active_frames':len(yt),
                      'aligned_pairs':len(path),'alignment_mcd_static_delta':mcd(xc[path[:,0]],yt[path[:,1]])})
    return np.concatenate(parts),paths,stats

def gv_statistics(sequences):
    return np.var(np.stack([np.var(x,axis=0) for x in sequences]),axis=0),np.mean(
        np.stack([np.var(x,axis=0) for x in sequences]),axis=0)

def gv_filter(pred,target_var,converted_var,alpha=1.):
    mean=pred.mean(axis=0)
    adjusted=(pred-mean)*np.sqrt(target_var/converted_var)+mean
    return alpha*adjusted+(1-alpha)*pred

def f0_statistics(features):
    f=np.concatenate([np.log(x['f0'][x['f0']>0]) for x in features])
    return np.array([f.mean(),f.std()])

def convert_f0(f,src,tgt):
    result=np.zeros_like(f);valid=f>0
    result[valid]=np.exp((np.log(f[valid])-src[0])*tgt[1]/src[1]+tgt[0])
    return result

def save_model(path,model):
    np.savez_compressed(path,**model)

def evaluate(model,source_train,target_train,audio=True):
    _,tgv=gv_statistics([x['mcep'][:,1:] for x in target_train])
    preds=[convert(model,s['mcep']) for s in source_train]
    diffs=[s['mcep'][:,1:]+convert(model,s['mcep'],difference=True) for s in source_train]
    _,cgv=gv_statistics(preds);_,dgv=gv_statistics(diffs)
    srcf=f0_statistics(source_train);tgtf=f0_statistics(target_train)
    stats=dict(target_gv=tgv,converted_gv=cgv,diff_converted_gv=dgv,
               source_f0_stats=srcf,target_f0_stats=tgtf)
    np.savez_compressed(OUT/'statistics.npz',**stats)
    rows=[];audio_records=[]
    pred_dir=OUT/'predictions';pred_dir.mkdir(exist_ok=True)
    for uid in TEST:
        s=load_feature('VCC2SM1',uid);t=load_feature('VCC2TF1',uid)
        ml,diag=convert(model,s['mcep'],diagnostics=True)
        mm=convert(model,s['mcep'],kind='mmse')
        gv=gv_filter(ml,tgv,cgv)
        differential=convert(model,s['mcep'],difference=True)
        diffgv=gv_filter(s['mcep'][:,1:]+differential,tgv,dgv)-s['mcep'][:,1:]
        cvf=convert_f0(s['f0'],srcf,tgtf)
        variants={'source':s['mcep'][:,1:],'mmse':mm,'mlpg':ml,
                  'mlpg_gv':gv,'diff_mlpg_gv':s['mcep'][:,1:]+diffgv}
        fixed=align(s['mcep'][s['npow']>-15,1:],t['mcep'][t['npow']>-15,1:])
        row={'id':uid,'source_seconds':len(s['pcm'])/22050,'target_seconds':len(t['pcm'])/22050}
        for name,p in variants.items():
            active=p[s['npow']>-15];target=t['mcep'][t['npow']>-15,1:]
            path=align(active,target)
            row[name]={'mcd_own_dtw':mcd(active[path[:,0]],target[path[:,1]]),
                       'mcd_fixed_source_dtw':mcd(active[fixed[:,0]],target[fixed[:,1]]),
                       'mean_gv_ratio':float(np.mean(np.var(p,axis=0)/tgv)),
                       'frames':len(p)}
        np.savez_compressed(pred_dir/(uid+'.npz'),**variants,converted_f0=cvf,
                            differential=differential,diffgv=diffgv,**diag)
        rows.append(row)
        if audio:
            waves={'source':s['pcm'].astype(float),'target':t['pcm'].astype(float),
                   'world_analysis_synthesis':world_synthesis(s['f0'],s['mcep'],s['ap'])}
            for name,p in [('mmse',mm),('mlpg',ml),('mlpg_gv',gv)]:
                waves[name]=world_synthesis(cvf,np.c_[s['mcep'][:,0],p],s['ap'],reference_mc=s['mcep'])
            diffmc=np.c_[np.zeros(len(diffgv)),diffgv]
            # Same power correction as IS19 Synthesizer.synthesis_diff.
            diffmc[:,0]+=.5*np.log(mc2energy(s['mcep'])/mc2energy(s['mcep']+diffmc))
            waves['diff_spectral_only']=mlsa(s['filtered_waveform'],diffmc)
            shared_scale=min(1.,30000/max(float(np.max(np.abs(w))) for w in waves.values()))
            for name,w in waves.items():
                dest=ASSETS/(uid+'-'+name+'.wav')
                dest.parent.mkdir(parents=True,exist_ok=True)
                wavfile.write(dest,22050,np.rint(w*shared_scale).astype(np.int16))
                audio_records.append({'id':uid,'variant':name,'path':dest.relative_to(ASSETS.parents[2]).as_posix(),
                    'samples':len(w),'seconds':len(w)/22050,'sample_rate':22050,'shared_scale':shared_scale,
                    'origin':'author-provided VCC2018 recording' if name in ['source','target'] else 'generated by this experiment',
                    'f0_condition':'source F0 retained' if name=='diff_spectral_only' else 'log-F0 mean/std mapped' if name in ['mmse','mlpg','mlpg_gv'] else 'original',
                    'listening_status':'not yet listened'})
    result={'dataset':'original tutorial VCC2018 20 parallel train / 5 parallel eval',
            'rows':rows,'mean_metrics':{name:{key:float(np.mean([r[name][key] for r in rows]))
                   for key in ['mcd_own_dtw','mcd_fixed_source_dtw','mean_gv_ratio']} for name in variants},
            'f0_source_log_mean_std':srcf.tolist(),'f0_target_log_mean_std':tgtf.tolist(),
            'f0_ratio_for_wsola':float(np.round(np.exp(tgtf[0]-srcf[0]),2)),
            'audio':audio_records,'parameter_count':len(model['weights'])*(5*model['mx'].shape[1])+len(model['weights'])-1}
    json_write(OUT/'results.json',result)
    return result

def run(updates=100,audio=True):
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    source=[load_feature('VCC2SM1',uid) for uid in TRAIN]
    target=[load_feature('VCC2TF1',uid) for uid in TRAIN]
    history=[];previous=None
    with threadpool_limits(limits=2):
        for iteration in range(2):
            joint,paths,distances=joint_data(source,target,previous)
            np.savez_compressed(OUT/f'alignment-{iteration+1}.npz',joint=joint,**paths)
            model,trace,first_resp=fit_block_gmm(joint,updates=updates,seed=SEED+iteration)
            save_model(OUT/f'gmm-{iteration+1}.npz',model)
            np.savez_compressed(OUT/f'em-initial-responsibilities-{iteration+1}.npz',responsibilities=first_resp)
            history.append({'alignment_round':iteration+1,'pairs':len(joint),
                            'distances':distances,'em':trace})
            print('alignment',iteration+1,'pairs',len(joint),'finalLL',trace[-1]['mean_log_likelihood'],flush=True)
            previous=model
        result=evaluate(model,source,target,audio=audio)
    json_write(OUT/'training-trace.json',history)
    json_write(OUT/'run.json',{'seed':SEED,'alignment_rounds':2,'em_updates_per_round':updates,
        'components':16,'train_pairs':20,'evaluation_pairs':5,'wall_seconds':time.perf_counter()-start,
        'runtime':'Python 3.12 / isolated statvc-env / CPU 2 BLAS threads',
        'implementation':'cross-diagonal block EM with original full-covariance sklearn initialization; source formulas and original boundary rule retained',
        'prng_note':'seeds 20261114 and 20261115 fix each alignment round; original notebook did not set a seed',
        'synthesis_note':'WORLD 0.3.5 and ported SPTK MLSA, not the unavailable pysptk extension',
        'diff_note':'saved DIFF audio is spectral-only, retaining source pitch; cross-gender WSOLA branch is discussed and separately demonstrated'})
    print(json.dumps(result['mean_metrics']),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=100)
    p.add_argument('--no-audio',action='store_true')
    a=p.parse_args();run(a.updates,not a.no_audio)
