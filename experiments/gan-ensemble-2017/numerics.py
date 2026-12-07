"""Small, parameterized examples accompanying the 2017 Ensemble GAN lesson."""
from pathlib import Path
import json, math
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
DEFAULT=dict(mix_weights=[.25,.75],discriminator_weights=[.6,.4],
             payoff=[[-1.,2.],[3.,0.]],adagan_beta=.4,
             data=[.25,.25,.25,.25],old_model=[.7,.2,.1,0.],
             scalar_g=1.,scalar_d=-1.,virtual_learning_rate=.5,
             message_scores=[.7,.4],gogan_margin=1.)
def mixture(components,weights):
    return np.asarray(weights,float)@np.asarray(components,float)
def kl(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float);m=p>0
    if np.any(q[m]==0): return float('inf')
    return float(np.sum(p[m]*np.log(p[m]/q[m])))
def js(p,q):
    p,q=np.asarray(p,float),np.asarray(q,float);m=(p+q)/2
    return (kl(p,m)+kl(q,m))/2
def gam(real_errors=(.1,.1),cross_errors=(.2,.4)):
    rt=real_errors[0]/real_errors[1];rs=cross_errors[0]/cross_errors[1]
    return dict(test_ratio=rt,sample_ratio=rs,winner=('M1' if rs<1 else 'M2' if rs>1 else 'tie') if rt==1 else 'compare test errors first')
def gam_ii(errors,seen):
    e=np.asarray(errors,float);seen=np.asarray(seen,bool)
    return [dict(eligible=np.flatnonzero(~s).tolist(),mean=float(row[~s].mean()),
                 worst=float(row[~s].min())) for row,s in zip(e,seen)]
def payoff_example(a,b,F):
    a,b,F=map(lambda x:np.asarray(x,float),(a,b,F));v=float(a@F@b)
    return dict(value=v,row_payoffs=(F@b).tolist(),column_payoffs=(a@F).tolist(),
                generator_logit_gradient=(a*(F@b-v)).tolist(),
                discriminator_logit_gradient=(b*(a@F-v)).tolist(),
                log_barrier=float(-np.log(a).mean()-np.log(b).mean()),
                generator_barrier_logit_gradient=(a-1/len(a)).tolist(),
                discriminator_barrier_logit_gradient=(b-1/len(b)).tolist())
def adagan_weights(data,old_model,beta):
    """Theorem 1 / Eq.18 active-set solution; sorted interval includes the next entry."""
    p,q=np.asarray(data,float),np.asarray(old_model,float)
    if not 0<beta<=1 or np.any(p<=0): raise ValueError('positive data mass and 0<beta<=1 required')
    ratios=q/p;t=(1-beta)*ratios;order=np.argsort(t)
    cum_p=np.cumsum(p[order]);cum_pt=np.cumsum(p[order]*t[order])
    chosen=None
    for k in range(1,len(p)+1):
        lam=(beta+cum_pt[k-1])/cum_p[k-1]
        upper=t[order[k]] if k<len(p) else math.inf
        if t[order[k-1]]<lam<=upper+1e-12:
            chosen=(k,float(lam));break
    if chosen is None: raise ArithmeticError('No active interval')
    k,lam=chosen;new=p/beta*np.maximum(0,lam-t);combined=(1-beta)*q+beta*new
    return dict(beta=beta,lambda_star=lam,density_ratio=ratios.tolist(),
                scaled_ratio=t.tolist(),sort_order=order.tolist(),active_count=k,
                new_component=new.tolist(),mixture=combined.tolist(),
                original_js=js(p,q),mixture_js=js(p,combined),
                optimal_discriminator=(p/(p+q)).tolist())
def mixture_schedule(betas):
    w=np.array([1.])
    for b in betas:w=np.r_[w*(1-b),b]
    return w.tolist()
def scalar_unroll(g,d,eta,k):
    response=1-(1-eta)**k
    virtual=(1-eta)**k*d+response*g
    direct=virtual;indirect=(g-virtual)*response
    return dict(k=k,virtual_d=virtual,value=g*virtual-.5*virtual**2,
                direct=direct,response=indirect,total=direct+indirect,
                dvirtual_dg=response)
def madgan_classifier(data,components):
    p=np.asarray(data,float);q=np.asarray(components,float);den=p+q.sum(0)
    return dict(real=(p/den).tolist(),generators=(q/den).tolist(),
                mixture=q.mean(0).tolist(),equal_mixture=bool(np.allclose(q.mean(0),p)))
def message_objectives(scores):
    d1,d2=map(float,scores);base=math.log1p(-d1);adv=max(d1-d2,0)
    return dict(base=base,advantage=adv,competing=base-adv,conceding=base+adv)
def ranking_hinges(real,new_fake,old_fake,margin):
    return dict(discriminator=max(new_fake+margin-real,0),
                rank=max(old_fake+2*margin-real,0),
                new_above_old=new_fake>=old_fake)
def rps():
    A=np.array([[0,1,-1],[-1,0,1],[1,-1,0]],float);u=np.full(3,1/3)
    return dict(matrix=A.tolist(),pure_row_worst=A.max(1).tolist(),
                uniform_vs_columns=(u@A).tolist(),rows_vs_uniform=(A@u).tolist())
def circle_best_response(rounds=6):
    pos=0;trace=[]
    for t in range(rounds):
        others=[i for i in range(3) if i!=pos];critic=others[0]
        trace.append(dict(round=t+1,g_before=pos,d_peak=critic,g_after=critic))
        pos=critic
    return trace
def report(params=None):
    p=dict(DEFAULT,**(params or {}));axis=np.array([-1.,0.,1.])
    real=np.array([.5,0,.5]);fake=np.array([0,1,0.])
    result=dict(parameters=p,
      mixture_vs_average=dict(component_outputs=[-2,2],mixture_mean=0,mixture_variance=4,averaged_output=0,averaged_variance=0),
      gam=gam(),gam_ii=gam_ii([[.05,.1,.3,.4],[.2,.25,.08,.12]],[[1,1,0,0],[0,0,1,1]]),
      random_pair_swap=dict(before=['D0','D1','D2','D3'],pairs=[[0,2],[1,3]],after=['D2','D3','D0','D1']),
      nearest_distance=dict(training=100,single=111,ensemble=106,single_excess=.11,ensemble_excess=.06,excess_reduction=5/11,raw_distance_reduction=5/111),
      bounded_tests=dict(data=real.tolist(),model=fake.tolist(),support=axis.tolist(),real_mean=float(real@axis),model_mean=float(fake@axis),linear_distance=0,absolute_value_distance=float((real-fake)@abs(axis)),js=js(real,fake),total_variation=float(abs(real-fake).sum()/2)),
      mix=payoff_example(p['mix_weights'],p['discriminator_weights'],p['payoff']),
      nonlinear_mixture=dict(mean_log=float(np.log([.2,.8]).mean()),log_mean=float(np.log(.5))),
      regularizer=dict(weights=[.8,.2],barrier=float(-np.log([.8,.2]).mean()),shannon=float(-np.array([.8,.2])@np.log([.8,.2])),uniform_barrier=math.log(2),uniform_shannon=math.log(2)),
      rps=rps(),circle_best_response=circle_best_response(),
      adagan=adagan_weights(p['data'],p['old_model'],p['adagan_beta']),
      adagan_beta_07=adagan_weights(p['data'],p['old_model'],.7),
      adagan_schedules=dict(equal=mixture_schedule([.5,1/3]),constant=mixture_schedule([.3,.3])),
      madgan_specialized=madgan_classifier([.5,.5],[[1,0],[0,1]]),
      madgan_identical=madgan_classifier([.5,.5],[[.5,.5],[.5,.5]]),
      madgan_optimal_value=2*math.log(2)-3*math.log(3),
      message=message_objectives(p['message_scores']),
      gogan_regular=ranking_hinges(3,1.5,.5,p['gogan_margin']),
      gogan_counterexample=ranking_hinges(10,0,5,p['gogan_margin']),
      scalar_unroll=[scalar_unroll(p['scalar_g'],p['scalar_d'],p['virtual_learning_rate'],k) for k in [0,1,2,5,10]],
      original_grid=dict(component_count=8,unique_centers=7,top_mass=.25,other_mass=.125),
      corrected_grid=dict(component_count=8,unique_centers=8,each_mass=.125),
      radial_probability_within_3sigma=1-math.exp(-4.5))
    return result
def verify():
    r=report();checks=[]
    def check(name,actual,expected):
        a=np.asarray(actual);b=np.asarray(expected);ok=bool(np.allclose(a,b,atol=1e-12,rtol=1e-12))
        checks.append(dict(name=name,actual=a.tolist(),expected=b.tolist(),passed=ok))
        assert ok,name
    check('GAM',[r['gam']['test_ratio'],r['gam']['sample_ratio']],[1,.5])
    check('GAMII',[r['gam_ii'][0]['mean'],r['gam_ii'][0]['worst'],r['gam_ii'][1]['mean'],r['gam_ii'][1]['worst']],[.35,.3,.225,.2])
    check('restricted tests',[r['bounded_tests']['linear_distance'],r['bounded_tests']['absolute_value_distance'],r['bounded_tests']['js']],[0,1,math.log(2)])
    check('MIX payoff',r['mix']['value'],1.4)
    check('MIX G logit gradient',r['mix']['generator_logit_gradient'],[-.3,.3])
    check('MIX D logit gradient',r['mix']['discriminator_logit_gradient'],[.36,-.36])
    check('Ada lambda',r['adagan']['lambda_star'],58/75)
    check('Ada component',r['adagan']['new_component'],[0,11/60,1/3,29/60])
    check('Ada mixture',r['adagan']['mixture'],[.42,29/150,29/150,29/150])
    check('Ada beta .7',r['adagan_beta_07']['mixture'],[.25]*4)
    check('Ada equal component weights',r['adagan_schedules']['equal'],[1/3]*3)
    check('Ada constant weights',r['adagan_schedules']['constant'],[.49,.21,.3])
    check('MAD real probability',r['madgan_specialized']['real'],[1/3]*2)
    check('MP competing',r['message']['competing'],math.log(.3)-.3)
    check('MP conceding',r['message']['conceding'],math.log(.3)+.3)
    check('Unrolled derivative',[v['total'] for v in r['scalar_unroll'][:3]],[-1,.5,.875])
    check('GoGAN hinge counterexample',[r['gogan_counterexample']['discriminator'],r['gogan_counterexample']['rank']],[0,0])
    check('GoGAN ordering counterexample',r['gogan_counterexample']['new_above_old'],False)
    check('RPS mixture',r['rps']['uniform_vs_columns'],[0,0,0])
    return dict(status='pass',groups=len(checks),scalar_values=sum(np.asarray(x['actual']).size for x in checks),checks=checks)
def save():
    OUT.mkdir(exist_ok=True)
    for name,data in [('numerical-examples.json',report()),('numerical-verification.json',verify())]:
        (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',groups=verify()['groups'],scalar_values=verify()['scalar_values'])))
if __name__=='__main__': save()
