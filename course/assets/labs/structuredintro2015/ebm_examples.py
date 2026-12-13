"""Worked energy-based examples for the 2006 assigned reading.
All decimal tables here are explicitly chosen teaching inputs.
"""
from copy import deepcopy
from pathlib import Path
import itertools,json,math
import numpy as np

DEFAULT = dict(energies=[.2,-.3,.8],beta=1.3,gold=0,energy_eta=.1,
    correct_energy=.1,incorrect_energy=.2,margin=1.,binary_label=1,binary_score=1.,
    latent_energies=[[0.,8.],[.2,.2]],latent_beta=1.,latent_weight=.17,
    trellis_beta=.7,crf_weight=[.2,-.3])

def logsumexp(v,axis=None):
    a=np.asarray(v,float)
    m=np.max(a,axis=axis,keepdims=True)
    s=m+np.log(np.sum(np.exp(a-m),axis=axis,keepdims=True))
    return float(s.reshape(-1)[0]) if axis is None else np.squeeze(s,axis=axis)

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def distribution(energy,beta=1.):
    e=np.asarray(energy,float); lz=logsumexp(-beta*e)
    return np.exp(-beta*e-lz),lz,-lz/beta

def run(config=None):
    c=deepcopy(DEFAULT if config is None else config)
    e=np.asarray(c["energies"],float);beta=float(c["beta"]);gold=int(c["gold"])
    p,lz,free=distribution(e,beta)
    grad=np.eye(len(e))[gold]-p
    after=e-c["energy_eta"]*grad;pa,lza,fa=distribution(after,beta)
    g={"ebm_energy_distribution":dict(energies=e,beta=beta,gold=gold,probabilities=p,
        log_partition=lz,partition=np.exp(lz),free_energy=free,
        negative_log_likelihood=beta*(e[gold]-free),scaled_nll=e[gold]-free,
        energy_gradient=grad,eta=c["energy_eta"],after_energies=after,
        after_probabilities=pa,after_scaled_nll=after[gold]-fa,
        rows=[dict(candidate=i,energy=a,probability=b,gradient=d,after_energy=aa,after_probability=pp)
              for i,(a,b,d,aa,pp) in enumerate(zip(e,p,grad,after,pa))])}
    ec,ei,m=map(float,[c["correct_energy"],c["incorrect_energy"],c["margin"]])
    gap=ec-ei; sig=1/(1+math.exp(-gap))
    hinge_active=(m+gap)>0
    sqgrad=np.array([2*ec,-2*max(0,m-ei)])
    ssafter=np.array([ec,ei])-c["energy_eta"]*sqgrad
    g["ebm_loss_comparison"]=dict(correct_energy=ec,incorrect_energy=ei,margin=m,
        gap=gap,hinge=max(0,m+gap),log_loss=float(np.logaddexp(0,gap)),mce=sig,
        perceptron=ec-min(ec,ei),square_square=ec*ec+max(0,m-ei)**2,
        square_square_gradient=sqgrad,square_square_after=ssafter,
        square_square_after_loss=ssafter[0]**2+max(0,m-ssafter[1])**2,
        hinge_gradient=[1.,-1.] if hinge_active else [0.,0.],
        log_gradient=[sig,-sig],mce_gradient=[sig*(1-sig),-sig*(1-sig)])
    y,b=c["binary_label"],c["binary_score"]
    g["ebm_binary_reduction"]=dict(label=y,score=b,correct_energy=-y*b,incorrect_energy=y*b,
        perceptron=abs(b)-y*b,hinge=max(0,m-2*y*b),
        negative_log_likelihood=float(np.logaddexp(0,-2*y*b)),
        class_plus_probability=1/(1+math.exp(-2*b)))
    le=np.asarray(c["latent_energies"],float);lb=c["latent_beta"]
    jf,jlz,jfree=distribution(le,lb)
    lf=-logsumexp(-lb*le,axis=1)/lb
    g["ebm_latent_decisions"]=dict(energies=le,beta=lb,joint_probabilities=jf,
        per_label_min=le.min(1),per_label_free_energy=lf,label_probabilities=jf.sum(1),
        minimum_pair=np.unravel_index(np.argmin(le),le.shape),
        joint_min_label=int(le.min(1).argmin()),marginal_label=int(lf.argmin()),
        rows=[dict(label=i,minimum=le[i].min(),free_energy=lf[i],probability=jf[i].sum())
              for i in range(len(le))])
    coef=np.array([[1.,2.],[-1.,3.]])
    offset=np.array([[0.,.5],[.2,-.1]])
    lw=c["latent_weight"];energy=offset+lw*coef;lgold=1
    joint,jlz,jf=distribution(energy)
    post,plz,pf=distribution(energy[lgold])
    gradpos=float(post@coef[lgold]);gradneg=float(np.sum(joint*coef))
    g["ebm_latent_gradient"]=dict(weight=lw,coefficients=coef,offsets=offset,energies=energy,
        gold=lgold,gold_path_probabilities=post,joint_path_probabilities=joint,
        correct_free_energy=pf,all_free_energy=jf,loss=pf-jf,
        positive_expected_derivative=gradpos,negative_expected_derivative=gradneg,
        gradient=gradpos-gradneg)
    fa=np.array([.4,-.1]);fb=np.array([[.1,.6],[-.3,.2]])
    fc=np.array([[.7,-.2],[.5,-.1]]);fd=np.array([[.2,.1,-.1],[.3,-.4,.6]])
    paths=list(itertools.product(range(2),range(2),range(2),range(3)))
    rows=[]
    for z1,z2,y1,y2 in paths:
        vals=[fa[z1],fb[z1,z2],fc[z2,y1],fd[y1,y2]]
        rows.append(dict(z1=z1,z2=z2,y1=y1,y2=y2,factor_values=vals,energy=sum(vals)))
    ev=np.array([r["energy"] for r in rows]);tb=c["trellis_beta"]
    prob,lz,free=distribution(ev,tb)
    mins=fa.copy();soft=fa.copy()
    stages=[dict(variable="z1",minimum=mins.copy(),free_energy=soft.copy())]
    for variable,f in zip(["z2","y1","y2"],[fb,fc,fd]):
        mins=(mins[:,None]+f).min(0)
        soft=-logsumexp(-tb*(soft[:,None]+f),axis=0)/tb
        stages.append(dict(variable=variable,minimum=mins.copy(),free_energy=soft.copy()))
    dp_free=-logsumexp(-tb*soft)/tb
    for row,pp in zip(rows,prob):row["probability"]=pp
    g["ebm_trellis"]=dict(factors=dict(a=fa,b=fb,c=fc,d=fd),rows=rows,beta=tb,
        path_count=len(paths),factor_count=fa.size+fb.size+fc.size+fd.size,
        naive_factor_evaluations=4*len(paths),stages=stages,
        minimum=float(ev.min()),minimum_path=paths[int(ev.argmin())],
        minimum_from_dp=float(mins.min()),free_energy=free,free_energy_from_dp=dp_free)
    g["ebm_local_global"]=dict(root_scores=[0.,0.],outgoing_scores=[[0.],[0.,0.]],
        paths=["A","B0","B1"],path_scores=[0.,0.,0.],
        local_probabilities=[.5,.25,.25],global_probabilities=[1/3,1/3,1/3])
    phi=np.array([[1.,0.],[0.,1.],[1.,1.]])
    cw=np.array(c["crf_weight"],float);ce=phi@cw;cp,clz,cf=distribution(ce)
    cg=1;cgrad=phi[cg]-cp@phi
    g["ebm_linear_crf"]=dict(features=phi,weights=cw,energies=ce,gold=cg,
        probabilities=cp,loss=ce[cg]-cf,expected_feature=cp@phi,gradient=cgrad)
    feasible=np.array([[-100.,-100.01,0.],[-.2,0.,0.]])
    fr=[]
    for name,ee in zip(["A","B"],feasible):
        pp,ll,ff=distribution(ee)
        fr.append(dict(name=name,energies=ee,probabilities=pp,gold=0,prediction=int(ee.argmin()),
            gap=float(ee[1:].min()-ee[0]),negative_log_likelihood=float(ee[0]-ff)))
    g["ebm_feasible_set"]=dict(margin=.1,rows=fr)
    u1=np.array([0.,0.]);u2=np.array([2.,0.]);rr=[]
    for pos in [[1.,0.],[1.,.5]]:
        a=np.array(pos);d1=float(np.sum((a-u1)**2));d2=float(np.sum((a-u2)**2))
        rr.append(dict(position=pos,d1=d1,d2=d2,total=d1+d2,
            identity=float(2*np.sum((a-(u1+u2)/2)**2)+np.sum((u1-u2)**2)/2)))
    g["ebm_fixed_centers"]=dict(center1=u1,center2=u2,squared_center_distance=4.,lower_bound=2.,rows=rr)
    return plain(dict(config=c,groups=g))

if __name__=="__main__":
    p=Path(__file__).with_name("ebm-results.json")
    data=run();p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"file":str(p),"groups":len(data["groups"]),
        "scaled_nll":data["groups"]["ebm_energy_distribution"]["scaled_nll"],
        "latent_gradient":data["groups"]["ebm_latent_gradient"]["gradient"],
        "trellis_free_energy":data["groups"]["ebm_trellis"]["free_energy"]}))
