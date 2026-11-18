"""Finite-state calculations accompanying Structured Prediction and Gibbs 2017."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import json,math,itertools
import numpy as np
from structured_gibbs2017 import STATES,EDGES,PAIR,SUM,FEATURES,TRUE_W,OUT,probabilities
S4=((np.arange(16)[:,None]>>np.arange(4))&1)*2-1
E4=np.array([[0,1],[0,2],[1,3],[2,3]])
X4=np.array([-1,-1,-1,1])
F4=.1*(S4@X4)+.5*(S4[:,E4[:,0]]*S4[:,E4[:,1]]).sum(1)
def id4(y):return int((((np.asarray(y)+1)//2)*(1<<np.arange(4))).sum())
def kernels(c=1.):
    score=c*F4;pi=probabilities(score)
    one=[]
    for j in range(4):
        K=np.zeros((16,16))
        for a in range(16):
            neg=a&~(1<<j);pos=neg|(1<<j)
            p=probabilities(score[[neg,pos]])
            K[a,neg]=p[0];K[a,pos]=p[1]
        one.append(K)
    systematic=np.eye(16)
    for K in one:systematic=systematic@K
    stale=np.empty((16,16))
    for a in range(16):
        for b in range(16):
            stale[a,b]=np.prod([one[j][a,(a&~(1<<j))|(b&(1<<j))] for j in range(4)])
    # Parallel independent color groups; this equals any within-color order.
    checker=one[0]@one[3]@one[1]@one[2]
    met=np.zeros((16,16))
    for a in range(16):
        for j in range(4):
            b=a^(1<<j);p=min(1.,math.exp(float(score[b]-score[a])))/4
            met[a,b]+=p;met[a,a]+=.25-p
    return pi,{"random_scan":sum(one)/4,"systematic_sweep":systematic,"stale_parallel":stale,
               "checkerboard_sweep":checker,"metropolis_step":met},np.stack(one)
def stationary(K):
    A=K.T-np.eye(len(K));A[-1]=1
    b=np.zeros(len(K));b[-1]=1
    return np.linalg.solve(A,b)
def tv(p,q):return .5*np.abs(p-q).sum()
def sample_chain(K,start,uniforms):
    cdf=np.cumsum(K,axis=1);cdf[:,-1]=1
    state=start;hist=np.empty(len(uniforms),np.int16)
    for i,u in enumerate(uniforms):
        state=int(np.searchsorted(cdf[state],u,side="right"));hist[i]=state
    return hist
def perceptron_angle(scale=1.):
    d=np.array([[1.,1.],[1.,-100.]])*scale
    w=np.zeros(2);weights=[w.copy()];which=[];inner=[];scored=[]
    for epoch in range(10000):
        mistakes=0
        for j,x in enumerate(d):
            if w@x<=0:
                inner.append(float(w@x));scored.append((d@w).tolist())
                w=w+x;weights.append(w.copy());which.append(j);mistakes+=1
        if not mistakes:break
    weights=np.stack(weights)
    cosine=weights[1:,0]/np.linalg.norm(weights[1:],axis=1)
    return {"weights":weights,"which":np.array(which),"inner":np.array(inner),"cosine":cosine,
            "bound":float(np.max(np.linalg.norm(d,axis=1))**2/(scale**2)),"epochs":epoch+1}
def run(root=OUT):
    root.mkdir(parents=True,exist_ok=True)
    arrays={"tiny_states":S4,"tiny_edges":E4,"tiny_x":X4,"tiny_scores":F4}
    summary={"tiny":{"state_order":"little-endian bits, -1 first; diagram top y3,y4 and bottom y1,y2",
       "x":X4.tolist(),"scores":F4.tolist()},"kernels":{}}
    pi,ks,one=kernels()
    arrays["tiny_probability"]=pi;arrays["single_site_kernels"]=one
    for name,K in ks.items():
        flow=pi[:,None]*K
        stat=stationary(K)
        summary["kernels"][name]={"stationarity_max_error":float(np.max(abs(pi@K-pi))),
          "detailed_balance_max_error":float(np.max(abs(flow-flow.T))),"stationary_tv_from_target":float(tv(stat,pi))}
        arrays["kernel_"+name]=K;arrays["stationary_"+name]=stat
    jumps=ks["metropolis_step"].copy();np.fill_diagonal(jumps,0);jumps/=jumps.sum(1,keepdims=True)
    arrays["accepted_only_kernel"]=jumps
    jp=stationary(jumps);arrays["accepted_only_stationary"]=jp
    summary["accepted_only"]={"tv":float(tv(jp,pi)),"mode_mass":float(jp[0]),"correct_mode_mass":float(pi[0])}
    # The original demo's one-bit exponent matches our score at half coupling.
    half,kh,_=kernels(.5);arrays["karpathy_half_target"]=half;arrays["karpathy_half_kernel"]=kh["metropolis_step"]
    summary["karpathy"]={"displayed_energy_coupling_multiplier":1.,"code_coupling_multiplier":.5,
      "half_target_stationarity_max_error":float(np.max(abs(half@kh["metropolis_step"]-half))),
      "full_target_stationarity_max_error":float(np.max(abs(pi@kh["metropolis_step"]-pi)))}
    y=X4.copy();first=[];uniforms=[.5,.2,.6,.8]
    for j,u in enumerate(uniforms):
        pre=y.copy();yn=y.copy();yp=y.copy();yn[j]=-1;yp[j]=1
        scores=F4[[id4(yn),id4(yp)]]
        p=float(probabilities(scores)[1]);y[j]=1 if u<p else -1
        first.append({"coordinate":j+1,"before":pre.tolist(),"candidate_scores":scores.tolist(),
          "p_plus":p,"uniform":u,"after":y.tolist()})
    summary["first_sweep"]=first
    n_samples=100000;uc=np.random.default_rng(771).random(n_samples)
    counts_at=[10,100,1000,10000,100000]
    sample_tables={}
    for start in (0,8,15):
        hist=sample_chain(ks["systematic_sweep"],start,uc)
        arrays[f"chain_start{start}"]=hist
        sample_tables[str(start)]=[{"samples":n,"counts":np.bincount(hist[:n],minlength=16).tolist(),
              "tv":float(tv(np.bincount(hist[:n],minlength=16)/n,pi))} for n in counts_at]
    arrays["chain_uniforms"]=uc;summary["sampling"]=sample_tables
    times=np.unique(np.r_[0,np.arange(1,51),np.round(np.geomspace(51,100000,200)).astype(int)])
    arrays["mix_times"]=times
    sharp=[]
    for c in (.25,1.,4.,16.):
        pc,kc,_=kernels(c);K=kc["systematic_sweep"]
        curves=[]
        for start in (0,15):
            curves.append([np.eye(16)[start]@np.linalg.matrix_power(K,int(t)) for t in times])
        curves=np.asarray(curves)
        arrays[f"mix_c{c:g}"]=curves
        rows=[]
        for starti,start in enumerate((0,15)):
            rows.append({"start":start,"tv_100":float(tv(np.eye(16)[start]@np.linalg.matrix_power(K,100),pc)),
              "tv_100000":float(tv(curves[starti,-1],pc))})
        sharp.append({"c":c,"mode_probability":float(pc[0]),"other_uniform_probability":float(pc[15]),
          "leave_all_plus_per_sweep":float(1-K[15,15]),"starts":rows})
        arrays[f"target_c{c:g}"]=pc
    summary["sharpening"]=sharp
    # Uniform target: pure one-bit Metropolis alternates parity; Gibbs has self-loops.
    _,zero,_=kernels(0.)
    for name in ("metropolis_step","random_scan"):
        arr=np.stack([np.eye(16)[0]@np.linalg.matrix_power(zero[name],t) for t in range(21)])
        arrays["zero_"+name]=arr
    summary["zero_temperature_parameter"]={"metropolis_tv_after20":float(tv(arr:=arrays["zero_metropolis_step"][-1],np.full(16,1/16))),
      "gibbs_tv_after20":float(tv(arrays["zero_random_scan"][-1],np.full(16,1/16)))}
    a=perceptron_angle(1);b=perceptron_angle(2)
    for k in ("weights","which","inner","cosine"):arrays["angle_"+k]=a[k]
    summary["perceptron_angle"]={"updates":len(a["which"]),"first_two_cosines":a["cosine"][:2].tolist(),
      "final":a["weights"][-1].tolist(),"final_cosine":float(a["cosine"][-1]),"bound":a["bound"],
      "scaled_update_sequence_equal":bool(np.array_equal(a["which"],b["which"])),
      "scaled_weight_error":float(np.max(abs(2*a["weights"]-b["weights"])))}
    # All-pairs and unary features cannot reproduce a three-way parity interaction.
    s3=((np.arange(8)[:,None]>>np.arange(3))&1)*2-1
    phi=np.column_stack([np.ones(8),s3,s3[:,0]*s3[:,1],s3[:,0]*s3[:,2],s3[:,1]*s3[:,2]])
    parity=np.prod(s3,axis=1);fit=np.linalg.lstsq(phi,parity,rcond=None)[0]
    arrays["parity_states"]=s3;arrays["parity_pairwise_design"]=phi;arrays["parity_target"]=parity;arrays["parity_fit"]=phi@fit
    summary["higher_order"]={"pairwise_least_squares_mse":float(np.mean((phi@fit-parity)**2)),
      "three_way_coefficient":float(np.mean(parity*np.prod(s3,axis=1)))}
    # Exact population evaluation integrates all 512*512 (x,y) pairs.
    prior=probabilities(TRUE_W[1]*PAIR+TRUE_W[2]*SUM)
    hamming=(9-FEATURES[:,:,0])/2
    joint=(.3**hamming)*(.7**(9-hamming))*prior[None,:]
    px=joint.sum(1);posterior=joint/px[:,None];marginal=posterior@((STATES+1)/2)
    arrays["population_joint"]=joint;arrays["population_px"]=px;arrays["population_posterior"]=posterior
    def risk(w=None,input_rule=False,marginal_rule=False):
        if input_rule:pred=STATES.copy();mi=np.arange(512)
        else:
            scores=FEATURES@w
            if marginal_rule:
                m=probabilities(scores)@((STATES+1)/2);pred=np.where(m>=.5,1,-1);mi=(((pred+1)//2)*(1<<np.arange(9))).sum(1)
            else:mi=scores.argmax(1);pred=STATES[mi]
        pixel=float(np.sum(px[:,None]*np.where(pred>0,marginal,1-marginal))/9)
        image=float(np.sum(joint[np.arange(512),mi]))
        return {"pixel_accuracy":pixel,"image_accuracy":image}
    population={"input":risk(input_rule=True),"oracle_map":risk(TRUE_W),"oracle_marginal":risk(TRUE_W,marginal_rule=True),"learned":[]}
    result=json.loads((root/"results.json").read_text(encoding="utf-8")) if (root/"results.json").exists() else None
    if result:
        for seed in result["results"]:
            for run in seed["runs"]:
                variants=run.get("estimates",{"raw":run})
                for label,v in variants.items():
                    w=np.asarray(v["selected_weight"])
                    population["learned"].append({"seed":seed["seed"],"method":run["method"],"estimate":label,
                      "map":risk(w),"marginal":risk(w,marginal_rule=True)})
    summary["population"]=population
    # Positive temperature and unconstrained bits were used above. Here a hard
    # equality constraint makes coordinate updates unable to switch modes.
    arrays["hard_constraint_target"]=np.array([.5,0,0,.5])
    arrays["hard_constraint_single_site_on_support"]=np.eye(2)
    arrays["hard_constraint_block_on_support"]=np.full((2,2),.5)
    np.savez_compressed(root/"mechanisms.npz",**arrays)
    (root/"mechanisms.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"angle":summary["perceptron_angle"],"kernels":summary["kernels"],
       "sharpening":sharp,"population_oracle":{k:population[k] for k in ("input","oracle_map","oracle_marginal")}},ensure_ascii=False),flush=True)
if __name__=="__main__":run()
