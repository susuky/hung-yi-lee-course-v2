"""Deterministic mechanisms and saved-model diagnostics for Basic Structures I."""
from pathlib import Path
import json, math
import numpy as np
import torch
from fully_connected_rnn2017 import Model, assign, DTYPE, save_json, ROOT

OUT = ROOT / "experiments/output/fully-connected-rnn-2017"
def jsonread(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def run():
    W=np.array([[1.,2.,-1.],[0.,-2.,1.]])
    X=np.array([[2.,-1.,3.],[-1.,0.,2.]])
    b=np.array([.5,-1.])
    z=X@W.T+b
    augmented=np.c_[X,np.ones(len(X))]@np.c_[W,b].T
    assert np.allclose(z,augmented)
    i=np.array([.25,.5]); f=np.array([.8,.9]); o=np.array([.6,.7])
    g=np.array([.5,-.4]); cprev=np.array([1.,-2.])
    c=f*cprev+i*g; h=o*np.tanh(c)
    U=np.array([[1.,2.],[-3.,4.]]); r=np.array([.2,.8]); hp=np.array([1.,-2.])
    before=U@(r*hp); after=r*(U@hp)
    retained=np.array([.75,.4]); candidate=np.array([.5,-.25])
    gh=retained*hp+(1-retained)*candidate
    bias=np.array([0.,1.,4.]); fs=1/(1+np.exp(-bias))
    horizons=np.array([1,2,4,8,16,32,64,96])
    paths=fs[:,None]**horizons[None,:]
    rng=np.random.default_rng(207)
    random_f=rng.uniform(.7,.99,(96,4))
    # Holding other incoming arrows fixed isolates the explicit cell-state path.
    direct=np.cumprod(random_f,axis=0)
    xx=torch.tensor([.3,-.2,.4],dtype=DTYPE)
    initial=torch.tensor(.2,dtype=DTYPE,requires_grad=True)
    cc=initial; ff=[]
    for x in xx:
        ft=torch.sigmoid(.7*cc+x); ff.append(ft)
        cc=ft*cc+.2*torch.tanh(x)
    total=float(torch.autograd.grad(cc,initial)[0])
    explicit=float(torch.stack(ff).detach().prod())
    chain_cases={}
    for name,w,drive,h0 in [("vanishing",.8,0.,.001),("expanding_near_zero",1.2,0.,0.),("saturated",1.2,2.,.1)]:
        hv=h0; hs=[]; factors=[]; derivatives=[]; d=1.
        for t in range(64):
            hv=math.tanh(w*hv+drive); fac=w*(1-hv*hv); d*=fac
            hs.append(hv);factors.append(fac);derivatives.append(d)
        chain_cases[name]={"weight":w,"drive":drive,"initial":h0,"hidden":hs,"factors":factors,"derivative":derivatives}
    pyramid=[]
    values=np.arange(8,dtype=float)[:,None]
    for level in range(4):
        pyramid.append(values.tolist())
        if len(values)>1: values=values.reshape(len(values)//2,-1)
    odd=np.arange(5,dtype=float)[:,None]
    odd_padded=np.r_[odd,[[0.]]].reshape(3,2)
    mechanisms={
       "fully_connected":{"X":X.tolist(),"W":W.tolist(),"b":b.tolist(),"z":z.tolist(),"relu":np.maximum(z,0).tolist(),"augmented_z":augmented.tolist(),"W_shape":[2,3]},
       "lstm_step":{"i":i.tolist(),"f":f.tolist(),"o":o.tolist(),"g":g.tolist(),"previous_c":cprev.tolist(),"c":c.tolist(),"h":h.tolist()},
       "gru_step":{"r":r.tolist(),"U":U.tolist(),"previous_h":hp.tolist(),"U_reset_h":before.tolist(),"reset_U_h":after.tolist(),"candidate_before":np.tanh(before).tolist(),"candidate_after":np.tanh(after).tolist(),"z_retention":retained.tolist(),"candidate":candidate.tolist(),"h":gh.tolist(),"chung_update":(1-retained).tolist()},
       "direct_memory":{"bias":bias.tolist(),"initial_forget":fs.tolist(),"horizons":horizons.tolist(),"direct_path":paths.tolist(),"feedback_example":{"inputs":xx.tolist(),"initial":float(initial.detach()),"forget_gates":[float(x.detach()) for x in ff],"final":float(cc.detach()),"explicit_path":explicit,"total_derivative":total}},
       "rnn_chains":chain_cases,
       "pyramid":{"levels":pyramid,"lengths":[len(q) for q in pyramid],"odd_input":odd.tolist(),"odd_zero_padded_pairs":odd_padded.tolist(),"concat_changes_feature_width":True},
       "causal_bound":{"steps_per_block":4,"early_accuracy":.5,"revealed_accuracy":1.,"population_accuracy":.625,"population_cross_entropy":.75*math.log(2)},
       "delay_alignment":{"T":8,"delay":3,"input_step_1based":list(range(1,12)),"supervised_target_1based":[None,None,None,1,2,3,4,5,6,7,8],"padded_input_steps_1based":[9,10,11]},
       "parameter_examples":{"mnist_linear":784*10+10,"mnist_mlp128":784*128+128+128*10+10,"rnn_formula":"H(D+H+1)+O(H+1)","lstm_formula":"4H(D+H+1)+O(H+1)","gru_formula":"3H(D+H+1)+O(H+1)","standard_diagonal_peepholes_extra":"3H","course_generic_four_affine_peepholes_extra":"4H"}
    }
    np.savez_compressed(OUT/"mechanisms.npz",W=W,X=X,b=b,z=z,augmented_z=augmented,lstm_c=c,lstm_h=h,reset_before=before,reset_after=after,forget_paths=paths,random_forget=random_f,random_direct_paths=direct)
    save_json(OUT/"mechanisms.json",mechanisms)
    all_runs=jsonread(OUT/"results.json")
    summary={"runs":len(all_runs),"updates":sum(q["updates"] for q in all_runs),"routes":{},"all_selected":[]}
    for q in all_runs:
        key=q["config"]["task"]+"/"+q["config"]["code"]
        record=summary["routes"].setdefault(key,{"parameters":q["parameter_count"],"seeds":[],"selected_epochs":[],"selected":{},"final":{}})
        record["seeds"].append(q["seed"]);record["selected_epochs"].append(q["selected_epoch"])
        for mode in ["selected","final"]:
            for split,vals in q["evaluations"][mode].items():
                for metric,val in vals.items():
                    record[mode].setdefault(split,{}).setdefault(metric,[]).append(val)
        summary["all_selected"].append({"task":q["config"]["task"],"code":q["config"]["code"],"seed":q["seed"],"epoch":q["selected_epoch"],"test":q["evaluations"]["selected"]["test"]})
    for record in summary["routes"].values():
        record["statistics"]={}
        for mode in ["selected","final"]:
            record["statistics"][mode]={}
            for split,vals in record[mode].items():
                record["statistics"][mode][split]={k:{"mean":np.mean(v,axis=0).tolist(),"min":np.min(v,axis=0).tolist(),"max":np.max(v,axis=0).tolist()} for k,v in vals.items()}
    diagnostic={}
    data=np.load(OUT/"tagging/inputs.npz")
    x0=data["test__x"][0]; y0=data["test__y"][0]
    matrices={"x":x0,"y":y0}
    for q in all_runs:
        if q["config"]["task"]!="tagging" or q["seed"]!=17:continue
        code=q["config"]["code"];folder=OUT/"tagging"/f"{code}-seed-17"
        model=Model(q["config"],17);assign(model,np.load(folder/"weights.npz")["selected"])
        xt=torch.tensor(x0,dtype=DTYPE,requires_grad=True)
        def probability(x):return torch.softmax(model(x[None])[0],dim=-1)[:,1]
        probs=probability(xt)
        jac=torch.autograd.functional.jacobian(probability,xt).detach().numpy()
        # Columns correspond to signal feature only. All 5-feature derivatives are retained.
        matrices[code+"__jacobian_all"]=jac
        matrices[code+"__signal_jacobian"]=jac[:,:,4]
        matrices[code+"__probability"]=probs.detach().numpy()
        allowed=np.ones((32,32),dtype=bool)
        if code=="frame-mlp16":allowed=np.eye(32,dtype=bool)
        elif code=="window7-mlp16":allowed=np.abs(np.arange(32)[:,None]-np.arange(32)[None,:])<=3
        elif code=="rnn-delay0":allowed=np.arange(32)[None,:]<=np.arange(32)[:,None]
        elif code=="rnn-delay3":allowed=np.arange(32)[None,:]<=np.arange(32)[:,None]+3
        outside=float(np.abs(jac[~allowed]).max(initial=0))
        assert outside==0
        diagnostic[code]={"forbidden_jacobian_abs_max":outside,"probability":probs.detach().tolist(),"selected_epoch":q["selected_epoch"],"max_abs_signal_jacobian":float(np.abs(jac[:,:,4]).max())}
    np.savez_compressed(OUT/"causality-jacobians.npz",**matrices)
    probe_summary=[]
    for q in all_runs:
        if q["config"]["task"]!="addition":continue
        folder=OUT/"addition"/f'{q["config"]["code"]}-seed-{q["seed"]}'
        p=np.load(folder/"probes.npz");mask=p["x"][:,:,1].astype(bool)
        positions=np.nonzero(mask)[1].reshape(16,2);grad=p["input_gradient"][:,:,0]
        first=grad[np.arange(16),positions[:,0]];second=grad[np.arange(16),positions[:,1]]
        dp=p["prediction"]-p["first_value_zeroed_prediction"]
        dy=p["y"]-p["first_value_zeroed_target"]
        probe_summary.append({"code":q["config"]["code"],"seed":q["seed"],"n":16,"first_mark_gradient_mean":float(first.mean()),"second_mark_gradient_mean":float(second.mean()),"unmarked_abs_gradient_mean":float(np.abs(grad[~mask]).mean()),"change_effect_mae":float(np.abs(dp-dy).mean()),"zeroed_target_mse":float(np.mean((p["first_value_zeroed_prediction"]-p["first_value_zeroed_target"])**2))})
    summary["causality"]=diagnostic;summary["addition_probe"]=probe_summary
    save_json(OUT/"summary.json",summary)
    print(json.dumps({"runs":summary["runs"],"updates":summary["updates"],"routes":{k:{"params":v["parameters"],"selected_epoch":v["selected_epochs"],"test":v["statistics"]["selected"]["test"],"long":v["statistics"]["selected"].get("test-3x",v["statistics"]["selected"].get("test-2x"))} for k,v in summary["routes"].items()}},ensure_ascii=False),flush=True)
    return mechanisms,summary
if __name__=="__main__":run()
