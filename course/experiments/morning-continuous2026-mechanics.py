"""Small, explicit calculations used by the continuous-token lesson.
Synthetic two-dimensional algebra and fixed MAR mask schedule are marked.
The patch grouping and scale targets use the saved real encoder features.
No model is trained or sampled here.
"""
from pathlib import Path
import json, math
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-continuous2026"
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

def values(x):
    return x.detach().tolist() if isinstance(x,torch.Tensor) else x

def loss_for(W,A):
    p=torch.tensor([2.,-1.]);r=torch.tensor([1.,-1.5])
    eps=torch.tensor([-.5,.5]);t=.25;b=torch.tensor([-.2,.1])
    h=W@p;xt=(1-t)*eps+t*r;u=r-eps
    v=A@h+.3*xt+b*t
    return .5*((v-u)**2).sum(),(p,r,eps,xt,u,h,v)

def main():
    W=torch.tensor([[.5,-.25],[.2,.4]],requires_grad=True)
    A=torch.tensor([[1.,.2],[-.5,.8]],requires_grad=True)
    loss,terms=loss_for(W,A);loss.backward()
    p,r,eps,xt,u,h,v=terms;e=v-u
    hand_dh=A.detach().T@e.detach()
    hand_dW=torch.outer(hand_dh,p)
    hand_dA=torch.outer(e.detach(),h.detach())
    fd=[]
    for row in range(2):
        cells=[]
        for col in range(2):
            plus=W.detach().clone();minus=plus.clone()
            plus[row,col]+=1e-6;minus[row,col]-=1e-6
            cells.append(float((loss_for(plus,A.detach())[0]-loss_for(minus,A.detach())[0])/2e-6))
        fd.append(cells)
    gradients={"source":"Synthetic two-dimensional example; half squared sum loss.",
               "prefix":values(p),"W":values(W),"A":values(A),"h":values(h),
               "target":values(r),"noise":values(eps),"t":.25,"x_t":values(xt),
               "target_velocity":values(u),"prediction":values(v),"error":values(e),
               "loss":float(loss.detach()),"d_context":values(hand_dh),
               "dW_hand":values(hand_dW),"dW_autograd":values(W.grad),
               "dA_hand":values(hand_dA),"dA_autograd":values(A.grad),"dW_finite_difference":fd,
               "finite_difference_max_error":float((torch.tensor(fd)-W.grad).abs().max())}
    phi=torch.tensor(.7,requires_grad=True);a=torch.tensor(1.2,requires_grad=True)
    scalar_v=a*(2*phi)+.3*.4-.2*.25
    scalar_loss=.5*(scalar_v-1.5)**2;scalar_loss.backward()
    scalar={"prediction":float(scalar_v.detach()),"loss":float(scalar_loss.detach()),
            "da":float(a.grad),"dphi":float(phi.grad)}
    time_direction={"source":"Synthetic vector; lecture/FlowAR paper time t versus official code time tau=1-t.",
                    "t":.25,"tau":.75,"state":values(xt),
                    "velocity_paper":values(u),"velocity_code":values(-u),
                    "delta_t":.25,"delta_tau":-.25,
                    "next_paper":values(xt+.25*u),"next_code":values(xt+(-.25)*(-u))}
    order=[6,0,11,3,14,7,1,12,8,2,15,5,10,4,13,9]
    remaining=set(order);schedule=[]
    for j in range(5):
        proposed=math.floor(16*math.cos(math.pi/2*(j+1)/5))
        next_count=max(1,min(len(remaining)-1,proposed))
        next_remaining=set(order[:next_count])
        chosen=remaining if j==4 else remaining-next_remaining
        schedule.append({"round":j+1,"before_count":len(remaining),
                         "formula_mask_count":proposed,"clamped_mask_count":next_count,
                         "chosen_positions":sorted(chosen),"new_count":len(chosen),
                         "remaining_after_actual_commit":0 if j==4 else len(next_remaining),
                         "last_round_commits_all_remaining":j==4})
        remaining=set() if j==4 else next_remaining
    data=np.load(OUT/"features.npz")
    raw=torch.from_numpy(data["raw"][1615:1616]).double()
    feature=raw.reshape(1,4,4,8).permute(0,3,1,2)
    packed=F.pixel_unshuffle(feature,2).permute(0,2,3,1).reshape(1,4,32)
    restored=F.pixel_shuffle(packed.reshape(1,2,2,32).permute(0,3,1,2),2)
    grouping={"source":"Frozen codec encoder, real sklearn digits dataset index 1615.",
              "before_shape":list(feature.shape),"after_token_shape":list(packed.shape),
              "values_before":feature.numel(),"values_after":packed.numel(),
              "first_packed_vector":values(packed[0,0]),
              "first_channel_four_source_values":values(feature[0,0,:2,:2].reshape(-1)),
              "channel_order":"Each channel contributes top-left, top-right, bottom-left, bottom-right.",
              "inverse_max_absolute_error":float((feature-restored).abs().max())}
    scales={}
    for size in [1,2,4]:
        z=F.interpolate(feature,size=(size,size),mode="area")
        scales[str(size)]={"shape":list(z.shape),"first_vector":values(z[0,:,0,0])}
    previous=F.interpolate(feature,size=(2,2),mode="area")
    conditioned=F.interpolate(F.interpolate(previous,size=(4,4),mode="bicubic",align_corners=False),size=(4,4),mode="area")
    scale_demo={"source":"FlowAR-style direct area targets on the same real encoder feature; 1,2,4 teaching scales.",
                "targets":scales,"previous_2_to_next_4_input_shape":list(conditioned.shape),
                "previous_2_to_next_4_first_vector":values(conditioned[0,:,0,0]),
                "target_rule":"Every target is a direct resize of the finest original feature, not a residual.",
                "loss_means_example":[.1,.2,.3],"area_weights":[1/16,4/16,16/16],
                "area_weighted_sum":.1/16+.2*4/16+.3}
    lower=torch.tensor([[2.,0.],[.5,.75]])
    gaussian={"dimension":10,"mean_parameters":10,"raw_full_covariance_parameters":100,
              "lower_triangular_parameters":55,"mean_plus_cholesky":65,
              "example_L":values(lower),"example_covariance":values(lower@lower.T)}
    cost={"positions":256,"inner_steps":20,"backbone_cost":100,"head_cost":1,
          "backbone_every_inner_step":256*20*100,
          "fixed_context_plus_head":256*100+256*20,
          "ratio":256*20*100/(256*100+256*20),
          "units":"abstract units, not measured runtime"}
    result={"hand_gradient":gradients,"scalar_gradient":scalar,"time_direction":time_direction,
            "mar_schedule":{"source":"Fixed ordering, adapted from official MAR sample_tokens; no model inference.",
                            "order":order,"rounds":schedule,"total_committed":sum(x["new_count"]for x in schedule)},
            "space_to_depth":grouping,"flowar_scale_targets":scale_demo,"gaussian":gaussian,
            "conditional_mean":{"targets":[-2,2],"probabilities":[.5,.5],"best_point":0,
                                "mse_at_zero":4,"mse_at_either_mode":8,"categorical_cross_entropy":math.log(2)},
            "abstract_cost":cost}
    (OUT/"mechanics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
