from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
import json, pathlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/autoencoder-2016"
DT=torch.float64

def basic_gradient():
    x=torch.tensor([1.,2.],dtype=DT)
    encoder=torch.tensor([.5,.25],dtype=DT,requires_grad=True)
    decoder=torch.tensor([1.,.5],dtype=DT,requires_grad=True)
    z=encoder@x; pred=decoder*z; loss=.5*((pred-x)**2).sum()
    loss.backward()
    e_new=encoder.detach()-.1*encoder.grad
    d_new=decoder.detach()-.1*decoder.grad
    pred_new=d_new*(e_new@x)
    return {"input":x.tolist(),"encoder":encoder.detach().tolist(),
            "decoder":decoder.detach().tolist(),"code":float(z.detach()),
            "reconstruction":pred.detach().tolist(),"loss_half_sum":float(loss.detach()),
            "encoder_gradient":encoder.grad.tolist(),"decoder_gradient":decoder.grad.tolist(),
            "learning_rate":.1,"encoder_after":e_new.tolist(),"decoder_after":d_new.tolist(),
            "reconstruction_after":pred_new.tolist(),
            "loss_after":float(.5*((pred_new-x)**2).sum())}

def linear_examples():
    x=np.array([[2.,0.],[-2.,0.],[0.,1.],[0.,-1.]])
    covariance=x.T@x/len(x)
    w=np.array([[1.],[0.]])
    reconstruction=x@w@w.T
    t=np.array([-2.,-1.,0.,1.,2.])
    curve=np.stack([t,t*t],axis=1)
    centered=curve-curve.mean(0)
    val,vec=np.linalg.eigh(centered.T@centered/len(curve))
    pc=vec[:,-1:]
    linear=(centered@pc)@pc.T+curve.mean(0)
    nonlinear=np.stack([curve[:,0],curve[:,0]**2],axis=1)
    E=np.concatenate([np.eye(3),np.zeros((2,3))],axis=0)
    D=E.T; example=np.array([.2,.7,.9])
    c=E@example
    return {"pca_rank1":{"data":x.tolist(),"covariance":covariance.tolist(),
            "code":(x@w).tolist(),"reconstruction":reconstruction.tolist(),
            "mean_pixel_mse":float(np.mean((reconstruction-x)**2)),"retained_variance":.8},
            "curve":{"t":t.tolist(),"data":curve.tolist(),"pca_mean":curve.mean(0).tolist(),
             "eigenvalues":val.tolist(),"pca_component":pc[:,0].tolist(),
             "pca_reconstruction":linear.tolist(),"pca_mse":float(np.mean((linear-curve)**2)),
             "nonlinear_reconstruction":nonlinear.tolist(),"nonlinear_mse":float(np.mean((nonlinear-curve)**2)),
             "encoder_rule":"z=x[0]","decoder_rule":"[z,z**2]","construction":"hand-chosen functions"},
            "overcomplete_identity":{"encoder_shape":list(E.shape),"decoder_shape":list(D.shape),
             "input":example.tolist(),"code":c.tolist(),"output":(D@c).tolist(),"mse":float(np.mean((D@c-example)**2))}}

def denoise_and_contractive():
    clean=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.]])
    prediction=np.array([.5,.5,.5,.5])
    x=torch.tensor([.2,.4,.6],dtype=DT,requires_grad=True)
    W=torch.tensor([[1.,2.,-1.],[.5,-.5,1.5]],dtype=DT)
    b=torch.tensor([.1,-.2],dtype=DT)
    f=lambda v:torch.sigmoid(W@v+b)
    h=f(x);jac=torch.autograd.functional.jacobian(f,x)
    analytic=(h*(1-h))[:,None]*W
    delta=torch.tensor([1e-4,0.,0.],dtype=DT)
    actual=f(x+delta)-f(x)
    return {"ambiguous_denoising":{"clean_targets":clean.tolist(),"shared_corrupted_input":[0,0,0,0],
              "mse_optimal_output":prediction.tolist(),"mean_mse":float(np.mean((clean-prediction)**2)),
              "choose_first_target_mean_mse":float(np.mean((clean-clean[0])**2))},
            "contractive":{"input":x.detach().tolist(),"weights":W.tolist(),"bias":b.tolist(),
              "preactivation":(W@x+b).detach().tolist(),"code":h.detach().tolist(),
              "jacobian":jac.tolist(),"analytic_jacobian":analytic.detach().tolist(),
              "jacobian_squared_frobenius":float(jac.square().sum()),
              "closed_form":float(((h*(1-h)).square()*W.square().sum(1)).sum().detach()),
              "input_delta":delta.tolist(),"actual_code_delta":actual.detach().tolist(),
              "linear_code_delta":(jac@delta).tolist()}}

def conv_examples():
    x=torch.tensor([1.,2.,3.,4.,5.],dtype=DT)
    k=torch.tensor([1.,2.,3.],dtype=DT)
    C=torch.tensor([[1.,2.,3.,0.,0.],[0.,1.,2.,3.,0.],[0.,0.,1.,2.,3.]],dtype=DT)
    u=torch.tensor([1.,2.,3.],dtype=DT)
    forward=F.conv1d(x[None,None],k[None,None]).flatten()
    transposed=F.conv_transpose1d(u[None,None],k[None,None]).flatten()
    padded=F.conv1d(F.pad(u[None,None],(2,2)),k.flip(0)[None,None]).flatten()
    adjoint=float((C@x)@u)
    pooled_input=torch.tensor([[1.,3.,2.,4.],[5.,6.,7.,8.],[9.,0.,1.,2.],[3.,4.,5.,6.]],dtype=DT)[None,None]
    pooled,indices=F.max_pool2d(pooled_input,2,2,return_indices=True)
    unpooled=F.max_unpool2d(pooled,indices,2,2,output_size=pooled_input.shape)
    repeated=F.interpolate(pooled,scale_factor=2,mode="nearest")
    # Same pooled maxima and switch locations from a different 4 x 4 input.
    altered=pooled_input.clone()
    flat=altered.flatten(); keep=set(indices.flatten().tolist())
    for i in range(flat.numel()):
        if i not in keep:flat[i]=-10.
    other,other_indices=F.max_pool2d(altered,2,2,return_indices=True)
    stride2=F.conv_transpose1d(u[None,None],k[None,None],stride=2).flatten()
    return {"convolution":{"input":x.tolist(),"kernel":k.tolist(),"matrix":C.tolist(),
             "forward":forward.tolist(),"transpose_input":u.tolist(),
             "transpose_output":transposed.tolist(),"padded_flip_output":padded.tolist(),
             "matrix_transpose_output":(C.T@u).tolist(),"C_transpose_C_x":(C.T@C@x).tolist(),
             "inner_product_Cx_u":adjoint,"inner_product_x_CTu":float(x@(C.T@u)),
             "stride2_output":stride2.tolist(),"stride2_length":len(stride2)},
            "unpooling":{"input":pooled_input[0,0].tolist(),"pooled":pooled[0,0].tolist(),
             "flat_indices":indices[0,0].tolist(),"unpooled":unpooled[0,0].tolist(),
             "nearest_repeat":repeated[0,0].tolist(),"second_input_same_maxima":altered[0,0].tolist(),
             "second_pooled":other[0,0].tolist(),"second_indices":other_indices[0,0].tolist()}}

def pretrain_flow():
    raw=np.load(OUT/"data.npz")
    x=torch.from_numpy(raw["train_x"][:1024].astype(np.float32)/255)
    y=torch.from_numpy(raw["train_y"][:128].astype(np.int64))
    torch.manual_seed(20261114)
    enc1=nn.Linear(784,64);dec1=nn.Linear(64,784)
    opt1=torch.optim.Adam(list(enc1.parameters())+list(dec1.parameters()),lr=.001)
    stage_weights={}
    def snapshot(prefix, encoder, decoder):
        for role, layer in [("encoder",encoder),("decoder",decoder)]:
            for key,value in layer.state_dict().items():
                stage_weights[prefix+"_"+role+"."+key]=value.detach().numpy().copy()
    snapshot("stage1_before",enc1,dec1)
    def l1():return F.mse_loss(torch.sigmoid(dec1(torch.relu(enc1(x)))),x)
    loss1_before=float(l1().detach())
    for step in range(80):
        ids=(torch.arange(128)+step*128)%len(x);batch=x[ids]
        loss=F.mse_loss(torch.sigmoid(dec1(torch.relu(enc1(batch)))),batch)
        opt1.zero_grad();loss.backward();opt1.step()
    loss1_after=float(l1().detach())
    snapshot("stage1_after",enc1,dec1)
    frozen_before={k:v.detach().clone() for k,v in enc1.state_dict().items()}
    for p in enc1.parameters():p.requires_grad_(False)
    features=torch.relu(enc1(x)).detach()
    enc2=nn.Linear(64,16);dec2=nn.Linear(16,64)
    opt2=torch.optim.Adam(list(enc2.parameters())+list(dec2.parameters()),lr=.001)
    snapshot("stage2_before",enc2,dec2)
    def l2():return F.mse_loss(dec2(torch.relu(enc2(features))),features)
    loss2_before=float(l2().detach())
    for step in range(80):
        ids=(torch.arange(128)+step*128)%len(x);batch=features[ids]
        loss=F.mse_loss(dec2(torch.relu(enc2(batch))),batch)
        opt2.zero_grad();loss.backward();opt2.step()
    loss2_after=float(l2().detach())
    snapshot("stage2_after",enc2,dec2)
    frozen_difference=max(float((v-frozen_before[k]).abs().max()) for k,v in enc1.state_dict().items())
    for p in enc1.parameters():p.requires_grad_(True)
    head=nn.Linear(16,10)
    classifier=nn.Sequential(enc1,nn.ReLU(),enc2,nn.ReLU(),head)
    before={k:v.detach().clone() for k,v in classifier.state_dict().items()}
    fine=torch.optim.Adam(classifier.parameters(),lr=.003)
    loss_before=float(F.cross_entropy(classifier(x[:128]),y).detach())
    for step in range(50):
        loss=F.cross_entropy(classifier(x[:128]),y)
        fine.zero_grad();loss.backward();fine.step()
    loss_after=float(F.cross_entropy(classifier(x[:128]),y).detach())
    changes={k:float((v-before[k]).abs().max()) for k,v in classifier.state_dict().items()}
    np.savez_compressed(OUT/"pretraining-flow-weights.npz", **stage_weights,
         **{"before_"+k:v.numpy() for k,v in before.items()},
         **{"after_"+k:v.detach().numpy() for k,v in classifier.state_dict().items()},
         **{"frozen_"+k:v.numpy() for k,v in frozen_before.items()})
    return {"unlabeled_samples":1024,"labeled_samples":128,
             "stage1":{"architecture":[784,64,784],"steps":80,"mse_before":loss1_before,"mse_after":loss1_after},
             "stage2":{"architecture":[64,16,64],"steps":80,"mse_before":loss2_before,"mse_after":loss2_after,
                       "first_encoder_max_parameter_change":frozen_difference},
             "fine_tuning":{"architecture":[784,64,16,10],"steps":50,"training_ce_before":loss_before,
                            "training_ce_after":loss_after,"parameter_max_changes":changes},
             "purpose":"Follow which parameters change in each stage; reconstruction targets in stage 2 are the frozen first encoder's 64-dimensional outputs."}

def run():
    result={"basic_gradient":basic_gradient(),**linear_examples(),
            **denoise_and_contractive(),**conv_examples(),"pretraining_flow":pretrain_flow()}
    (OUT/"mechanisms.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=="__main__":run()
