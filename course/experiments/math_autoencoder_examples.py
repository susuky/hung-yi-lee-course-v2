"""Recomputable Autoencoder mechanisms and one fixed denoising training run.

Run from the project root:
  .qa\\torch-env\\Scripts\\python.exe experiments\\math_autoencoder_examples.py
Plot saved results, without training:
  .venv\\Scripts\\python.exe experiments\\math_autoencoder_figures.py
"""
from pathlib import Path
import json, math
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "output" / "autoencoder"
CHECKS = []
def plain(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.detach().cpu().numpy().tolist() if isinstance(x, torch.Tensor) else x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x))
def check(name, value, expected, atol=1e-10):
    actual=np.asarray(value,dtype=float); target=np.asarray(expected,dtype=float)
    error=float(np.max(np.abs(actual-target))) if actual.size else 0.
    ok=bool(actual.shape==target.shape and np.allclose(actual,target,rtol=0,atol=atol))
    CHECKS.append({"name":name,"passed":ok,"max_absolute_error":error,"atol":atol})
    if not ok: raise AssertionError(name)

def loss_and_pca():
    x=np.array([0.,1.,1.,0.]); xhat=np.array([.1,.8,.9,.2])
    mse=float(np.mean((xhat-x)**2))
    check("original four-value MSE",mse,.025)
    u=np.array([1.,1.])/np.sqrt(2); v=np.array([1.,-1.])/np.sqrt(2)
    ts=np.array([[t,s] for t in [-3.,-1.,1.,3.] for s in [-.5,.5]])
    data=ts[:,0,None]*u+ts[:,1,None]*v
    covariance=data.T@data/len(data)
    eigenvalues,eigenvectors=np.linalg.eigh(covariance)
    code=data@u; reconstructed=code[:,None]*u
    pca_mse=float(np.mean((data-reconstructed)**2))
    minor_mse=float(np.mean((data-(data@v)[:,None]*v)**2))
    check("PCA eigenvalues",eigenvalues,[.25,5.])
    check("rank-one MSE equals discarded variance / dimension",pca_mse,.125)
    check("minor-axis retained MSE",minor_mse,2.5)
    check("rescaled latent preserves reconstruction",(3*code)[:,None]*(u/3),reconstructed)
    # Every distinct retained coordinate has one positive and one negative label.
    labels=(ts[:,1]>0).astype(int)
    best_count=sum(max(np.sum(labels[ts[:,0]==t]==0),np.sum(labels[ts[:,0]==t]==1)) for t in np.unique(ts[:,0]))
    check("best classifier using only major coordinate",best_count/len(data),.5)
    return {"four_value_mse":mse,"scale_255_mse":mse*255**2,
      "data":data,"latent_coordinates":ts,"mean":data.mean(0),"covariance":covariance,
      "eigenvalues_ascending":eigenvalues,"major_direction":u,"minor_direction":v,
      "code":code,"reconstructed":reconstructed,"major_axis_mse":pca_mse,
      "minor_axis_mse":minor_mse,"classification_labels":labels,
      "best_accuracy_from_major_code":best_count/len(data),"accuracy_from_minor_sign":1.}

def gradient_step():
    x=np.array([1.,2.])
    initial=np.array([.5,-.25,.1,1.,-2.,.2,.3]) # w1,w2,b,v1,v2,c1,c2
    def objective(q):
        z=q[:2]@x+q[2]; pred=q[3:5]*z+q[5:7]
        return np.mean((pred-x)**2)
    q=torch.tensor(initial,dtype=torch.float64,requires_grad=True)
    xt=torch.tensor(x,dtype=torch.float64)
    z=q[:2]@xt+q[2]; pred=q[3:5]*z+q[5:7]
    loss=((pred-xt)**2).mean(); loss.backward()
    manual=np.array([3.1,6.2,3.1,-.07,-.19,-.7,-1.9])
    eps=1e-6
    finite=np.array([(objective(initial+eps*np.eye(7)[i])-objective(initial-eps*np.eye(7)[i]))/(2*eps) for i in range(7)])
    check("chain rule manual/autograd",q.grad.numpy(),manual)
    check("chain rule central finite differences",finite,manual,1e-8)
    check("initial reconstruction",pred.detach().numpy(),[.3,.1])
    check("initial MSE",loss.item(),2.05)
    learning_rate=.01; updated=initial-learning_rate*manual
    new_z=updated[:2]@x+updated[2]
    new_pred=updated[3:5]*new_z+updated[5:7]
    assert objective(updated)<objective(initial)
    return {"parameter_order":["w1","w2","b_encoder","v1","v2","c1_decoder","c2_decoder"],
      "input":x,"initial_parameters":initial,"z":z.item(),"prediction":pred.detach(),
      "residual":pred.detach().numpy()-x,"loss":loss.item(),"d_loss_d_z":3.1,
      "manual_gradient":manual,"autograd_gradient":q.grad,"central_difference":finite,
      "learning_rate":learning_rate,"updated_parameters":updated,"updated_z":new_z,
      "updated_prediction":new_pred,"updated_loss":objective(updated)}

def scalar_denoising():
    clean=np.array([-1.,-1.,1.,1.]); noise=np.array([-.5,.5,-.5,.5])
    noisy=clean+noise
    a=np.mean(noisy*clean)/np.mean(noisy**2)
    identity_mse=np.mean((noisy-clean)**2)
    optimal_mse=np.mean((a*noisy-clean)**2)
    gradient_at_one=2*np.mean((noisy-clean)*noisy)
    after=.95
    check("independent zero-mean construction covariance",np.mean(clean*noise),0.)
    check("optimal scalar denoising coefficient",a,.8)
    check("scalar clean-target MSE at optimum",optimal_mse,.2)
    check("scalar clean-target gradient at a=1",gradient_at_one,.5)
    return {"clean":clean,"noise":noise,"noisy":noisy,"signal_variance":1.,
      "noise_variance":.25,"a_optimal":a,"identity_clean_target_mse":identity_mse,
      "optimal_clean_target_mse":optimal_mse,"gradient_at_a_one":gradient_at_one,
      "learning_rate":.1,"a_after_one_step":after,
      "clean_target_mse_after_one_step":np.mean((after*noisy-clean)**2),
      "noisy_target_optimal_a":1.,"noisy_target_training_mse":0.}

def factor_swap():
    mixing=np.array([[1.,1.],[1.,-1.]])
    c1=np.array([2.,-1.]); c2=np.array([-1.,2.])
    x1=mixing@c1; x2=mixing@c2
    # Basis A names content/speaker; basis B is another exactly reconstructing code.
    basis=np.array([[1.,1.],[1.,-1.]])
    mixed1=basis@c1; mixed2=basis@c2
    decoder_b=mixing@np.linalg.inv(basis)
    swapped_named=np.array([c1[0],c2[1]])
    swapped_mixed=np.array([mixed1[0],mixed2[1]])
    expected=mixing@swapped_named; actual=decoder_b@swapped_mixed
    check("both latent bases reconstruct source A",decoder_b@mixed1,x1)
    check("both latent bases reconstruct source B",decoder_b@mixed2,x2)
    check("named factor swap output",expected,[4.,0.])
    check("mixed coordinate swap output",actual,[1.,-3.])
    return {"mixing_matrix":mixing,"source_factors":c1,"target_factors":c2,
      "source_observation":x1,"target_observation":x2,"basis_change":basis,
      "mixed_source_code":mixed1,"mixed_target_code":mixed2,
      "named_swap_output":expected,"mixed_coordinate_swap_output":actual,
      "factors_after_mixed_swap":np.linalg.solve(mixing,actual)}

def vector_quantization():
    z=torch.tensor([.9,.2],dtype=torch.float64,requires_grad=True)
    embedding=torch.tensor([[-1.,0.],[1.,0.],[0.,1.]],dtype=torch.float64,requires_grad=True)
    w=torch.eye(2,dtype=torch.float64,requires_grad=True)
    bias=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    target=torch.tensor([.8,.4],dtype=torch.float64)
    distances=((embedding-z)**2).sum(1)
    selected=int(distances.argmin())
    e=embedding[selected]
    q=z+(e-z).detach()
    prediction=w@q+bias
    rec=.5*((prediction-target)**2).sum()
    codebook=((z.detach()-e)**2).sum()
    commitment=.25*((z-e.detach())**2).sum()
    rec_grads=torch.autograd.grad(rec,[z,embedding],retain_graph=True,allow_unused=True)
    loss=rec+codebook+commitment
    loss.backward()
    check("nearest-code squared distances",distances.detach().numpy(),[3.65,.05,1.45])
    check("VQ forward code",q.detach().numpy(),[1.,0.])
    check("VQ loss terms",[rec.item(),codebook.item(),commitment.item()],[.1,.05,.0125])
    check("VQ encoder surrogate plus commitment gradient",z.grad.numpy(),[.15,-.3])
    check("VQ codebook-only gradient",embedding.grad.numpy(),[[0.,0.],[.2,-.4],[0.,0.]])
    check("VQ decoder weight gradient",w.grad.numpy(),[[.2,0.],[-.4,0.]])
    check("VQ reconstruction straight-through gradient",rec_grads[0].detach().numpy(),[.2,-.4])
    assert rec_grads[1] is None
    # Re-evaluating a hard nearest-code forward map gives a locally constant rec loss.
    en=embedding.detach().numpy(); xn=target.numpy()
    def hard_rec(zn):
        candidate=en[np.argmin(np.sum((en-zn)**2,axis=1))]
        return .5*np.sum((candidate-xn)**2)
    eps=1e-6; zn=z.detach().numpy()
    actual_finite=np.array([(hard_rec(zn+eps*np.eye(2)[i])-hard_rec(zn-eps*np.eye(2)[i]))/(2*eps) for i in range(2)])
    check("hard quantizer forward finite difference",actual_finite,[0.,0.])
    return {"encoder_output":z.detach(),"codebook":embedding.detach(),"squared_distances":distances.detach(),
      "selected_zero_based":selected,"selected_one_based":selected+1,"decoder_input":q.detach(),
      "target":target,"prediction":prediction.detach(),"reconstruction_loss":rec.item(),
      "codebook_loss":codebook.item(),"commitment_loss":commitment.item(),"total_loss":loss.item(),
      "encoder_gradient":z.grad,"codebook_gradient":embedding.grad,"decoder_weight_gradient":w.grad,
      "decoder_bias_gradient":bias.grad,"straight_through_reconstruction_gradient":rec_grads[0],
      "hard_forward_finite_difference":actual_finite,"reconstruction_gradient_to_codebook":None,
      "gradient_convention":"sum-squared codebook and commitment; one-half sum-squared reconstruction; beta=0.25"}

def rates_and_sampling():
    z=-1+(np.arange(256)+.5)*2/256
    quantization=[]
    for bits in [1,2,3,4]:
        k=2**bits; index=np.floor((z+1)*k/2).astype(int)
        zhat=-1+(index+.5)*2/k
        latent_mse=float(np.mean((z-zhat)**2))
        decoded_mse=float(np.mean((np.stack([z,2*z],1)-np.stack([zhat,2*zhat],1))**2))
        check("uniform quantization exact finite-grid MSE "+str(bits),latent_mse,1/(3*k*k)-1/(3*256*256))
        check("decoder scales quantization distortion "+str(bits),decoded_mse,2.5*latent_mse)
        quantization.append({"bits_per_latent":bits,"K":k,"latent_mse":latent_mse,"decoded_pixel_mse":decoded_mse})
    diagonal=np.eye(3); block=np.array([[0.,0.,0.],[1.,1.,0.],[1.,1.,0.]])
    query=np.array([-1.,-.5,0.,.5,1.])
    generated=np.stack([((1-t)/2)*diagonal+((1+t)/2)*block for t in query])
    check("decoder matches first observed code",generated[0],diagonal)
    check("decoder matches second observed code",generated[-1],block)
    midpoint_distance=min(np.mean((generated[2]-diagonal)**2),np.mean((generated[2]-block)**2))
    check("midpoint distance to either legal pattern",midpoint_distance,5/36)
    return {"quantization":quantization,"image_shape":[64,64,3],"image_uint8_bits":64*64*3*8,
      "latent_grid":[16,16],"codebook_size":512,"bits_per_code":9,"fixed_length_index_bits":16*16*9,
      "raw_over_index_ratio":(64*64*3*8)/(16*16*9),
      "bit_accounting":"per-image index payload; shared model/codebook and file headers excluded",
      "decoder_query_codes":query,"decoder_generated_patterns":generated,
      "midpoint_mse_to_nearest_observed_pattern":midpoint_distance}

def anomaly_and_threshold():
    candidates=np.array([[.5,.1],[.5,2.],[8.,0.]])
    reconstruction=candidates.copy(); reconstruction[:,1]=0
    scores=np.mean((candidates-reconstruction)**2,axis=1)
    latent_nearest_distance=np.min(np.abs(candidates[:,0,None]-np.arange(-2,3)[None,:]),axis=1)
    check("projection anomaly scores",scores,[.005,2.,0.])
    check("latent support nearest distances",latent_nearest_distance,[.5,.5,6.])
    calibration=np.arange(1,101)/100
    tau=float(np.quantile(calibration,.99,method="linear"))
    flags=int(np.sum(calibration>tau)); shifted_flags=int(np.sum((2*calibration)>tau))
    tied=np.r_[np.repeat(.1,90),np.repeat(.2,10)]
    tied_tau=float(np.quantile(tied,.99,method="linear"))
    check("99th quantile linear interpolation",tau,.9901)
    check("calibration strict-exceed count",flags,1)
    check("shifted strict-exceed count",shifted_flags,51)
    normal=np.array([.1,.2,.3,.4,.5,.6]); anomaly=np.array([.35,.65,.9,1.2])
    operating=[]
    for threshold in [.3,.5,.8]:
        fp=int(np.sum(normal>threshold)); tp=int(np.sum(anomaly>threshold))
        fn=len(anomaly)-tp; tn=len(normal)-fp
        operating.append({"threshold":threshold,"TP":tp,"FP":fp,"FN":fn,"TN":tn,
          "precision":tp/(tp+fp),"recall":tp/len(anomaly),"cost_FP1_FN5":fp+5*fn})
    check("operating-point counts",[[r[k] for k in ["TP","FP","FN","TN"]] for r in operating],[[4,3,0,3],[3,1,1,5],[2,0,2,6]])
    return {"candidate_names":["near training strip","off learned line","far along learned line"],
      "candidates":candidates,"reconstruction":reconstruction,"reconstruction_mse":scores,
      "identity_model_mse":[0.,0.,0.],"latent_nearest_training_distance":latent_nearest_distance,
      "training_latent_values":np.arange(-2,3),"threshold":.02,"reconstruction_flags":scores>.02,
      "calibration_scores":calibration,"quantile":.99,"quantile_method":"linear","calibration_threshold":tau,
      "calibration_strict_above":flags,"calibration_total":100,
      "doubled_distribution_strict_above":shifted_flags,
      "tie_threshold":tied_tau,"tie_strict_above":int(np.sum(tied>tied_tau)),
      "tie_greater_or_equal":int(np.sum(tied>=tied_tau)),
      "normal_test_scores":normal,"anomaly_test_scores":anomaly,"operating_points":operating}

class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(9,16),nn.Tanh(),nn.Linear(16,2))
        self.decoder=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,9),nn.Sigmoid())
    def forward(self,x): return self.decoder(self.encoder(x))

def denoising_training():
    seed=20261110; torch.set_num_threads(2); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    patterns=np.stack([np.eye(3).reshape(-1),np.array([[0.,0.,0.],[1.,1.,0.],[1.,1.,0.]]).reshape(-1)])
    def data(n, data_seed):
        rng=np.random.default_rng(data_seed); labels=rng.integers(0,2,n)
        amplitudes=rng.uniform(.3,1.,n)
        return amplitudes[:,None]*patterns[labels],labels,amplitudes
    train,train_labels,train_amplitudes=data(512,seed+1)
    test,test_labels,test_amplitudes=data(256,seed+2)
    test_noise=np.random.default_rng(seed+3).normal(0,.2,test.shape)
    noisy_test=test+test_noise
    xt=torch.tensor(train,dtype=torch.float64)
    target=torch.tensor(test,dtype=torch.float64)
    fixed_input=torch.tensor(noisy_test,dtype=torch.float64)
    model=TinyDenoiser().double()
    opt=torch.optim.Adam(model.parameters(),lr=.015)
    batches=torch.Generator().manual_seed(seed+4)
    noise_generator=torch.Generator().manual_seed(seed+5)
    history=[]
    for step in range(801):
        if step%40==0:
            with torch.no_grad():
                val_mse=float(((model(fixed_input)-target)**2).mean())
                clean_mse=float(((model(xt)-xt)**2).mean())
            history.append({"step":step,"clean_train_mse":clean_mse,"noisy_validation_mse":val_mse})
        if step==800: break
        index=torch.randint(len(xt),(64,),generator=batches)
        clean=xt[index]
        noisy=clean+.2*torch.randn(clean.shape,dtype=torch.float64,generator=noise_generator)
        opt.zero_grad()
        loss=((model(noisy)-clean)**2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        pred=model(fixed_input).numpy()
        clean_prediction=model(target).numpy()
        codes=model.encoder(target).numpy()
    weights={name:p.detach().numpy() for name,p in model.state_dict().items()}
    weights_path=OUT/"denoiser-weights.npz"; np.savez_compressed(weights_path,**weights)
    restored=TinyDenoiser().double()
    with np.load(weights_path,allow_pickle=False) as saved:
        restored.load_state_dict({name:torch.tensor(saved[name],dtype=torch.float64) for name in restored.state_dict()})
    with torch.no_grad(): reloaded=restored(fixed_input).numpy()
    check("saved-weight reload predictions",reloaded,pred,0.)
    input_mse=float(np.mean((noisy_test-test)**2)); output_mse=float(np.mean((pred-test)**2))
    assert output_mse < input_mse
    display_indices=np.r_[np.flatnonzero(test_labels==0)[:3],np.flatnonzero(test_labels==1)[:3]]
    data_path=OUT/"denoiser-data.npz"
    np.savez_compressed(data_path,train_clean=train,train_labels=train_labels,train_amplitudes=train_amplitudes,
      validation_clean=test,validation_labels=test_labels,validation_amplitudes=test_amplitudes,
      validation_noise=test_noise,validation_noisy=noisy_test,validation_prediction=pred,
      validation_clean_prediction=clean_prediction,validation_codes=codes,display_indices=display_indices)
    return {"seed":seed,"train_seed":seed+1,"validation_seed":seed+2,"validation_noise_seed":seed+3,
      "training_examples":512,"validation_examples":256,"signal":"two 3x3 patterns; amplitude Uniform(0.3,1)",
      "noise":"independent Gaussian standard deviation 0.2; no clipping",
      "architecture":[9,16,2,16,9],"activations":["Tanh","linear","Tanh","Sigmoid"],
      "parameter_count":sum(p.numel() for p in model.parameters()),"dtype":"float64","optimizer":"Adam",
      "learning_rate":.015,"batch_size":64,"updates":800,"selection":"fixed 800 updates; validation not used for checkpoint selection",
      "validation_input_mse":input_mse,"validation_output_mse":output_mse,
      "validation_clean_input_mse":float(np.mean((clean_prediction-test)**2)),
      "history":history,"display_indices":display_indices,
      "display_clean":test[display_indices],"display_noisy":noisy_test[display_indices],
      "display_reconstruction":pred[display_indices],
      "weights_path":weights_path.relative_to(ROOT).as_posix(),
      "data_path":data_path.relative_to(ROOT).as_posix(),
      "torch_version":torch.__version__,"numpy_version":np.__version__}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result={"lesson_id":"autoencoder-anomaly","created_at":"2026-11-10",
      "mechanisms":{"loss_and_pca":loss_and_pca(),"gradient_step":gradient_step(),
        "scalar_denoising":scalar_denoising(),"factor_swap":factor_swap(),
        "vector_quantization":vector_quantization(),"rates_and_sampling":rates_and_sampling(),
        "anomaly_and_threshold":anomaly_and_threshold(),"denoising_training":denoising_training()},
      "checks":CHECKS}
    path=OUT/"results.json"
    path.write_text(json.dumps(result,default=plain,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"result":path.relative_to(ROOT).as_posix(),
      "mechanisms":len(result["mechanisms"]),"checks":len(CHECKS),
      "training_updates":800,"validation_input_mse":result["mechanisms"]["denoising_training"]["validation_input_mse"],
      "validation_output_mse":result["mechanisms"]["denoising_training"]["validation_output_mse"]}),flush=True)
if __name__=="__main__": main()
