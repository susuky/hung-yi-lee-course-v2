"""ML2021 HW6: executable GAN update, state, and small-image examples."""
from __future__ import annotations
import ast,copy,io,json,math,platform,tarfile,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/gan-workshop"
FIG=ROOT/"assets/experiments/gan-workshop"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
CHECKS=[]
def check(name,condition,details=None):
    ok=bool(condition)
    CHECKS.append({"name":name,"passed":ok,"details":details})
    if not ok:raise AssertionError((name,details))
def number(x):return float(x.detach()) if isinstance(x,torch.Tensor) else float(x)
def count_params(model):return sum(p.numel() for p in model.parameters())
def state_difference(a,b):
    return max((number((a[k].to(torch.float64)-b[k].to(torch.float64)).abs().max()) for k in a),default=0.)
def grad_vector(model):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in model.parameters()])
def bn_counts(model):
    return [int(m.num_batches_tracked) for m in model.modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d))]
def requires_grad(model,enabled):
    for p in model.parameters():p.requires_grad_(enabled)
def weights_init(m):
    # Match the original notebook: Linear and Conv biases keep their defaults.
    if "Conv" in m.__class__.__name__:nn.init.normal_(m.weight,0.,.02)
    elif "BatchNorm" in m.__class__.__name__:
        nn.init.normal_(m.weight,1.,.02);nn.init.zeros_(m.bias)

class Generator(nn.Module):
    def __init__(self,in_dim=100,dim=8):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.ConvTranspose2d(a,b,5,2,2,output_padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
        self.l1=nn.Sequential(nn.Linear(in_dim,dim*8*4*4,bias=False),nn.BatchNorm1d(dim*8*4*4),nn.ReLU())
        self.l2_5=nn.Sequential(block(dim*8,dim*4),block(dim*4,dim*2),block(dim*2,dim),nn.ConvTranspose2d(dim,3,5,2,2,output_padding=1),nn.Tanh())
        self.apply(weights_init)
    def forward(self,z):
        y=self.l1(z)
        return self.l2_5(y.reshape(y.shape[0],-1,4,4))

class Discriminator(nn.Module):
    def __init__(self,in_dim=3,dim=8,batch_norm=False,sigmoid=False):
        super().__init__()
        def block(a,b):
            layers=[nn.Conv2d(a,b,5,2,2)]
            if batch_norm:layers.append(nn.BatchNorm2d(b))
            layers.append(nn.LeakyReLU(.2))
            return nn.Sequential(*layers)
        layers=[nn.Conv2d(in_dim,dim,5,2,2),nn.LeakyReLU(.2),block(dim,dim*2),block(dim*2,dim*4),block(dim*4,dim*8),nn.Conv2d(dim*8,1,4)]
        if sigmoid:layers.append(nn.Sigmoid())
        self.ls=nn.Sequential(*layers);self.apply(weights_init)
    def forward(self,x):return self.ls(x).reshape(-1)

def read_images(paths):
    rows=[]
    for path in paths:
        with Image.open(ROOT/path) as im:
            arr=np.asarray(im.convert("RGB").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        rows.append(torch.from_numpy(arr.copy()).permute(2,0,1)*2-1)
    return torch.stack(rows)

@torch.no_grad()
def generate(model,z,batch_size=64):
    old=model.training;model.eval()
    try:return torch.cat([model(v).cpu() for v in z.split(batch_size)])
    finally:model.train(old)

def gradient_penalty(critic,real,fake,alpha,create_graph=True):
    mixed=(alpha*real.detach()+(1-alpha)*fake.detach()).requires_grad_(True)
    score=critic(mixed)
    grad=torch.autograd.grad(score,mixed,torch.ones_like(score),create_graph=create_graph)[0]
    norms=grad.flatten(1).norm(2,dim=1)
    return ((norms-1)**2).mean(),norms

def make_optimizers(G,D,mode):
    if mode=="clip":
        return (torch.optim.RMSprop(G.parameters(),lr=5e-5),torch.optim.RMSprop(D.parameters(),lr=5e-5))
    lr,betas=(2e-4,(.5,.999)) if mode=="bce" else (1e-4,(0.,.9))
    return (torch.optim.Adam(G.parameters(),lr=lr,betas=betas),torch.optim.Adam(D.parameters(),lr=lr,betas=betas))

def train_step(G,D,opt_G,opt_D,real,z_d,z_g,mode,alpha,update_generator=True):
    """D has no batch normalization in the three controlled training arms."""
    G.train();D.train();requires_grad(D,True)
    opt_D.zero_grad(set_to_none=True);opt_G.zero_grad(set_to_none=True)
    with torch.no_grad():fake=G(z_d)
    score_real,score_fake=D(real),D(fake)
    gp=torch.zeros((),device=real.device);norms=None
    if mode=="bce":
        loss_D=.5*(F.binary_cross_entropy_with_logits(score_real,torch.ones_like(score_real))+F.binary_cross_entropy_with_logits(score_fake,torch.zeros_like(score_fake)))
    else:
        loss_D=score_fake.mean()-score_real.mean()
        if mode=="gp":
            gp,norms=gradient_penalty(D,real,fake,alpha)
            loss_D=loss_D+10*gp
    loss_D.backward();opt_D.step()
    if mode=="clip":
        with torch.no_grad():
            for p in D.parameters():p.clamp_(-.01,.01)
    loss_G=None
    if update_generator:
        requires_grad(D,False)
        try:
            opt_G.zero_grad(set_to_none=True)
            scores=D(G(z_g))
            loss_G=F.binary_cross_entropy_with_logits(scores,torch.ones_like(scores)) if mode=="bce" else -scores.mean()
            loss_G.backward();opt_G.step()
        finally:requires_grad(D,True)
    return {"loss_D":number(loss_D),"loss_G":None if loss_G is None else number(loss_G),"gp":number(gp),"grad_norm_mean":None if norms is None else number(norms.mean()),"real_score_mean":number(score_real.mean()),"fake_score_mean":number(score_fake.mean()),"D_parameter_abs_max":max(number(p.abs().max()) for p in D.parameters())}

def source_shape_probe():
    notebook=json.loads((ROOT/"sources/code/ml2021-hw06.ipynb").read_text(encoding="utf-8"))
    text="".join(notebook["cells"][19]["source"])
    tree=ast.parse(text);nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    ns={"torch":torch,"nn":nn}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"HW06.ipynb:cell19","exec"),ns)
    torch.manual_seed(2021);source_G=ns["Generator"](100)
    torch.manual_seed(2021);ours_G=Generator(100,64)
    torch.manual_seed(2022);source_D=ns["Discriminator"](3)
    torch.manual_seed(2022);ours_D=Discriminator(3,64,True,True)
    diff_G=state_difference(source_G.state_dict(),ours_G.state_dict())
    diff_D=state_difference(source_D.state_dict(),ours_D.state_dict())
    check("full generator equals original class initialization",diff_G==0)
    check("full discriminator equals original class initialization",diff_D==0)
    shapes=[];handles=[]
    for name,module in [("l1",ours_G.l1),*[(f"l2_5.{i}",m) for i,m in enumerate(ours_G.l2_5)]]:
        handles.append(module.register_forward_hook(lambda m,a,b,n=name:shapes.append({"layer":n,"output":list(b.shape)})))
    ours_G.eval();ours_D.eval()
    with torch.no_grad():generated=ours_G(torch.randn(2,100));scores=ours_D(generated)
    for h in handles:h.remove()
    check("original generator output shape",list(generated.shape)==[2,3,64,64])
    check("original discriminator output shape",list(scores.shape)==[2])
    small_G=Generator();small_D=Discriminator()
    check("full G parameter count",count_params(ours_G)==5142083)
    check("full D parameter count",count_params(ours_D)==4316545)
    check("small G parameter count",count_params(small_G)==172363)
    check("small no-BN D parameter count",count_params(small_D)==68945)
    return {"notebook":"sources/code/ml2021-hw06.ipynb","cell":19,"full":{"G_parameters":count_params(ours_G),"D_parameters":count_params(ours_D),"base_channels":64},"small":{"G_parameters":count_params(small_G),"D_parameters":count_params(small_D),"base_channels":8,"D_batch_norm":False},"generator_shapes":shapes,"class_state_difference":{"G":diff_G,"D":diff_D},"transpose_formula":"(H-1)*2 - 2*2 + (5-1) + 1 + 1 = 2*H","source_epoch":{"images":71314,"batch_size":64,"batches":1115,"tail":18,"epochs":1,"last_loss_D":.6534,"last_loss_G":1.6622}}

def scalar_loss_probe():
    real=torch.tensor([2.,-1.],dtype=torch.float64,requires_grad=True)
    fake=torch.tensor([-2.,1.],dtype=torch.float64,requires_grad=True)
    d=.5*(F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+F.binary_cross_entropy_with_logits(fake,torch.zeros_like(fake)))
    gr,gf=torch.autograd.grad(d,(real,fake))
    expected_r=(real.sigmoid()-1)/4;expected_f=fake.sigmoid()/4
    check("BCE real derivative denominator 2B",torch.allclose(gr,expected_r))
    check("BCE fake derivative denominator 2B",torch.allclose(gf,expected_f))
    source_d=.5*(F.binary_cross_entropy(real.sigmoid(),torch.ones_like(real))+F.binary_cross_entropy(fake.sigmoid(),torch.zeros_like(fake)))
    check("BCE and logits losses agree",abs(number(d-source_d))<1e-12)
    g=F.binary_cross_entropy_with_logits(fake,torch.ones_like(fake))
    table=[]
    for value in [-10.,-2.,0.,2.,10.]:
        a=torch.tensor(value,dtype=torch.float64,requires_grad=True)
        non_sat=F.softplus(-a)
        minimax=-F.softplus(a)
        table.append({"logit":value,"probability":number(a.sigmoid()),"non_saturating_loss":number(non_sat),"minimax_loss":number(minimax),"non_saturating_grad":number(torch.autograd.grad(non_sat,a,retain_graph=True)[0]),"minimax_grad":number(torch.autograd.grad(minimax,a)[0])})
    real_c=torch.tensor([3.,5.]);fake_c=torch.tensor([-1.,2.])
    rows=[{"shift":c,"critic_loss":number((fake_c+c).mean()-(real_c+c).mean()),"generator_loss":number(-(fake_c+c).mean())} for c in [0.,10.]]
    check("critic offset cancels",rows[0]["critic_loss"]==rows[1]["critic_loss"])
    return {"D_loss":number(d),"G_non_saturating_loss":number(g),"real_logits":real.tolist(),"fake_logits":fake.tolist(),"D_real_logit_grad":gr.tolist(),"D_fake_logit_grad":gf.tolist(),"generator_gradient_table":table,"critic_offset_example":rows,"n_critic5":{"original_steps_modulo":[i+1 for i in range(20) if i%5==0],"completed_five_step_cycles":[i for i in range(1,21) if i%5==0]}}

def gradient_and_state_probe(real):
    torch.manual_seed(303);G=Generator();D=Discriminator(batch_norm=True)
    z_d=torch.randn(4,100);z_g=torch.randn(4,100);x=real[:4]
    start_G,start_D=copy.deepcopy(G),copy.deepcopy(D)
    optD=torch.optim.SGD(D.parameters(),lr=.001)
    G.zero_grad(set_to_none=True);D.zero_grad(set_to_none=True)
    fake=G(z_d)
    loss_D=.5*(F.binary_cross_entropy_with_logits(D(x),torch.ones(4))+F.binary_cross_entropy_with_logits(D(fake.detach()),torch.zeros(4)))
    loss_D.backward();optD.step()
    after_D={"G_BN_counts":bn_counts(G),"D_BN_counts":bn_counts(D),"G_has_grad":any(p.grad is not None for p in G.parameters())}
    check("detach blocks G gradient during D phase",not after_D["G_has_grad"])
    check("D phase G BN updates once",after_D["G_BN_counts"]==[1]*4)
    check("D phase D BN updates twice",after_D["D_BN_counts"]==[2]*3)
    baseG,baseD=copy.deepcopy(G),copy.deepcopy(D)
    variants={};vectors={}
    for label,freeze,evaluation in [("original",False,False),("freeze_D_parameters",True,False),("freeze_D_and_eval",True,True)]:
        g,d=copy.deepcopy(baseG),copy.deepcopy(baseD)
        g.zero_grad(set_to_none=True);d.zero_grad(set_to_none=True)
        requires_grad(d,not freeze);d.train(not evaluation)
        loss=F.binary_cross_entropy_with_logits(d(g(z_g)),torch.ones(4))
        loss.backward();vectors[label]=grad_vector(g).detach()
        variants[label]={"loss_G":number(loss),"G_grad_norm":number(vectors[label].norm()),"D_has_grad":any(p.grad is not None for p in d.parameters()),"G_BN_counts":bn_counts(g),"D_BN_counts":bn_counts(d)}
    maxdiff=number((vectors["original"]-vectors["freeze_D_parameters"]).abs().max())
    evaldiff=number((vectors["original"]-vectors["freeze_D_and_eval"]).norm())
    check("freezing D preserves G gradient in same mode",maxdiff==0.)
    check("frozen D gets no G-phase parameter gradient",not variants["freeze_D_parameters"]["D_has_grad"])
    check("original G-phase allocates D gradients",variants["original"]["D_has_grad"])
    check("full cycle G BN twice D BN three times",variants["original"]["G_BN_counts"]==[2]*4 and variants["original"]["D_BN_counts"]==[3]*3)
    check("D eval changes G gradient",evaldiff>1e-6)
    no_grad_G=copy.deepcopy(start_G);detach_G=copy.deepcopy(start_G);eval_G=copy.deepcopy(start_G).eval()
    with torch.no_grad():a=no_grad_G(z_d);c=eval_G(z_d)
    b=detach_G(z_d).detach()
    check("no_grad still updates training BN",bn_counts(no_grad_G)==[1]*4)
    check("no_grad and detach same forward state",state_difference(no_grad_G.state_dict(),detach_G.state_dict())==0.)
    check("eval skips BN counter updates",bn_counts(eval_G)==[0]*4)
    try:copy.deepcopy(start_G).train()(z_d[:1])
    except ValueError as e:batch1_error=str(e)
    else:batch1_error=None
    check("training BN1d rejects batch one",batch1_error is not None)
    return {"after_D":after_D,"G_phase_variants":variants,"G_grad_original_vs_frozen_max_abs":maxdiff,"G_grad_original_vs_eval_L2":evaldiff,"no_grad_vs_detach_output_max_abs":number((a-b).abs().max()),"train_vs_eval_output_max_abs":number((a-c).abs().max()),"batch1_training_error":batch1_error,"G_eval_batch1_shape":list(eval_G(z_d[:1]).shape)}

def penalty_and_spectral_probe():
    class LinearCritic(nn.Module):
        def __init__(self):
            super().__init__();self.weight=nn.Parameter(torch.tensor([3.,4.],dtype=torch.float64))
        def forward(self,x):return x.flatten(1)@self.weight
    c=LinearCritic()
    real=torch.tensor([[[[1.]],[[2.]]],[[[3.]],[[4.]]]],dtype=torch.float64)
    fake=-real;alpha=torch.tensor([.25,.75],dtype=torch.float64).reshape(2,1,1,1)
    penalty,norms=gradient_penalty(c,real,fake,alpha)
    derivative=torch.autograd.grad(10*penalty,c.weight)[0]
    check("linear critic gradient norm five",torch.allclose(norms,torch.tensor([5.,5.],dtype=torch.float64)))
    check("GP example penalty 16",number(penalty)==16.)
    check("GP lambda10 derivative",torch.allclose(derivative,torch.tensor([48.,64.],dtype=torch.float64)))
    p_no_graph,_=gradient_penalty(c,real,fake,alpha,False)
    check("create_graph false removes penalty weight gradient",not p_no_graph.requires_grad)
    bn=nn.BatchNorm1d(1,affine=False,track_running_stats=False,dtype=torch.float64)
    values=torch.tensor([[0.],[1.],[3.]],dtype=torch.float64,requires_grad=True)
    jac=torch.autograd.functional.jacobian(lambda v:bn(v).reshape(-1),values).squeeze(-1)
    summed=torch.autograd.grad(bn(values),values,torch.ones_like(values))[0].flatten()
    check("BN output depends on other examples",number((jac-torch.diag(jac.diag())).abs().max())>.01)
    check("BN summed gradient differs from per-example diagonal",number((summed-jac.diag()).abs().max())>.01)
    conv=nn.Conv1d(1,1,2,bias=False,dtype=torch.float64)
    with torch.no_grad():conv.weight.fill_(1.)
    conv=nn.utils.parametrizations.spectral_norm(conv,n_power_iterations=5).eval()
    kernel=conv.weight.detach().reshape(-1)
    matrix=torch.zeros((2,3),dtype=torch.float64);matrix[0,:2]=kernel;matrix[1,1:]=kernel
    _,s,vh=torch.linalg.svd(matrix)
    vector=vh[0]
    gain=number(conv(vector.reshape(1,1,3)).norm()/vector.norm())
    check("flattened SN kernel norm one",abs(number(kernel.norm())-1)<1e-12)
    check("overlapping convolution operator norm sqrt(1.5)",abs(number(s[0])-math.sqrt(1.5))<1e-12)
    check("convolution achieves displayed gain",abs(gain-math.sqrt(1.5))<1e-12)
    return {"GP_linear":{"weights":[3,4],"norms":norms.tolist(),"penalty":number(penalty),"lambda":10,"weighted_penalty":number(10*penalty),"weighted_gradient":derivative.tolist(),"without_create_graph_requires_grad":p_no_graph.requires_grad},"BN_coupling":{"inputs":values.flatten().tolist(),"jacobian":jac.tolist(),"diagonal":jac.diag().tolist(),"gradient_of_sum":summed.tolist()},"spectral_convolution":{"kernel":kernel.tolist(),"flattened_norm":number(kernel.norm()),"spatial_matrix":matrix.tolist(),"spatial_singular_values":s.tolist(),"unit_input":vector.tolist(),"actual_conv_gain":gain}}

def metric_probe():
    a=np.array([-1.,-1.,1.,1.]);b=np.array([-math.sqrt(2),0.,0.,math.sqrt(2)])
    def moments(x):return {"mean":float(x.mean()),"unbiased_variance":float(x.var(ddof=1))}
    ma,mb=moments(a),moments(b)
    value=(ma["mean"]-mb["mean"])**2+(math.sqrt(ma["unbiased_variance"])-math.sqrt(mb["unbiased_variance"]))**2
    check("different one-dimensional supports same Gaussian moments",value<1e-28 and set(a)!=set(b))
    return {"feature_values_A":a.tolist(),"feature_values_B":b.tolist(),"moments_A":ma,"moments_B":mb,"one_dimensional_gaussian_moment_distance":value,"feature_definition":"one-dimensional teaching data; no Inception features","AFD_example":{"detected":143,"images":1000,"rate":143/1000}}

def tile(images,columns=4,gap=2):
    data=((images.detach().cpu().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).numpy()
    rows=math.ceil(len(data)/columns)
    canvas=Image.new("RGB",(columns*64+(columns-1)*gap,rows*64+(rows-1)*gap),(245,245,245))
    for i,array in enumerate(data):canvas.paste(Image.fromarray(array),(i%columns*(64+gap),i//columns*(64+gap)))
    return canvas

def save_figure(fig,name):
    buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=150,bbox_inches="tight");plt.close(fig);buffer.seek(0)
    im=Image.open(buffer).convert("RGB");path=FIG/(name+".webp");im.save(path,quality=92)
    return path.relative_to(ROOT).as_posix()

def image_metrics(G,D,z,train,monitor):
    fake=generate(G,z)
    flat=fake.flatten(1).double();reference=train.flatten(1).double();held=monitor.flatten(1).double()
    def nearest(x):
        distances=(x.square().sum(1)[:,None]+reference.square().sum(1)[None,:]-2*x@reference.T).clamp_min(0)/reference.shape[1]
        return distances.min(1)
    values,indices=nearest(flat);held_values,_=nearest(held)
    diversity=number(torch.pdist(flat).square().mean()/flat.shape[1])
    held_diversity=number(torch.pdist(held).square().mean()/held.shape[1])
    with torch.no_grad():real_score=D(monitor).mean();fake_score=D(fake).mean()
    return {"fake_pixel_min":number(fake.min()),"fake_pixel_max":number(fake.max()),"fake_mean":number(fake.mean()),"fake_std":number(fake.std(unbiased=False)),"fake_pairwise_pixel_MSE":diversity,"monitor_pairwise_pixel_MSE":held_diversity,"fake_nearest_train_MSE_mean":number(values.mean()),"monitor_nearest_train_MSE_mean":number(held_values.mean()),"first_8_fake_nearest_train_indices":indices[:8].tolist(),"first_8_fake_nearest_train_MSE":values[:8].tolist(),"monitor_score_mean":number(real_score),"fake_score_mean":number(fake_score),"metric_domain":"normalized RGB pixels [-1,1], not Inception features"}

def train_three_arms(train,monitor,steps=240,batch_size=16):
    torch.manual_seed(2021);initial_G=Generator();initial_D=Discriminator()
    initial_G_state=copy.deepcopy(initial_G.state_dict());initial_D_state=copy.deepcopy(initial_D.state_dict())
    rng=torch.Generator().manual_seed(202106)
    batches=torch.randint(len(train),(steps,batch_size),generator=rng)
    z_d=torch.randn(steps,batch_size,100,generator=rng);z_g=torch.randn(steps,batch_size,100,generator=rng)
    alphas=torch.rand(steps,batch_size,1,1,1,generator=rng)
    fixed=torch.randn(16,100,generator=torch.Generator().manual_seed(6001))
    monitoring_noise=torch.randn(64,100,generator=torch.Generator().manual_seed(6002))
    history={};snapshots={};models={};arm_results={}
    for mode in ["bce","clip","gp"]:
        G,D=Generator(),Discriminator();G.load_state_dict(initial_G_state);D.load_state_dict(initial_D_state)
        opt_G,opt_D=make_optimizers(G,D,mode)
        check(mode+" shares initial G",state_difference(G.state_dict(),initial_G_state)==0.)
        check(mode+" shares initial D",state_difference(D.state_dict(),initial_D_state)==0.)
        snapshots[mode]={0:generate(G,fixed)}
        rows=[];started=time.perf_counter()
        for step in range(steps):
            row=train_step(G,D,opt_G,opt_D,train[batches[step]],z_d[step],z_g[step],mode,alphas[step])
            row["D_updates"]=step+1;row["G_updates"]=step+1
            rows.append(row)
            if step+1 in [80,160,steps]:
                snapshots[mode][step+1]=generate(G,fixed)
                print(json.dumps({"phase":"train","mode":mode,"update":step+1,"loss_D":row["loss_D"],"loss_G":row["loss_G"],"elapsed_seconds":time.perf_counter()-started}),flush=True)
        elapsed=time.perf_counter()-started
        check(mode+" finite training losses",all(math.isfinite(r[k]) for r in rows for k in ["loss_D","loss_G","gp"]))
        check(mode+" G training BN counters include two forwards",bn_counts(G)==[2*steps]*4)
        check(mode+" no critic BN",bn_counts(D)==[])
        if mode=="clip":check("all clip parameters within .01",max(number(p.abs().max()) for p in D.parameters())<=.010000001)
        metrics=image_metrics(G,D,monitoring_noise,train,monitor)
        history[mode]=rows;models[mode]=(G,D,opt_G,opt_D)
        checkpoint={"G":G.state_dict(),"D":D.state_dict(),"optimizer_G":opt_G.state_dict(),"optimizer_D":opt_D.state_dict(),"D_updates":steps,"G_updates":steps,"config":{"mode":mode,"z_dim":100,"base_channels":8,"D_batch_norm":False,"batch_size":batch_size},"rng_state":torch.get_rng_state(),"batch_indices":batches}
        path=OUT/(mode+"-final.pt");torch.save(checkpoint,path)
        arm_results[mode]={"updates_D":steps,"updates_G":steps,"images_seen_by_D":steps*batch_size,"elapsed_seconds":elapsed,"last_record":rows[-1],"diagnostics":metrics,"checkpoint":path.relative_to(ROOT).as_posix(),"selection":"fixed final update; no selection using monitor images","hyperparameters":{"optimizer":"RMSprop" if mode=="clip" else "Adam","learning_rate":5e-5 if mode=="clip" else (2e-4 if mode=="bce" else 1e-4),"betas":None if mode=="clip" else ([.5,.999] if mode=="bce" else [0.,.9]),"n_critic":1,"clip":.01 if mode=="clip" else None,"gp_lambda":10 if mode=="gp" else 0}}
    fig,axes=plt.subplots(3,4,figsize=(12,9))
    for row,mode in enumerate(["bce","clip","gp"]):
        for col,step in enumerate([0,80,160,steps]):
            axes[row,col].imshow(tile(snapshots[mode][step]));axes[row,col].set_title(f"{mode.upper()} | update {step}");axes[row,col].axis("off")
    fig.suptitle("Same 16 latent vectors; base channels 8; 320 training images")
    contact=save_figure(fig,"training-contact-sheet")
    fig,axes=plt.subplots(3,2,figsize=(11,8))
    for row,mode in enumerate(["bce","clip","gp"]):
        rows=history[mode];x=range(1,steps+1)
        axes[row,0].plot(x,[r["loss_D"] for r in rows],label="D / critic");axes[row,0].plot(x,[r["loss_G"] for r in rows],label="G");axes[row,0].legend();axes[row,0].set_title(mode.upper()+" objective values")
        if mode=="gp":
            axes[row,1].plot(x,[r["grad_norm_mean"] for r in rows],label="gradient norm");axes[row,1].axhline(1,color="gray",linestyle="--");axes[row,1].set_title("GP: mean input-gradient norm")
        else:
            axes[row,1].plot(x,[r["real_score_mean"] for r in rows],label="real");axes[row,1].plot(x,[r["fake_score_mean"] for r in rows],label="fake");axes[row,1].set_title(mode.upper()+" raw discriminator / critic scores")
        axes[row,1].legend()
        for ax in axes[row]:ax.set_xlabel("D updates = G updates");ax.grid(alpha=.2)
    fig.tight_layout();curves=save_figure(fig,"training-curves")
    real_path=FIG/"real-training-and-monitor.webp"
    canvas=Image.new("RGB",(530,292),"white")
    canvas.paste(tile(train[:16]),(0,28));canvas.paste(tile(monitor[:16]),(268,28))
    draw=ImageDraw.Draw(canvas);draw.text((4,8),"TRAIN: first 16 / 320",fill="black");draw.text((272,8),"MONITOR: first 16 / 64",fill="black")
    canvas.save(real_path,quality=94)
    return {"protocol":{"seed":2021,"plan_seed":202106,"train_images":len(train),"monitor_images":len(monitor),"batch_size":batch_size,"D_updates_per_arm":steps,"G_updates_per_arm":steps,"base_channels":8,"D_batch_norm":False,"G_batch_norm":True,"augmentation":False,"sampling":"uniform training-index sampling with replacement","optimizer_varies_with_recipe":True,"fixed_noise_seed":6001,"new_noise_seed":6002},"arms":arm_results,"history":history,"figures":[contact,curves,real_path.relative_to(ROOT).as_posix()]},models

def resume_probe(models,train):
    G,D,optG,optD=models["bce"]
    torch.manual_seed(606)
    packed={"G":copy.deepcopy(G.state_dict()),"D":copy.deepcopy(D.state_dict()),"optimizer_G":copy.deepcopy(optG.state_dict()),"optimizer_D":copy.deepcopy(optD.state_dict()),"rng_state":torch.get_rng_state(),"D_updates":240,"G_updates":240,"config":{"base_channels":8,"z_dim":100,"D_batch_norm":False,"mode":"bce","batch_size":16}}
    path=OUT/"resume-probe.pt";torch.save(packed,path)
    def next_batch():
        idx=torch.randint(len(train),(16,))
        return idx,torch.randn(16,100),torch.randn(16,100),torch.rand(16,1,1,1)
    refG,refD,refOG,refOD=copy.deepcopy((G,D,optG,optD))
    torch.set_rng_state(packed["rng_state"]);idx,z1,z2,alpha=next_batch()
    row_ref=train_step(refG,refD,refOG,refOD,train[idx],z1,z2,"bce",alpha)
    loaded=torch.load(path,map_location="cpu",weights_only=True)
    rows={}
    for name,restore_optimizer in [("restore_both_optimizers",True),("fresh_optimizers",False)]:
        g,d=Generator(),Discriminator();g.load_state_dict(loaded["G"]);d.load_state_dict(loaded["D"])
        og,od=make_optimizers(g,d,"bce")
        if restore_optimizer:og.load_state_dict(loaded["optimizer_G"]);od.load_state_dict(loaded["optimizer_D"])
        torch.set_rng_state(loaded["rng_state"]);other_idx,oz1,oz2,oa=next_batch()
        row=train_step(g,d,og,od,train[other_idx],oz1,oz2,"bce",oa)
        rows[name]={"G_state_max_abs_difference":state_difference(refG.state_dict(),g.state_dict()),"D_state_max_abs_difference":state_difference(refD.state_dict(),d.state_dict()),"batch_indices_match":torch.equal(idx,other_idx),"noise_D_match":torch.equal(z1,oz1),"noise_G_match":torch.equal(z2,oz2),"alpha_match":torch.equal(alpha,oa),"next_losses":row}
    check("resumed next G state exact",rows["restore_both_optimizers"]["G_state_max_abs_difference"]==0.)
    check("resumed next D state exact",rows["restore_both_optimizers"]["D_state_max_abs_difference"]==0.)
    check("restored RNG reproduces next batch and noise",all(rows["restore_both_optimizers"][k] for k in ["batch_indices_match","noise_D_match","noise_G_match","alpha_match"]))
    check("fresh optimizers change next parameters",rows["fresh_optimizers"]["G_state_max_abs_difference"]>0 and rows["fresh_optimizers"]["D_state_max_abs_difference"]>0)
    return {"checkpoint":path.relative_to(ROOT).as_posix(),"saved_D_updates":240,"saved_G_updates":240,"next_update":241,"reference_next_losses":row_ref,"comparisons":rows,"data_order_protocol":"next batch generated by torch.randint; global torch RNG restored before drawing indices/noises","random_augmentation":False}

def write_submission(G,count=1000,batch_size=64):
    folder=(OUT/"submission-images").resolve();folder.mkdir(exist_ok=True)
    expected={f"{i}.jpg" for i in range(1,count+1)}
    extra={p.name for p in folder.iterdir()}-expected
    if extra:raise ValueError(("unexpected output files",sorted(extra)))
    z=torch.randn(count,100,generator=torch.Generator().manual_seed(6010))
    state_before=copy.deepcopy(G.state_dict());was_training=G.training
    i=1
    for piece in z.split(batch_size):
        batch=generate(G,piece,batch_size)
        for array in ((batch.clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).numpy():
            Image.fromarray(array).save(folder/f"{i}.jpg",quality=90)
            i+=1
    check("generation preserves model training mode",G.training==was_training)
    check("generation preserves BN state",state_difference(state_before,G.state_dict())==0.)
    small1=generate(G,z[:8],1);small8=generate(G,z[:8],8)
    batch_diff=number((small1-small8).abs().max())
    check("eval chunk size numerical agreement",batch_diff<1e-5)
    for path in folder.iterdir():
        with Image.open(path) as im:
            if im.mode!="RGB" or im.size!=(64,64):raise AssertionError(path)
    actual={p.name for p in folder.iterdir()}
    check("submission exactly 1 through 1000 JPG",actual==expected)
    archive=(OUT/"images.tgz").resolve()
    with tarfile.open(archive,"w:gz") as t:
        for i in range(1,count+1):t.add(folder/f"{i}.jpg",arcname=f"{i}.jpg")
    with tarfile.open(archive,"r:gz") as t:
        members=t.getmembers()
        check("archive contains only root image files",len(members)==count and {m.name for m in members}==expected and all(m.isfile() for m in members))
        sample=t.extractfile("1.jpg").read()
    with Image.open(io.BytesIO(sample)) as im:decoded=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
    quant_mse=number((decoded-small1[0]).square().mean())
    path=FIG/"submission-first-32.webp";tile(generate(G,z[:32]),8).save(path,quality=94)
    return {"count":count,"filename_range":["1.jpg",f"{count}.jpg"],"image_mode":"RGB","image_size":[64,64],"jpeg_quality":90,"seed":6010,"generation_batch_size":batch_size,"archive":archive.relative_to(ROOT).as_posix(),"archive_bytes":archive.stat().st_size,"less_than_2000000_bytes":archive.stat().st_size<2000000,"decoded_members":count,"batch1_vs_batch8_max_abs":batch_diff,"first_jpeg_roundtrip_normalized_MSE":quant_mse,"figure":path.relative_to(ROOT).as_posix(),"submitted_to_external_service":False}

def metric_figure(result):
    fig,axes=plt.subplots(1,2,figsize=(9,3.2))
    a=result["feature_values_A"];b=result["feature_values_B"]
    for x,name,y,color in [(a,"A",1,"#377eb8"),(b,"B",0,"#e18c24")]:
        counts={}
        for v in x:counts[v]=counts.get(v,0)+1
        axes[0].scatter(list(counts),[y]*len(counts),s=[90*n for n in counts.values()],color=color,label=name)
    axes[0].set_yticks([0,1],["B","A"]);axes[0].set_title("Different point sets");axes[0].set_xlabel("One-dimensional teaching feature");axes[0].set_ylim(-.5,1.5)
    axes[1].bar(["A mean","B mean","A variance","B variance"],[0,0,4/3,4/3],color=["#377eb8","#e18c24","#377eb8","#e18c24"])
    axes[1].set_title("Same first two moments");axes[1].tick_params(axis="x",rotation=20)
    fig.tight_layout()
    return save_figure(fig,"gaussian-moment-example")

def main():
    started=time.perf_counter();torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest_path=ROOT/"datasets/gan-workshop/manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    train=read_images(manifest["train"]);monitor=read_images(manifest["monitor"])
    check("data split 320 plus 64",len(train)==320 and len(monitor)==64)
    check("data split path disjoint",not (set(manifest["train"])&set(manifest["monitor"])))
    check("image tensor shape range",list(train.shape)==[320,3,64,64] and number(train.min())>=-1 and number(train.max())<=1)
    data={"manifest":manifest_path.relative_to(ROOT).as_posix(),"archive_image_count":manifest["image_count"],"selected":manifest["selected_count"],"decoded_dimensions":manifest["original_dimensions"],"decoded_modes":manifest["original_modes"],"train_shape":list(train.shape),"monitor_shape":list(monitor.shape),"train_range":[number(train.min()),number(train.max())],"train_mean":number(train.mean()),"monitor_range":[number(monitor.min()),number(monitor.max())],"augmentation":False,"source_url":manifest["source_url"]}
    result={"environment":{"python":platform.python_version(),"torch":str(torch.__version__),"numpy":np.__version__,"device":"cpu","dtype":"float32 for image training; float64 for scalar probes","threads":2},"data":data,"source_shapes":source_shape_probe(),"scalar_losses":scalar_loss_probe(),"gradient_and_state":gradient_and_state_probe(train),"penalty_and_spectral":penalty_and_spectral_probe(),"metrics":metric_probe()}
    (OUT/"pretraining-probes.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"phase":"probes_passed","checks":len(CHECKS),"train_shape":list(train.shape),"source_G_parameters":result["source_shapes"]["full"]["G_parameters"]}),flush=True)
    result["training"],models=train_three_arms(train,monitor)
    result["resume"]=resume_probe(models,train)
    result["submission"]=write_submission(models["bce"][0])
    result["metrics"]["figure"]=metric_figure(result["metrics"])
    result["elapsed_seconds"]=time.perf_counter()-started
    result["checks"]=CHECKS
    result["all_checks_passed"]=all(c["passed"] for c in CHECKS)
    result["check_count"]=len(CHECKS)
    result["scope"]={"original_notebook_saved_run":"one full-data epoch with base channels64; preserved independently","current_training":"three small base8 arms; same initialization/data/noise and 240 D plus 240 G updates per arm; optimizers follow different recipes","current_data":"2022 official retained Crypko archive; 384 selected images only decoded","official_FID_or_AFD_computed":False,"official_submission_made":False}
    path=OUT/"checks.json";path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"phase":"complete","checks":len(CHECKS),"all_passed":result["all_checks_passed"],"elapsed_seconds":result["elapsed_seconds"],"output":path.relative_to(ROOT).as_posix(),"archive_bytes":result["submission"]["archive_bytes"],"figures":result["training"]["figures"]+[result["submission"]["figure"],result["metrics"]["figure"]]},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
