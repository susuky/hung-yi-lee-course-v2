"""Executable DLHLP2020 HW2 code-reading lab.
python experiments/voice_conversion_hw2_2020.py
The network topology follows the course-linked hujinsen/pytorch-StarGAN-VC.
This lab checks conditioning, parameter growth, binary labels, gradient paths,
and pitch conversion; it does not train the full speech GAN.
"""
from pathlib import Path
import argparse, json, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import LabelBinarizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/voice-conversion-hw2-2020"
FIG = ROOT / "assets/figures/voice-conversion-hw2-2020"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False})

class Down2d(nn.Module):
    def __init__(self, ci, co, kernel, stride, padding):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, kernel, stride, padding)
        self.n1 = nn.InstanceNorm2d(co)
        self.c2 = nn.Conv2d(ci, co, kernel, stride, padding)
        self.n2 = nn.InstanceNorm2d(co)
    def forward(self, x):
        return self.n1(self.c1(x)) * torch.sigmoid(self.n2(self.c2(x)))

class Up2d(nn.Module):
    def __init__(self, ci, co, kernel, stride, padding):
        super().__init__()
        self.c1 = nn.ConvTranspose2d(ci, co, kernel, stride, padding)
        self.n1 = nn.InstanceNorm2d(co)
        self.c2 = nn.ConvTranspose2d(ci, co, kernel, stride, padding)
        self.n2 = nn.InstanceNorm2d(co)
    def forward(self, x):
        return self.n1(self.c1(x)) * torch.sigmoid(self.n2(self.c2(x)))

def cat_condition(x, c):
    return torch.cat([x, c[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], dim=1)

class Generator(nn.Module):
    def __init__(self, num_speakers):
        super().__init__()
        n = num_speakers
        self.downsample = nn.Sequential(
            Down2d(1,32,(3,9),(1,1),(1,4)), Down2d(32,64,(4,8),(2,2),(1,3)),
            Down2d(64,128,(4,8),(2,2),(1,3)), Down2d(128,64,(3,5),(1,1),(1,2)),
            Down2d(64,5,(9,5),(9,1),(1,2)))
        self.up1 = Up2d(5+n,64,(9,5),(9,1),(0,2))
        self.up2 = Up2d(64+n,128,(3,5),(1,1),(1,2))
        self.up3 = Up2d(128+n,64,(4,8),(2,2),(1,3))
        self.up4 = Up2d(64+n,32,(4,8),(2,2),(1,3))
        self.deconv = nn.ConvTranspose2d(32+n,1,(3,9),(1,1),(1,4))
    def forward(self, x, c):
        x = self.downsample(x)
        for layer in (self.up1,self.up2,self.up3,self.up4,self.deconv):
            x = layer(cat_condition(x,c))
        return x

class Discriminator(nn.Module):
    def __init__(self, num_speakers):
        super().__init__()
        n = num_speakers
        self.d1 = Down2d(1+n,32,(3,9),(1,1),(1,4))
        self.d2 = Down2d(32+n,32,(3,8),(1,2),(1,3))
        self.d3 = Down2d(32+n,32,(3,8),(1,2),(1,3))
        self.d4 = Down2d(32+n,32,(3,6),(1,2),(1,2))
        self.conv = nn.Conv2d(32+n,1,(36,5),(36,1),(0,2))
        self.pool = nn.AvgPool2d((1,64))
    def forward(self,x,c):
        for layer in (self.d1,self.d2,self.d3,self.d4,self.conv):
            x = layer(cat_condition(x,c))
        return torch.tanh(self.pool(x).flatten(1).mean(1))

class DomainClassifier(nn.Module):
    def __init__(self,num_speakers):
        super().__init__()
        self.main=nn.Sequential(Down2d(1,8,(4,4),(2,2),(5,1)),Down2d(8,16,(4,4),(2,2),(1,1)),
                               Down2d(16,32,(4,4),(2,2),(0,1)),Down2d(32,16,(3,4),(1,2),(1,1)),
                               nn.Conv2d(16,num_speakers,(1,4),(1,2),(0,1)),
                               nn.AvgPool2d((1,16)),nn.LogSoftmax(dim=1))
    def forward(self,x):
        y=self.main(x[:,:,:8,:])
        return y.view(y.size(0),y.size(1))

def count(m):
    return sum(p.numel() for p in m.parameters())

def pitch_conversion(f0, mu_source, std_source, mu_target, std_target):
    f0=np.asarray(f0, dtype=float)
    result=np.zeros_like(f0)
    voiced=f0>0
    result[voiced]=np.exp((np.log(f0[voiced])-mu_source)/std_source*std_target+mu_target)
    return result

def interpolate_embeddings(decoder, source_id, target_id, alpha):
    """Use the returned five tensors wherever the original decoder calls emb1..emb5."""
    return [(1-alpha)*getattr(decoder,f"emb{i}")(source_id)+alpha*getattr(decoder,f"emb{i}")(target_id)
            for i in range(1,6)]

def savefig(fig,name):
    fig.tight_layout(); fig.savefig(FIG/name,dpi=140,bbox_inches="tight");plt.close(fig)

def run():
    torch.manual_seed(20200325)
    result={"seed":20200325,"device":"cpu","topology_source":"https://github.com/hujinsen/pytorch-StarGAN-VC/blob/master/model.py"}
    labels=LabelBinarizer().fit(["p1","p2"]).transform(["p1","p2"])
    onehot=F.one_hot(torch.tensor([0,1]),num_classes=2).float()
    result["binary_labels"]={"label_binarizer":labels.tolist(),"label_binarizer_shape":list(labels.shape),
                             "one_hot":onehot.tolist(),"one_hot_shape":list(onehot.shape)}
    # Full topology: same layers as the linked code, with N in every conditional layer.
    result["models"]=[]
    for n in [2,4,6]:
        g,d,c=Generator(n).eval(),Discriminator(n).eval(),DomainClassifier(n).eval()
        x=torch.randn(2,1,36,512)
        label=F.one_hot(torch.tensor([0,n-1]),n).float()
        with torch.no_grad():
            out=g(x,label); dout=d(out,label); cout=c(out)
        result["models"].append({"speakers":n,"G":count(g),"D":count(d),"C":count(c),
                                 "G_output":list(out.shape),"D_output":list(dout.shape),"C_output":list(cout.shape),
                                 "G_conditioned_input_channels":[5+n,64+n,128+n,64+n,32+n],
                                 "D_conditioned_input_channels":[1+n,32+n,32+n,32+n,32+n],
                                 "all_finite":bool(torch.isfinite(out).all() and torch.isfinite(dout).all() and torch.isfinite(cout).all())})
    # The exact disconnection in the linked solver, reproduced with small networks.
    torch.manual_seed(5)
    g=nn.Linear(2,2,bias=False); c=nn.Linear(2,2,bias=False)
    x=torch.tensor([[.2,-.6],[1.1,.3]])
    source=torch.tensor([0,1]); target=torch.tensor([1,0])
    wrong=F.cross_entropy(c(x),source)
    old_grad=torch.autograd.grad(wrong,tuple(g.parameters()),allow_unused=True)
    right=F.cross_entropy(c(g(x)),target)
    new_grad=torch.autograd.grad(right,tuple(g.parameters()))
    result["classification_gradient"]={"wrong_loss":float(wrong.detach()),"correct_loss":float(right.detach()),
                                       "wrong_G_grad":[None if v is None else v.tolist() for v in old_grad],
                                       "correct_G_grad":[v.tolist() for v in new_grad],
                                       "correct_G_gradient_norm":float(torch.linalg.vector_norm(new_grad[0])),
                                       "wrong_code":"cross_entropy(C(x_real), speaker_idx_org)",
                                       "correct_code":"cross_entropy(C(G(x_real, label_trg)), speaker_idx_trg)"}
    # Five embedding tables in BogiHsu's decoder; each layer needs the same alpha.
    class FiveTables(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(1,6):
                e=nn.Embedding(2,4)
                with torch.no_grad():
                    e.weight.copy_(torch.tensor([[0.,2.,4.,6.],[2.,4.,0.,-2.]])+i)
                setattr(self,f"emb{i}",e)
    demo=FiveTables(); s=torch.tensor([0]);t=torch.tensor([1])
    inter=interpolate_embeddings(demo,s,t,.5)
    result["interpolation"]={"alpha":.5,"five_embeddings":[v.detach().flatten().tolist() for v in inter],
                             "actual_Bogi_tables":5,"actual_Bogi_width":512,
                             "table_parameters_2_speakers":5*2*512,"table_parameters_4_speakers":5*4*512}
    f0=np.array([0.,80.,100.,125.,0.,156.25])
    conv=pitch_conversion(f0,math.log(100),.25,math.log(200),.5)
    result["pitch"]={"input_hz":f0.tolist(),"output_hz":conv.tolist(),
                     "source_log_mean":math.log(100),"source_log_std":.25,
                     "target_log_mean":math.log(200),"target_log_std":.5}
    z=np.linspace(-2,2,61)
    src=np.exp(math.log(100)+.25*z); trg=pitch_conversion(src,math.log(100),.25,math.log(200),.5)
    # Demonstrate why cycle consistency permits a content permutation.
    mapping={0:1,1:0}; inverse={1:0,0:1}
    cycled=[inverse[mapping[k]] for k in [0,1]]
    result["cycle_permutation"]={"source_content":[0,1],"converted_content":[mapping[k] for k in [0,1]],
                                 "cycled_content":cycled,"cycle_error":float(np.mean(np.abs(np.array(cycled)-[0,1])))}
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    ns=[r["speakers"] for r in result["models"]]
    for name in ["G","D","C"]:ax[0].plot(ns,[r[name] for r in result["models"]],"o-",label=name)
    ax[0].set(xlabel="Number of speakers",ylabel="Parameters",title="Conditioning changes parameter count");ax[0].legend()
    for r in result["models"]:
        ax[1].plot(range(1,6),r["G_conditioned_input_channels"],"o-",label=f'N={r["speakers"]}')
    ax[1].set(xlabel="Conditioned generator layer",ylabel="Input channels",title="Five concatenation points");ax[1].legend()
    savefig(fig,"01-speaker-channels-parameters.png")
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    ax[0].imshow(labels,vmin=0,vmax=1,cmap="Blues",aspect="auto");ax[0].set_title("LabelBinarizer: shape (2, 1)")
    ax[0].set_xticks([0],["column 0"]);ax[0].set_yticks([0,1],["p1","p2"])
    ax[1].imshow(onehot.numpy(),vmin=0,vmax=1,cmap="Blues");ax[1].set_title("Explicit one-hot: shape (2, 2)")
    ax[1].set_xticks([0,1],["p1","p2"]);ax[1].set_yticks([0,1],["p1","p2"])
    for a,arr in zip(ax,[labels,onehot.numpy()]):
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):a.text(j,i,str(int(arr[i,j])),ha="center",va="center",color="#ce661c",fontsize=20)
    savefig(fig,"02-binary-labels.png")
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    values=[0,result["classification_gradient"]["correct_G_gradient_norm"]]
    ax[0].bar(["C(real)","C(G(real,target))"],values,color=["#777","#167e9b"])
    ax[0].set(ylabel="Gradient norm on G",title="Does this loss train the generator?")
    ax[0].text(0,.02,"No graph path",ha="center")
    ax[1].imshow(new_grad[0].numpy(),cmap="RdBu_r");ax[1].set_title("Corrected loss: gradient on 2x2 G weight")
    for i in range(2):
        for j in range(2):ax[1].text(j,i,f"{new_grad[0][i,j]:.4f}",ha="center",va="center",color="black")
    savefig(fig,"03-classification-gradient.png")
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    ax[0].plot(z,src,label="Source");ax[0].plot(z,trg,label="Target");ax[0].legend()
    ax[0].set(xlabel="Normalized log-pitch",ylabel="F0 (Hz)",title="Shift and scale in log-F0 space")
    pos=np.arange(len(f0));ax[1].plot(pos,f0,"o-",label="Source");ax[1].plot(pos,conv,"s-",label="Converted")
    ax[1].set(xlabel="Frame",ylabel="F0 (Hz)",title="Unvoiced frames remain zero");ax[1].legend()
    savefig(fig,"04-pitch-conversion.png")
    result["figures"]=[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.png"))]
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=="__main__":
    run()
