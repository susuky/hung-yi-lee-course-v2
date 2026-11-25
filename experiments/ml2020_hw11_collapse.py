"""Fixed-optimizer, fixed-step face GAN comparison for HW11 report 3."""
from pathlib import Path
import sys,time,json
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm
import ml2020_hw11_gan as m
torch.set_num_threads(4)
OUT=m.ROOT/"experiments/output/ml2020-hw11-collapse"
FIG=m.ROOT/"assets/experiments/ml2020-hw11-collapse"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
images,paths=m.load_faces(m.ROOT/"datasets/gan-workshop/faces")
z_fixed=torch.randn(16,100,generator=torch.Generator().manual_seed(12345))
all_results={}
for mode in ["baseline","spectral"]:
    m.seed_all(2020);g,d=m.make_models(16)
    if mode=="spectral":
        for layer in d.ls:
            if isinstance(layer,nn.Sequential):
                for i,child in enumerate(layer):
                    if isinstance(child,nn.BatchNorm2d):layer[i]=nn.Identity()
        for layer in d.modules():
            if isinstance(layer,nn.Conv2d):spectral_norm(layer)
    og=torch.optim.Adam(g.parameters(),lr=1e-3,betas=(.5,.999))
    od=torch.optim.Adam(d.parameters(),lr=1e-3,betas=(.5,.999))
    rng=torch.Generator().manual_seed(777)
    history=[];snapshots=[];start=time.perf_counter()
    for step in range(1,1025):
        idx=torch.randint(len(images),(16,),generator=rng)
        zd=torch.randn(16,100,generator=rng);zg=torch.randn(16,100,generator=rng)
        ld,lg=m.update(g,d,og,od,images[idx],zd,zg,"bce")
        history.append({"step":step,"d":ld,"g":lg})
        if step in [128,256,512,1024]:
            x=m.generate(g,z_fixed);m.grid(x,FIG/f"{mode}-{step:04d}.webp")
            snapshots.append({"step":step,**m.diversity(x)})
            print(mode,step,ld,lg,round(time.perf_counter()-start,2),flush=True)
    cfg={"width":16,"steps":1024,"batch":16,"loss":"BCEWithLogitsLoss; D half mean real+fake; G non-saturating",
         "optimizer":"Adam","learning_rate":.001,"betas":[.5,.999],
         "seed":2020,"sample_rng_seed":777,"fixed_z_seed":12345,
         "d_architecture":"source BatchNorm" if mode=="baseline" else "remove D BatchNorm, add spectral norm to 5 Conv2d",
         "dataset":"384 teaching images from official 2022 Crypko archive"}
    torch.save({"config":cfg,"generator":g.state_dict(),"fixed_z":z_fixed},OUT/f"{mode}.pt")
    all_results[mode]={"config":cfg,"snapshots":snapshots,"seconds":time.perf_counter()-start,"history":history}
m.save_json(OUT/"run.json",all_results)
