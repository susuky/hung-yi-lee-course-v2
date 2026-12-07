from pathlib import Path
import sys,json,time
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
import ml2020_hw11_gan as m
torch.set_num_threads(4)
out=m.ROOT/"experiments/output/ml2020-hw11-gan-sn"
fig=m.ROOT/"assets/experiments/ml2020-hw11-gan-sn"
out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
m.seed_all(2020);g,d=m.make_models(32)
# Keep G unchanged; replace the three critic BatchNorm layers with Identity,
# and spectrally normalize all five Conv2d weights.
from torch.nn.utils.parametrizations import spectral_norm
for layer in d.ls:
    if isinstance(layer,nn.Sequential):
        for i,child in enumerate(layer):
            if isinstance(child,nn.BatchNorm2d):layer[i]=nn.Identity()
for module in d.modules():
    if isinstance(module,nn.Conv2d):spectral_norm(module)
images,paths=m.load_faces(m.ROOT/"datasets/gan-workshop/faces")
zg_fixed=torch.randn(16,100,generator=torch.Generator().manual_seed(12345))
rng=torch.Generator().manual_seed(777)
og=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999))
od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999))
history=[];snapshots=[];start=time.perf_counter()
for step in range(1,2049):
    idx=torch.randint(len(images),(16,),generator=rng)
    zd=torch.randn(16,100,generator=rng);zg=torch.randn(16,100,generator=rng)
    ld,lg=m.update(g,d,og,od,images[idx],zd,zg,"bce")
    history.append({"step":step,"d":ld,"g":lg})
    if step in [512,1024,2048]:
        x=m.generate(g,zg_fixed);m.grid(x,fig/f"sn-step-{step:04d}.webp")
        snapshots.append({"step":step,**m.diversity(x)})
        print(step,ld,lg,round(time.perf_counter()-start,2),flush=True)
cfg={"mode":"bce","width":32,"steps":2048,"batch_size":16,"seed":2020,"sample_rng_seed":777,"fixed_z_seed":12345,"learning_rate":1e-4,"betas":[.5,.999],"optimizer":"Adam","d_change":"Remove 3 BatchNorm2d layers; apply spectral normalization to all 5 Conv2d weights","data_source":"same 384 Crypko images from 2022 official archive"}
torch.save({"generator":g.state_dict(),"discriminator":d.state_dict(),"fixed_z":zg_fixed,"config":cfg},out/"sn.pt")
m.save_json(out/"run.json",{"config":cfg,"seconds":time.perf_counter()-start,"snapshots":snapshots,"history":history})
