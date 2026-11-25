"""HW6 English 2021: executable counter, scalar WGAN and tensor-size examples."""
from __future__ import annotations
import ast, io, json, math, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-hw06-english2021"
FIG = ROOT / "assets/experiments/gan-hw06-english2021"

def official_models():
    nb = json.loads((ROOT/"sources/code/ml2021-hw06.ipynb").read_text(encoding="utf-8"))
    tree = ast.parse("".join(nb["cells"][19]["source"]))
    definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = {"torch": torch, "nn": nn, "np": np}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "official-hw06-cell19", "exec"), namespace)
    return namespace["Generator"], namespace["Discriminator"]

def training_counts(images=71314, batch_size=64, epochs=50, n_critic=5):
    batches = math.ceil(images/batch_size)
    sizes = [min(batch_size, images-i*batch_size) for i in range(batches)]
    g_steps, g_samples, g_partial, head = 0, 0, 0, []
    d_steps = 0
    for epoch in range(epochs):
        for batch_index, actual_size in enumerate(sizes):
            update_g = d_steps % n_critic == 0
            if update_g:
                g_steps += 1
                g_samples += actual_size
                g_partial += actual_size != batch_size
            if d_steps < 20:
                head.append({"completed_D_updates": d_steps+1,
                             "source_steps_before_increment": d_steps,
                             "G_updates_now": update_g,
                             "batch_size": actual_size})
            d_steps += 1
    return {"images":images,"batch_size":batch_size,"epochs":epochs,"n_critic":n_critic,
            "batches_per_epoch":batches,"last_batch_size":sizes[-1],
            "D_updates":d_steps,"G_updates":g_steps,
            "real_image_presentations":images*epochs,
            "G_optimizer_image_presentations":g_samples,
            "G_updates_on_partial_batch":g_partial,
            "G_training_forward_calls":d_steps+g_steps,
            "D_training_forward_calls":2*d_steps+g_steps,
            "D_training_forward_calls_direct_WGAN_comments":4*d_steps+2*g_steps,
            "G_eval_preview_forward_calls":epochs,
            "first_twenty":head,
            "completed_cycle_G_update_positions_first20":
                [i for i in range(1,21) if i%n_critic==0]}

def scalar_wgan_step(clip=.15, lr_d=.05, lr_g=.1):
    # This critic has no bias: its only parameter is clipped.
    theta = nn.Parameter(torch.tensor(0., dtype=torch.float64))
    w = nn.Parameter(torch.tensor(.1, dtype=torch.float64))
    real = torch.tensor([2.,3.], dtype=torch.float64)
    z_d = torch.tensor([0.,1.], dtype=torch.float64)
    z_g = torch.tensor([0.,1.], dtype=torch.float64)
    opt_d = torch.optim.SGD([w], lr=lr_d)
    opt_g = torch.optim.SGD([theta], lr=lr_g)
    fake_d = z_d + theta
    loss_d = (w*fake_d.detach()).mean() - (w*real).mean()
    opt_d.zero_grad(set_to_none=True)
    loss_d.backward()
    d_grad = w.grad.item()
    theta_grad_after_d = None if theta.grad is None else theta.grad.item()
    opt_d.step()
    w_raw = w.item()
    with torch.no_grad():
        w.clamp_(-clip, clip)
    w_used_by_g = w.item()
    opt_d.zero_grad(set_to_none=True)
    w.requires_grad_(False)
    loss_g = -(w*(z_g+theta)).mean()
    opt_g.zero_grad(set_to_none=True)
    loss_g.backward()
    g_grad = theta.grad.item()
    critic_grad_during_g = None if w.grad is None else w.grad.item()
    opt_g.step()
    w.requires_grad_(True)
    return {"generator":"G_theta(z)=z+theta","critic":"D_w(x)=w*x",
            "real":real.tolist(),"z_D":z_d.tolist(),"z_G":z_g.tolist(),
            "theta_before":0.,"w_before":.1,"clip":clip,"lr_D":lr_d,"lr_G":lr_g,
            "mean_real":real.mean().item(),"mean_fake_before":fake_d.detach().mean().item(),
            "D_loss_before":loss_d.item(),"D_weight_gradient":d_grad,
            "theta_gradient_after_D":theta_grad_after_d,
            "D_weight_after_SGD":w_raw,"D_weight_after_clip":w_used_by_g,
            "G_loss_before":loss_g.item(),"G_theta_gradient":g_grad,
            "D_weight_gradient_during_G":critic_grad_during_g,
            "theta_after_G":theta.item(),
            "G_loss_after_G":(-(w*(z_g+theta)).mean()).item()}


def critic_forward_probe(reuse_logits=True):
    """Run one D/G cycle with the two source-level WGAN loss spellings."""
    torch.manual_seed(2021)
    g = nn.Linear(1,1,bias=False)
    d = nn.Sequential(nn.Linear(1,2,bias=False),nn.BatchNorm1d(2),
                      nn.LeakyReLU(.2),nn.Linear(2,1,bias=False))
    calls = {"G":0,"D":0}
    def count(name):
        def hook(module,inputs,output):
            calls[name] += 1
        return hook
    handles=[g.register_forward_hook(count("G")),d.register_forward_hook(count("D"))]
    opt_g=torch.optim.SGD(g.parameters(),lr=.01)
    opt_d=torch.optim.SGD(d.parameters(),lr=.01)
    real=torch.tensor([[2.],[3.]])
    z=torch.tensor([[0.],[1.]])
    fake=g(z)
    r_logit=d(real.detach())
    f_logit=d(fake.detach())
    loss_d=-r_logit.mean()+f_logit.mean() if reuse_logits else -d(real).mean()+d(fake).mean()
    opt_d.zero_grad(set_to_none=True)
    loss_d.backward()
    g_has_gradient_after_d=any(p.grad is not None for p in g.parameters())
    opt_d.step()
    with torch.no_grad():
        for p in d.parameters():
            p.clamp_(-.15,.15)
    fake=g(z)
    f_logit=d(fake)
    loss_g=-f_logit.mean() if reuse_logits else -d(fake).mean()
    opt_g.zero_grad(set_to_none=True)
    loss_g.backward()
    opt_g.step()
    for handle in handles:
        handle.remove()
    return {"loss_style":"reuse existing logits" if reuse_logits else "uncomment direct D calls",
            "G_forward_calls":calls["G"],"D_forward_calls":calls["D"],
            "D_BN_num_batches_tracked":int(d[1].num_batches_tracked),
            "G_has_gradient_after_D":g_has_gradient_after_d}

def activation_memory(batch_sizes=(1000,64)):
    Generator, Discriminator = official_models()
    torch.manual_seed(2021)
    generator = Generator(100).eval()
    discriminator = Discriminator(3).eval()
    captured, handles = [], []
    def record(name):
        def hook(module, inputs, output):
            captured.append({"module":name,"module_type":type(module).__name__,
                             "observed_shape":list(output.shape),
                             "per_image_elements":output[0].numel(),
                             "element_bytes":output.element_size()})
        return hook
    for name, module in generator.named_modules():
        if isinstance(module,(nn.Linear,nn.ConvTranspose2d)):
            handles.append(module.register_forward_hook(record(name)))
    with torch.no_grad():
        output = generator(torch.zeros(2,100))
        scores = discriminator(output)
    for handle in handles:
        handle.remove()
    for row in captured:
        row["projected_single_output_MiB"] = {
            str(batch):row["per_image_elements"]*row["element_bytes"]*batch/(1024**2)
            for batch in batch_sizes}
    return {"actual_forward_batch":2,"dtype":str(output.dtype),
            "G_output_shape":list(output.shape),"D_output_shape":list(scores.shape),
            "G_parameters":sum(p.numel() for p in generator.parameters()),
            "D_parameters":sum(p.numel() for p in discriminator.parameters()),
            "layers":captured,
            "quantity":"one layer output tensor, projected from the measured float32 shape",
            "bytes_per_MiB":1024**2,
            "batch_ratio":batch_sizes[0]/batch_sizes[1]}

def baseline_scores(fid, afd):
    thresholds = [("Simple",30000,0.,2),("Medium",11800,.43,2),
                  ("Strong",9300,.53,1),("Boss",8200,.68,1)]
    rows = [{"name":name,"FID_limit":f,"AFD_limit":a,"points":points,
             "passed":fid<=f and afd>=a} for name,f,a,points in thresholds]
    return {"FID":fid,"AFD":afd,"baselines":rows,
            "baseline_points":sum(r["points"] for r in rows if r["passed"])}

def save_figure(fig, name):
    FIG.mkdir(parents=True,exist_ok=True)
    buffer = io.BytesIO()
    fig.savefig(buffer,format="png",dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    im = Image.open(buffer).convert("RGB")
    path = FIG/(name+".webp")
    im.save(path,quality=94)
    return {"path":path.relative_to(ROOT).as_posix(),"width":im.width,"height":im.height}

def figures(result):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    counts = result["fifty_epochs"]
    fig, ax = plt.subplots(figsize=(11,3.6))
    positions = [r["completed_D_updates"] for r in counts["first_twenty"] if r["G_updates_now"]]
    other = counts["completed_cycle_G_update_positions_first20"]
    ax.scatter(range(1,21),[2]*20,s=45,color="#617083")
    ax.scatter(positions,[1]*len(positions),s=90,color="#126b5d",marker="s")
    ax.scatter(other,[0]*len(other),s=90,color="#c06628",marker="D")
    for y, values in [(1,positions),(0,other)]:
        for x in values:
            ax.annotate(str(x),(x,y),xytext=(0,9),textcoords="offset points",
                        ha="center",fontsize=10)
    ax.set_yticks([0,1,2],["G: after 5 completed D updates","G: original steps % 5 == 0","D: every batch"])
    ax.set_xticks(range(1,21));ax.set_xlim(.5,20.5);ax.set_ylim(-.5,2.5)
    ax.set_xlabel("Number of completed D updates")
    ax.set_title("Original counter begins at zero; it is incremented after the G condition")
    ax.grid(axis="x",alpha=.15)
    fig.tight_layout()
    schedule = save_figure(fig,"update-schedule")
    rows = result["activation_memory"]["layers"]
    labels = ["Linear / reshape\n512 x 4 x 4","Upsample 1\n256 x 8 x 8",
              "Upsample 2\n128 x 16 x 16","Upsample 3\n64 x 32 x 32","RGB\n3 x 64 x 64"]
    fig,axes = plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for ax,batch,color in zip(axes,["1000","64"],["#c06628","#126b5d"]):
        values = [r["projected_single_output_MiB"][batch] for r in rows]
        bars=ax.bar(range(5),values,color=color,width=.65)
        ax.bar_label(bars,labels=[f"{v:g}" for v in values],padding=4)
        ax.set_xticks(range(5),labels,fontsize=9)
        ax.set_ylim(0,290);ax.set_title(f"Batch {batch}");ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("One layer output tensor (MiB, float32)")
    fig.suptitle("Same generator: 1,000 images at once or chunks of 64")
    fig.tight_layout()
    memory = save_figure(fig,"inference-batch-memory")
    return [schedule,memory]

def verify_results(r):
    checks=[]
    def check(name, condition):
        checks.append({"name":name,"passed":bool(condition)})
        if not condition:
            raise AssertionError(name)
    c=r["fifty_epochs"];s=r["scalar_wgan"];m=r["activation_memory"]
    for key,value in {"batches_per_epoch":1115,"last_batch_size":18,
                      "D_updates":55750,"G_updates":11150,
                      "real_image_presentations":3565700,
                      "G_optimizer_image_presentations":713600,
                      "G_updates_on_partial_batch":0,
                      "G_training_forward_calls":66900,
                      "D_training_forward_calls":122650,
                      "D_training_forward_calls_direct_WGAN_comments":245300}.items():
        check(key,c[key]==value)
    check("source first G update positions",[x["completed_D_updates"] for x in c["first_twenty"] if x["G_updates_now"]]==[1,6,11,16])
    check("saved one epoch D and G",r["saved_one_epoch"]["D_updates"]==1115 and r["saved_one_epoch"]["G_updates"]==1115)
    for key,value in {"D_loss_before":-.2,"D_weight_gradient":-2.,
                      "D_weight_after_SGD":.2,"D_weight_after_clip":.15,
                      "G_loss_before":-.075,"G_theta_gradient":-.15,
                      "theta_after_G":.015,"G_loss_after_G":-.07725}.items():
        check(key,abs(s[key]-value)<1e-12)
    check("D phase detaches generator",s["theta_gradient_after_D"] is None)
    check("frozen D preserves G input gradient",s["D_weight_gradient_during_G"] is None and s["G_theta_gradient"]!=0)
    check("changed clip changes G update",abs(r["smaller_clip"]["theta_after_G"]-.005)<1e-12)
    check("source G parameter count",m["G_parameters"]==5142083)
    check("source D parameter count",m["D_parameters"]==4316545)
    check("actual source output shape",m["G_output_shape"]==[2,3,64,64] and m["D_output_shape"]==[2])
    check("five measured output tensors",len(m["layers"])==5)
    for row,big,small in zip(m["layers"],[31.25,62.5,125.,250.,46.875],[2.,4.,8.,16.,3.]):
        check(row["module"]+" MiB 1000",row["projected_single_output_MiB"]["1000"]==big)
        check(row["module"]+" MiB 64",row["projected_single_output_MiB"]["64"]==small)
    check("reuse logits D forwards",r["critic_forward_comparison"]["reuse"]["D_forward_calls"]==3)
    check("direct WGAN comments D forwards",r["critic_forward_comparison"]["direct"]["D_forward_calls"]==6)
    check("reuse logits BN count",r["critic_forward_comparison"]["reuse"]["D_BN_num_batches_tracked"]==3)
    check("direct comments BN count",r["critic_forward_comparison"]["direct"]["D_BN_num_batches_tracked"]==6)
    check("reuse detached logits keeps G gradient empty",not r["critic_forward_comparison"]["reuse"]["G_has_gradient_after_D"])
    check("direct fake D call records G gradient",r["critic_forward_comparison"]["direct"]["G_has_gradient_after_D"])
    check("baseline AND boundary",r["baseline_examples"][0]["baseline_points"]==2)
    check("baseline inclusive threshold",r["baseline_examples"][1]["baseline_points"]==4)
    check("all Boss thresholds",r["baseline_examples"][2]["baseline_points"]==6)
    return checks

def main():
    torch.set_num_threads(2)
    result={"source_video":"9tlvdue-9dA","official_notebook":"sources/code/ml2021-hw06.ipynb",
            "environment":{"python":platform.python_version(),"torch":str(torch.__version__),"device":"cpu"},
            "saved_one_epoch":training_counts(epochs=1,n_critic=1),
            "fifty_epochs":training_counts(),
            "scalar_wgan":scalar_wgan_step(),
            "smaller_clip":scalar_wgan_step(clip=.05),
            "activation_memory":activation_memory(),
            "critic_forward_comparison":{"reuse":critic_forward_probe(True),"direct":critic_forward_probe(False)},
            "baseline_examples":[baseline_scores(11800,.429),baseline_scores(11800,.43),baseline_scores(8200,.68)]}
    result["checks"]=verify_results(result)
    result["all_checks_passed"]=all(x["passed"] for x in result["checks"])
    result["figures"]=figures(result)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"checks":len(result["checks"]),"passed":result["all_checks_passed"],
                      "output":str(OUT/"results.json"),"figures":result["figures"]},ensure_ascii=False))

if __name__=="__main__":
    main()
