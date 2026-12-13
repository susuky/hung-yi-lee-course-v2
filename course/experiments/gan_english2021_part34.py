"""Small, explicit GON and StarGAN calculations for English GAN lectures 3–4.

Run from the project root with Python + PyTorch + matplotlib.
The observations, labels, parameters, loss reductions and update rates are
specified here. All calculations use CPU float64.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as TF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-english2021-part34"
FIG = ROOT / "assets/figures/gan-english2021-part34"


def scalar_gon(rate=0.1, steps=20):
    results = {"x": 2.0, "rate": rate, "steps": steps, "traces": {}}
    for stop_gradient in [False, True]:
        w = torch.tensor(0.5, requires_grad=True)
        trace = []
        for step in range(steps + 1):
            origin = torch.tensor(0.0, requires_grad=True)
            inner = 0.5 * (w * origin - 2.0).square()
            latent, = torch.autograd.grad(inner, origin, create_graph=True)
            latent = -latent
            decoded = w * (latent.detach() if stop_gradient else latent)
            loss = 0.5 * (decoded - 2.0).square()
            grad, = torch.autograd.grad(loss, w)
            trace.append({"step": step, "w": w.item(), "z": latent.item(),
                          "reconstruction": decoded.item(), "loss": loss.item(),
                          "gradient_w": grad.item()})
            if step < steps:
                w = (w - rate * grad).detach().requires_grad_(True)
        results["traces"]["detached" if stop_gradient else "connected"] = trace
    return results


def decoder(theta, z):
    a, b, c, d = theta.unbind()
    return torch.stack((a * torch.tanh(z + b),
                        c * torch.tanh(2.0 * z + d)), dim=-1)


def nonlinear_gon_loss(theta, x, stop_gradient=False):
    origin = torch.zeros(x.shape[:-1], requires_grad=True)
    per_example_inner = 0.5 * (decoder(theta, origin) - x).square().sum(-1)
    inner_grad, = torch.autograd.grad(per_example_inner.sum(), origin,
                                     create_graph=True)
    latent = -inner_grad
    reconstructed = decoder(theta, latent.detach() if stop_gradient else latent)
    loss = 0.5 * (reconstructed - x).square().sum(-1).mean()
    return loss, latent, reconstructed


def nonlinear_gon(rate=0.1):
    theta = torch.tensor([0.7, 0.2, 0.5, -0.1], requires_grad=True)
    x = torch.tensor([0.8, 0.4])
    a, b, c, d = theta.detach()
    at_origin = decoder(theta.detach(), torch.tensor(0.0))
    tangent = torch.stack((a * (1 - torch.tanh(b).square()),
                           2 * c * (1 - torch.tanh(d).square())))
    other = x + 0.2 * torch.stack((tangent[1], -tangent[0]))
    batch = torch.stack((x, other))
    _, codes, reconstructions = nonlinear_gon_loss(theta, batch)
    loss, code, reconstructed = nonlinear_gon_loss(theta, x)
    full_grad, = torch.autograd.grad(loss, theta)
    detached_loss, _, _ = nonlinear_gon_loss(theta, x, stop_gradient=True)
    direct_grad, = torch.autograd.grad(detached_loss, theta)
    after = (theta.detach() - rate * full_grad).requires_grad_(True)
    after_loss, after_code, after_reconstruction = nonlinear_gon_loss(after, x)
    after_detached = (theta.detach() - rate * direct_grad).requires_grad_(True)
    detached_after_loss, _, _ = nonlinear_gon_loss(after_detached, x)
    # This finite difference checks the nested-gradient objective itself.
    numeric = []
    epsilon = 1e-5
    for i in range(4):
        plus, minus = theta.detach().clone(), theta.detach().clone()
        plus[i] += epsilon
        minus[i] -= epsilon
        lp = nonlinear_gon_loss(plus.requires_grad_(True), x)[0].item()
        lm = nonlinear_gon_loss(minus.requires_grad_(True), x)[0].item()
        numeric.append((lp - lm) / (2 * epsilon))
    return {"theta_names": ["a", "b", "c", "d"], "theta": theta.detach().tolist(),
            "x": x.tolist(), "origin_output": at_origin.tolist(),
            "origin_jacobian": tangent.tolist(), "latent": code.item(),
            "reconstruction": reconstructed.detach().tolist(), "loss": loss.item(),
            "gradient_full": full_grad.tolist(), "gradient_direct": direct_grad.tolist(),
            "gradient_via_code": (full_grad-direct_grad).tolist(),
            "finite_difference": numeric,
            "finite_difference_max_error": max(abs(g-n) for g,n in zip(full_grad.tolist(), numeric)),
            "collision_inputs": batch.tolist(), "collision_codes": codes.detach().tolist(),
            "collision_reconstructions": reconstructions.detach().tolist(),
            "rate": rate, "theta_after": after.detach().tolist(),
            "latent_after": after_code.item(),
            "reconstruction_after": after_reconstruction.detach().tolist(),
            "loss_after": after_loss.item(),
            "loss_after_detached_update": detached_after_loss.item()}


def batch_reduction():
    rows = []
    for batch_size in [1, 2, 4]:
        x = torch.full((batch_size,), 2.0)
        for reduction in ["sum", "mean"]:
            z0 = torch.zeros(batch_size, requires_grad=True)
            each = 0.5 * (0.5 * z0 - x).square()
            inner = each.sum() if reduction == "sum" else each.mean()
            dz, = torch.autograd.grad(inner, z0)
            z = -dz
            prediction = 0.5 * z
            rows.append({"batch_size": batch_size, "inner_reduction": reduction,
                         "codes": z.tolist(), "reconstruction": prediction.tolist(),
                         "outer_mean_loss": (0.5*(prediction-x).square()).mean().item()})
    return rows


def translate(g, x, labels):
    return g[0] * x + g[1:][labels]


def discriminate(d, x):
    source = d[0] * x + d[1]
    logits = x[:, None] * d[2:5][None, :] + d[5:8][None, :]
    return source, logits


def discriminator_loss(d, fake, x, original):
    real_scores, real_logits = discriminate(d, x)
    fake_scores, _ = discriminate(d, fake.detach())
    gap_loss = fake_scores.mean() - real_scores.mean()
    classification = TF.cross_entropy(real_logits, original)
    penalty = (d[0].abs() - 1).square()
    total = gap_loss + classification + 10 * penalty
    return total, {"gap_loss": gap_loss, "classification": classification,
                   "gradient_penalty": penalty}


def generator_loss(g, d, x, original, target, stop_roundtrip=False):
    fake = translate(g, x, target)
    scores, logits = discriminate(d, fake)
    reconstructed = translate(g, fake.detach() if stop_roundtrip else fake, original)
    adversarial = -scores.mean()
    classification = TF.cross_entropy(logits, target)
    reconstruction = (reconstructed-x).abs().mean()
    total = adversarial + classification + 10 * reconstruction
    return total, {"adversarial": adversarial, "classification": classification,
                   "reconstruction": reconstruction}, fake, reconstructed


def stargan_step(d_rate=0.01, g_rate=0.001):
    x = torch.tensor([-1.0, 0.0, 1.0])
    original = torch.tensor([0, 1, 2])
    target = torch.tensor([1, 2, 0])
    g = torch.tensor([0.8, -0.4, 0.1, 0.5], requires_grad=True)
    d = torch.tensor([0.6, 0.1, -1.0, 0.2, 0.9, 0.1, -0.1, 0.05],
                     requires_grad=True)
    fake = translate(g, x, target)
    loss_d, parts_d = discriminator_loss(d, fake, x, original)
    grad_d, = torch.autograd.grad(loss_d, d)
    d_next = (d-d_rate*grad_d).detach()
    d_loss_after = discriminator_loss(d_next, fake, x, original)[0]
    loss_g, parts_g, fake, reconstructed = generator_loss(g, d_next, x, original, target)
    components = {}
    for key, loss in parts_g.items():
        grad, = torch.autograd.grad(loss, g, retain_graph=True)
        components[key] = grad.tolist()
    grad_g, = torch.autograd.grad(loss_g, g)
    _, detached_parts, _, _ = generator_loss(g, d_next, x, original, target, True)
    grad_rec_detached, = torch.autograd.grad(detached_parts["reconstruction"], g)
    g_next = (g-g_rate*grad_g).detach().requires_grad_(True)
    after_loss, after_parts, fake_after, reconstructed_after = generator_loss(
        g_next, d_next, x, original, target)
    _, real_logits = discriminate(d.detach(), x)
    _, fake_logits = discriminate(d_next, fake.detach())
    return {"x": x.tolist(), "original_labels": original.tolist(),
            "target_labels": target.tolist(), "generator_parameter_count": 4,
            "discriminator_parameter_count": 8,
            "g_names": ["a", "b0", "b1", "b2"],
            "d_names": ["s", "t", "k0", "k1", "k2", "q0", "q1", "q2"],
            "g_before": g.detach().tolist(), "d_before": d.detach().tolist(),
            "fake_before": fake.detach().tolist(), "reconstruction_before": reconstructed.detach().tolist(),
            "real_class_probabilities_before": real_logits.softmax(-1).tolist(),
            "target_class_probabilities_after_d": fake_logits.softmax(-1).tolist(),
            "D_parts_before": {k:v.item() for k,v in parts_d.items()},
            "D_loss_before": loss_d.item(), "D_gradient": grad_d.tolist(),
            "d_rate": d_rate, "d_after": d_next.tolist(), "D_loss_after": d_loss_after.item(),
            "G_parts_before": {k:v.item() for k,v in parts_g.items()},
            "G_loss_before": loss_g.item(), "G_gradient_components": components,
            "G_gradient_total": grad_g.tolist(), "g_rate": g_rate,
            "g_after": g_next.detach().tolist(), "G_loss_after": after_loss.item(),
            "G_parts_after": {k:v.item() for k,v in after_parts.items()},
            "fake_after": fake_after.detach().tolist(),
            "reconstruction_after": reconstructed_after.detach().tolist(),
            "reconstruction_gradient_detached_return_only": grad_rec_detached.tolist()}


def dataset_mask():
    logits = torch.tensor([0.4, -0.7, -0.3, 0.6, 0.2], requires_grad=True)
    targets_a = torch.tensor([1.0, 0.0])
    # Dataset A supplies two independent binary attributes; B supplies one of three classes.
    loss_a = TF.binary_cross_entropy_with_logits(logits[:2], targets_a, reduction="sum")
    grad_a, = torch.autograd.grad(loss_a, logits)
    loss_b = TF.cross_entropy(logits[2:][None, :], torch.tensor([1]))
    grad_b, = torch.autograd.grad(loss_b, logits)
    # An explicit comparison: treating all unknown B attributes as negative binary labels.
    wrong_target = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    wrong = TF.binary_cross_entropy_with_logits(logits, wrong_target, reduction="sum")
    wrong_grad, = torch.autograd.grad(wrong, logits)
    return {"classifier_logits": logits.detach().tolist(),
            "label_A": [1, 0, 0, 0, 0, 1, 0],
            "label_B": [0, 0, 0, 1, 0, 0, 1],
            "loss_A": loss_a.item(), "gradient_A": grad_a.tolist(),
            "loss_B": loss_b.item(), "gradient_B": grad_b.tolist(),
            "B_softmax": logits.detach()[2:].softmax(0).tolist(),
            "wrong_unknown_as_negative_loss": wrong.item(),
            "wrong_unknown_as_negative_gradient": wrong_grad.tolist()}


def plot_results(result):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"Microsoft JhengHei", "font.size":12,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.unicode_minus":False})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for name, label, color in [("connected","保留取碼梯度","#176b87"),
                               ("detached","取碼後 detach","#d46b2d")]:
        rows = result["scalar_gon"]["traces"][name]
        ax[0].plot([r["step"] for r in rows], [r["loss"] for r in rows],
                   marker="o", ms=3, label=label, color=color)
        ax[1].bar(label, rows[0]["gradient_w"], color=color, width=.55)
        ax[1].text(label, rows[0]["gradient_w"]+.12,
                   f'{rows[0]["gradient_w"]:.1f}', ha="center", va="bottom")
    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, position: f"{value:.0e}"))
    ax[0].set(xlabel="更新次數", ylabel="每筆 ½ 平方重建誤差（對數刻度）", title="同一個 w，同時負責取碼與解碼")
    ax[0].legend(fontsize=10); ax[1].set(ylabel="對 w 的導數", title="第 0 步：梯度沿兩條路回來")
    ax[1].axhline(0, color="#777", lw=.8)
    fig.savefig(FIG/"01-gon-nested-gradient.png", dpi=150); plt.close(fig)

    item=result["nonlinear_gon"]
    p=np.asarray(item["theta"]); x=np.asarray(item["collision_inputs"]); y=np.asarray(item["collision_reconstructions"])
    v=np.asarray(item["origin_jacobian"]); f0=np.asarray(item["origin_output"])
    xs=np.linspace(-.1,1.35,200); ys=np.linspace(-.3,.9,200); xx,yy=np.meshgrid(xs,ys)
    zz=v[0]*(xx-f0[0])+v[1]*(yy-f0[1])
    fig, ax=plt.subplots(figsize=(8,5.5),constrained_layout=True)
    contour=ax.contour(xx,yy,zz,levels=9,colors="#b8c6ce",linewidths=.9)
    ax.clabel(contour, inline=True, fontsize=9)
    z=np.linspace(-2,2,300); curve=np.stack((p[0]*np.tanh(z+p[1]),p[2]*np.tanh(2*z+p[3])),axis=1)
    ax.plot(curve[:,0],curve[:,1],color="#176b87",lw=2,label="同一個非線性 decoder 的輸出曲線")
    for i,(point,name) in enumerate(zip(x,["x","x′"])):
        ax.scatter(*point,color=["#d46b2d","#7962a3"][i],s=70,zorder=5)
        ax.annotate(name,point,xytext=(6,8),textcoords="offset points")
        ax.annotate("",xy=y[i],xytext=point,arrowprops={"arrowstyle":"->","color":["#d46b2d","#7962a3"][i],"lw":1.6})
    ax.scatter(*y[0],marker="s",s=65,color="#176b87",zorder=5)
    ax.annotate(f'相同 z = {item["collision_codes"][0]:.4f}\n相同重建',y[0],xytext=(-80,-45),textcoords="offset points",fontsize=10)
    ax.set(xlabel="觀測第 1 維",ylabel="觀測第 2 維",title="平方誤差＋固定原點：取碼的等值線是直線",xlim=(-.1,1.35),ylim=(-.3,.9))
    ax.legend(loc="lower right",fontsize=10)
    fig.savefig(FIG/"02-gon-code-geometry.png",dpi=150);plt.close(fig)

    item=result["stargan"]
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    positions=np.arange(4); width=.24
    for shift,key,scale,label,color in [(-width,"adversarial",1,"對抗","#176b87"),
                                      (0,"classification",1,"目標分類","#d46b2d"),
                                      (width,"reconstruction",10,"10 × 往返誤差","#7962a3")]:
        ax[0].bar(positions+shift,np.asarray(item["G_gradient_components"][key])*scale,width,label=label,color=color)
    ax[0].set_xticks(positions,item["g_names"]);ax[0].axhline(0,color="#777",lw=.8)
    ax[0].set(ylabel="對生成器參數的導數",title="固定更新後的 D，拆開 G 的三種梯度");ax[0].legend(fontsize=9)
    for points,label,color in [(item["x"],"原始 x","#555"),(item["reconstruction_before"],"更新前往返","#d46b2d"),
                               (item["reconstruction_after"],"更新後往返","#176b87")]:
        ax[1].plot(range(3),points,marker="o",label=label,color=color)
    ax[1].set_xticks(range(3),["0→1→0","1→2→1","2→0→2"])
    ax[1].set(xlabel="來源→目標→來源領域",ylabel="一維觀測",title="同一批三筆資料的往返");ax[1].legend(fontsize=9)
    fig.savefig(FIG/"03-stargan-shared-gradient.png",dpi=150);plt.close(fig)

    item=result["dataset_mask"]
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    names=["A1","A2","B1","B2","B3"];pos=np.arange(5)
    ax[0].bar(pos-.17,item["gradient_A"],.34,label="A 有標籤",color="#176b87")
    ax[0].bar(pos+.17,item["gradient_B"],.34,label="B 有標籤",color="#7962a3")
    ax[0].set(title="按資料集選擇分類損失",ylabel="對分類 logits 的導數")
    ax[1].bar(pos-.17,item["gradient_A"],.34,label="只算 A",color="#176b87")
    ax[1].bar(pos+.17,item["wrong_unknown_as_negative_gradient"],.34,label="把未知 B 填 0 並算 BCE",color="#d46b2d")
    ax[1].set(title="未知標籤若參與 BCE，會產生額外更新")
    for a in ax:
        a.set_xticks(pos,names);a.axhline(0,color="#777",lw=.8);a.legend(fontsize=9);a.set_xlabel("兩個獨立 A 屬性／三類 B 的 logits")
    fig.savefig(FIG/"04-stargan-label-mask.png",dpi=150);plt.close(fig)


def main():
    result={"description":"Specified small examples, not image-model benchmark results.",
            "dtype":"float64","device":"cpu","scalar_gon":scalar_gon(),
            "nonlinear_gon":nonlinear_gon(),"batch_reduction":batch_reduction(),
            "stargan":stargan_step(),"dataset_mask":dataset_mask()}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    plot_results(result)
    print(json.dumps({"gon_step1_loss":result["scalar_gon"]["traces"]["connected"][1]["loss"],
                      "nonlinear_loss_before":result["nonlinear_gon"]["loss"],
                      "nonlinear_loss_after":result["nonlinear_gon"]["loss_after"],
                      "nonlinear_nested_gradient_error":result["nonlinear_gon"]["finite_difference_max_error"],
                      "stargan_D_before_after":[result["stargan"]["D_loss_before"],result["stargan"]["D_loss_after"]],
                      "stargan_G_before_after":[result["stargan"]["G_loss_before"],result["stargan"]["G_loss_after"]],
                      "figures":4},ensure_ascii=False))


if __name__=="__main__":
    main()
