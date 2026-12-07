"""Small, fully specified calculations for the 2017 conditional GAN homework."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from models import Generator, Discriminator, encode_labels, parse_description, discriminator_loss, generator_loss
from train import load_data, mismatch_index_pool

ROOT=Path(__file__).resolve().parent

def run(out=None):
    torch.set_num_threads(2)
    rows,images,labels,c=load_data()
    pool=mismatch_index_pool(labels)
    rolled=labels.roll(1,0)
    same=(rolled==labels).all(1)
    data={
        "source_images":len(rows),
        "one_position_roll_false_negatives":int(same.sum()),
        "one_position_roll_false_negative_ids":[rows[i]["id"] for i in torch.where(same)[0].tolist()],
        "valid_mismatch_count_by_id":{r["id"]:len(pool[i]) for i,r in enumerate(rows)},
        "example_description":rows[0]["description"],
        "example_condition_vector":c[0].tolist(),
        "tensor_shape":list(images.shape),
        "condition_shape":list(c.shape),
        "range":[float(images.min()),float(images.max())],
    }
    torch.manual_seed(311)
    g,d=Generator().eval(),Discriminator().eval()
    z=torch.randn(2,100)
    with torch.no_grad():
        embedding=g.text(c[:2]);fc=g.fc(torch.cat([z,embedding],1))
        fake=g(z,c[:2]);features=d.image(fake);text=d.text(c[:2])[:,:,None,None].expand(-1,-1,4,4)
        joint=torch.cat([features,text],1)
        scores=d(fake,c[:2])
    shapes={"z":list(z.shape),"c":list(c[:2].shape),"g_text":list(embedding.shape),"concat":list(torch.cat([z,embedding],1).shape),"g_dense":list(fc.shape),"generated":list(fake.shape),"d_image_features":list(features.shape),"d_tiled_text":list(text.shape),"d_joint":list(joint.shape),"d_output":list(scores.shape),"g_parameters":sum(p.numel() for p in g.parameters()),"d_parameters":sum(p.numel() for p in d.parameters())}
    vals=torch.tensor([0.8,0.2,0.7,0.6],dtype=torch.float64,requires_grad=True)
    dl=discriminator_loss(*[v[None] for v in vals]);grad=torch.autograd.grad(dl,vals)[0]
    sf=torch.tensor(0.2,dtype=torch.float64,requires_grad=True)
    gl=generator_loss(sf[None]);gg=torch.autograd.grad(gl,sf)[0]
    losses={"scores":vals.detach().tolist(),"mismatch_d_loss":float(dl.detach()),"d_gradient":grad.tolist(),"matched_d_loss":float(discriminator_loss(vals[:1],vals[1:2]).detach()),"g_loss":float(gl.detach()),"g_gradient":float(gg)}
    s=torch.linspace(-6,6,241,dtype=torch.float64)
    sigmoid=torch.sigmoid(s)
    curves={
        "score":s.tolist(),
        "minimax_loss":(-F.softplus(s)).tolist(),
        "minimax_grad":(-sigmoid).tolist(),
        "non_saturating_loss":F.softplus(-s).tolist(),
        "non_saturating_grad":(-torch.sigmoid(-s)).tolist(),
        "least_squares_loss":(0.5*(s-1).square()).tolist(),
        "least_squares_grad":(s-1).tolist(),
        "boundary_loss":(0.5*s.square()).tolist(),
        "boundary_grad":s.tolist(),
    }
    p=np.array([0.6,0.3,0.1]);q=np.array([0.2,0.5,0.3]);optimal=p/(p+q)
    imperfect=np.array([0.7,0.4,0.2]);unnormalized=q*imperfect/(1-imperfect)
    mismatch=np.array([0.4,0.2,0.4]);negative=0.5*q+0.5*mismatch
    dmixture=p/(p+negative)
    odds={"p":p.tolist(),"q":q.tolist(),"d_optimal":optimal.tolist(),"q_times_odds":(q*optimal/(1-optimal)).tolist(),"d_imperfect":imperfect.tolist(),"unnormalized":unnormalized.tolist(),"Z":float(unnormalized.sum()),"normalized":(unnormalized/unnormalized.sum()).tolist(),"mismatch_distribution":mismatch.tolist(),"negative_mixture":negative.tolist(),"mixture_d":dmixture.tolist(),"mixture_odds_times_q":(q*dmixture/(1-dmixture)).tolist(),"mixture_odds_times_negative":(negative*dmixture/(1-dmixture)).tolist()}
    x=0.1;coef=10.;alpha=0.01
    ns_grad=-coef/(1+np.exp(coef*x));bg_grad=coef**2*x
    boundary={"x":x,"coefficient":coef,"D":float(1/(1+np.exp(-coef*x))),"step_size":alpha,"non_saturating_grad":float(ns_grad),"bgan_half_squared_logit_grad":bg_grad,"non_saturating_next_x":float(x-alpha*ns_grad),"bgan_next_x":x-alpha*bg_grad,"bgan_large_step_0_1":x-0.1*bg_grad,"slide_squared_logit_grad":2*bg_grad}
    real=np.array([1.,2.,3.]);fake=np.array([-1.,0.,1.])
    wgan={"real_scores":real.tolist(),"fake_scores":fake.tolist(),"gap":float(real.mean()-fake.mean()),"d_minimization_loss":float(fake.mean()-real.mean()),"g_minimization_loss":float(-fake.mean()),"g_score_gradients":(-np.ones(3)/3).tolist()}
    # Compare the published student code with the actual squared-score formula.
    score=torch.tensor([-2.,0.,2.],dtype=torch.float64,requires_grad=True)
    actual=0.5*(score-1).square()
    student=F.softplus(-score).square()
    actual_grad=torch.autograd.grad(actual.sum(),score,retain_graph=True)[0]
    student_grad=torch.autograd.grad(student.sum(),score)[0]
    code_loss={"scores":score.detach().tolist(),"lsgan":actual.detach().tolist(),"squared_cross_entropy":student.detach().tolist(),"lsgan_gradient":actual_grad.tolist(),"squared_cross_entropy_gradient":student_grad.tolist()}
    result={"data":data,"shapes":shapes,"four_pairs":losses,"score_curves":curves,"density_ratio":odds,"boundary_step":boundary,"wasserstein_signs":wgan,"student_loss_comparison":code_loss}
    out=Path(out) if out else ROOT/"outputs"
    out.mkdir(parents=True,exist_ok=True)
    (out/"mechanics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ["score_curves","data"]},indent=2))
    print("roll false-negative IDs",data["one_position_roll_false_negative_ids"])
    return result

if __name__=="__main__":
    run()
