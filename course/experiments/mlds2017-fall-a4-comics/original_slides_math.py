"""A4 original-slide worked examples, using only Python's standard library.
Run: python original_slides_math.py
The WGAN step deliberately uses SGD to expose its sign and clipping.
The original paper's training recipe uses RMSProp.
"""
import json
import math
from pathlib import Path

def central_gradient(fn, point, step=1e-6):
    result = []
    for i in range(len(point)):
        left, right = list(point), list(point)
        left[i] -= step
        right[i] += step
        result.append((fn(right) - fn(left)) / (2 * step))
    return result

def build_results():
    real = [1.0, 3.0]
    theta = 0.5
    w = 0.008
    real_mean = sum(real) / len(real)
    d_gradient = theta - real_mean
    before_clip = w - 0.01 * d_gradient
    after_clip = min(0.01, max(-0.01, before_clip))
    generator_gradient = -after_clip
    wgan = {
        "definition": "D_w(x)=w*x; G_theta(z)=theta in this scalar example",
        "optimizer_for_worked_step": "SGD; original WGAN recipe is RMSProp",
        "real": real, "fake_theta": theta, "critic_w": w,
        "critic_real_mean": w * real_mean, "critic_fake_mean": w * theta,
        "critic_score_gap": w * (real_mean - theta),
        "critic_min_loss": w * (theta - real_mean),
        "critic_gradient_w": d_gradient,
        "critic_learning_rate": 0.01, "clip_bound": 0.01,
        "critic_after_gradient_step": before_clip, "critic_after_clip": after_clip,
        "generator_loss_with_updated_critic": -after_clip * theta,
        "generator_gradient_theta": generator_gradient,
        "generator_learning_rate": 0.1,
        "generator_theta_after": theta - 0.1 * generator_gradient,
    }
    real2, fake2, eps, weight, lam = [2., 0.], [0., 2.], .25, [.3, .4], 10.
    mix = [eps * x + (1-eps) * y for x, y in zip(real2, fake2)]
    norm = math.sqrt(sum(v*v for v in weight))
    dot = lambda a,b: sum(x*y for x,y in zip(a,b))
    base_gradient = [f-r for r,f in zip(real2,fake2)]
    gp_gradient = [2*lam*(norm-1)*v/norm for v in weight]
    total_gradient = [a+b for a,b in zip(base_gradient,gp_gradient)]
    loss_fn = lambda ws: dot(ws, base_gradient) + lam*(math.sqrt(dot(ws,ws))-1)**2
    fd = central_gradient(loss_fn, weight)
    gp = {
        "definition": "D_w(x)=w dot x, gradient taken with respect to image x",
        "real": real2, "fake": fake2, "epsilon": eps, "interpolated": mix,
        "critic_w": weight, "lambda": lam,
        "critic_real": dot(weight,real2), "critic_fake": dot(weight,fake2),
        "critic_interpolated": dot(weight,mix),
        "input_gradient": weight, "input_gradient_norm": norm,
        "base_min_loss": dot(weight,base_gradient),
        "penalty": lam*(norm-1)**2, "total_min_loss": loss_fn(weight),
        "base_gradient_w": base_gradient, "penalty_gradient_w": gp_gradient,
        "total_gradient_w": total_gradient,
        "finite_difference_gradient_w": fd,
        "finite_difference_step": 1e-6,
        "finite_difference_max_error": max(abs(a-b) for a,b in zip(fd,total_gradient)),
        "generator_gradient_fake": [-v for v in weight],
        "norm_examples": [{"norm":n,"penalty":lam*(n-1)**2} for n in [.5,1.,1.5]],
    }
    pr, pf, cr, cf = .8, .6, .7, .4
    ls = math.log(pr) + math.log(pf)
    lc = math.log(cr) + math.log(cf)
    logits = [math.log(pf/(1-pf)), math.log(cf/(1-cf))]
    sigmoid = lambda x: 1/(1+math.exp(-x))
    generator_fn = lambda xs: math.log(sigmoid(xs[0])) - math.log(sigmoid(xs[1]))
    g_grad = [1-pf, cf-1]
    g_fd = central_gradient(generator_fn, logits)
    acgan = {
        "source": "Odena et al. 1610.09585v4, PDF p3, Eq2-3; original saturating generator objective",
        "prob_real_for_real": pr, "prob_fake_for_fake": pf,
        "prob_correct_class_real": cr, "prob_correct_class_fake": cf,
        "source_log_likelihood": ls, "class_log_likelihood": lc,
        "discriminator_max_objective": ls+lc, "discriminator_min_loss": -ls-lc,
        "generator_full_max_objective": lc-ls,
        "generator_max_terms_depending_on_G": math.log(cf)-math.log(pf),
        "generator_min_terms_depending_on_G": math.log(pf)-math.log(cf),
        "fake_source_and_binary_correct_class_logits": logits,
        "generator_gradient_logits": g_grad,
        "generator_gradient_logits_finite_difference": g_fd,
        "finite_difference_step": 1e-6,
        "finite_difference_max_error": max(abs(a-b) for a,b in zip(g_grad,g_fd)),
        "logit_gradient_scope": "Two independent sigmoid logits, for fake source and a binary correct class; chain these through fixed D to G.",
    }
    return {
        "kind": "fixed worked examples",
        "source_slide_pages": [14,15,16,17,18,19,20],
        "wgan": wgan, "wgan_gp": gp, "acgan": acgan,
    }

if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "outputs" / "original-slides-math.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = build_results()
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
