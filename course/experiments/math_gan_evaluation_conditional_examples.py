"""Small numerical mechanisms for GAN evaluation and conditional generation.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/math_gan_evaluation_conditional_examples.py

All image-feature examples below use explicit one- or two-dimensional numbers.
Existing conditional-training checkpoints are read and verified without training.
"""
from pathlib import Path
from itertools import permutations
import hashlib
import json
import math
import platform
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-evaluation-conditional"
FIG = ROOT / "assets/diagrams/gan-evaluation-conditional"
DTYPE = torch.float64
CHECKS = []
SEED = 20261110


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def check(name, actual, expected, atol=1e-10, rtol=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    passed = bool(a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=rtol))
    CHECKS.append(dict(name=name, passed=passed, actual=serial(actual),
                       expected=serial(expected), atol=atol, rtol=rtol))
    if not passed:
        raise AssertionError(name + ": " + repr((actual, expected)))


def fd_gradient(function, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = h
        result[index] = (function(x + step) - function(x - step)) / (2 * h)
    return result


def entropy(probabilities):
    p = np.asarray(probabilities, dtype=float)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))


def inception_score(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or np.any(p < 0) or not np.allclose(p.sum(1), 1):
        raise ValueError("Each classifier-probability row must sum to one.")
    marginal = p.mean(0)
    h_marginal = entropy(marginal)
    h_conditional = float(np.mean([entropy(row) for row in p]))
    kl = []
    for row in p:
        mask = row > 0
        kl.append(float(np.sum(row[mask] * np.log(row[mask] / marginal[mask]))))
    return dict(probabilities=p, marginal=marginal, entropy_marginal=h_marginal,
                mean_entropy_given_image=h_conditional, kl_per_image=kl,
                mean_kl=float(np.mean(kl)),
                score=math.exp(h_marginal - h_conditional))


def psd_sqrt(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError("A covariance matrix must be symmetric.")
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    tolerance = 1e-11 * max(1., float(np.max(np.abs(values))))
    if values.min() < -tolerance:
        raise ValueError("A covariance matrix must be positive semidefinite.")
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def gaussian_fid(mean_r, covariance_r, mean_g, covariance_g):
    mr, mg = np.asarray(mean_r, float), np.asarray(mean_g, float)
    cr, cg = np.asarray(covariance_r, float), np.asarray(covariance_g, float)
    root_r = psd_sqrt(cr)
    # Validate Cg as well: a rank-deficient Cr can hide a negative direction.
    psd_sqrt(cg)
    sandwich = root_r @ cg @ root_r
    root_sandwich = psd_sqrt((sandwich + sandwich.T) / 2)
    mean_term = float(np.sum((mr - mg) ** 2))
    covariance_term = float(np.trace(cr + cg - 2 * root_sandwich))
    raw = mean_term + covariance_term
    if raw < -1e-9:
        raise ArithmeticError("Negative distance beyond roundoff.")
    return dict(mean_term=mean_term, covariance_term=covariance_term,
                raw=raw, fid=max(0., raw), sandwich=sandwich,
                trace_sqrt=float(np.trace(root_sandwich)))


def sample_fid(real, generated):
    return gaussian_fid(real.mean(0), np.atleast_2d(np.cov(real, rowvar=False, ddof=1)),
                        generated.mean(0), np.atleast_2d(np.cov(generated, rowvar=False, ddof=1)))


def is_examples():
    cases = {
        "uncertain": [[.5, .5]] * 4,
        "one_class": [[1., 0.]] * 4,
        "reference_3_to_1": [[1., 0.]] * 3 + [[0., 1.]],
        "balanced": [[1., 0.]] * 2 + [[0., 1.]] * 2,
        "two_prototypes_repeated": [[1., 0.], [0., 1.]] * 4,
    }
    results = {name: inception_score(rows) for name, rows in cases.items()}
    expected = [1., 1., math.exp(entropy([.75, .25])), 2., 2.]
    check("IS values", [r["score"] for r in results.values()], expected)
    for name, item in results.items():
        check("IS entropy identity: " + name, item["mean_kl"],
              item["entropy_marginal"] - item["mean_entropy_given_image"])
    target = np.array([.75, .25])
    coverage = {}
    for name in ["reference_3_to_1", "balanced", "one_class"]:
        q = results[name]["marginal"]
        coverage[name] = dict(class_mass=q, total_variation=float(np.abs(q-target).sum()/2),
                              reference_mass_in_generated_support=float(target[q>0].sum()))
    check("class ratio TV", [v["total_variation"] for v in coverage.values()], [0., .25, .25])
    check("reference support mass", [v["reference_mass_in_generated_support"] for v in coverage.values()], [1., 1., .75])
    p, n = .01, 100
    threshold_n = math.ceil(math.log(.05) / math.log1p(-p))
    check("rare-mode 95 percent sample count", threshold_n, 299)
    check("rare-mode threshold crossing", [(1-p)**threshold_n < .05, (1-p)**(threshold_n-1) >= .05], [True, True])
    return dict(log_base="e", cases=results, reference_class_ratio=target,
                exact_class_support_examples=coverage,
                rare_mode=dict(probability=p, sample_count=n, probability_of_no_example=(1-p)**n,
                               sample_count_for_miss_probability_below_05=threshold_n))


def fid_examples():
    cr = np.diag([4., 1.])
    cg = np.array([[2., 1.], [1., 2.]])
    mr, mg = np.zeros(2), np.array([1., -1.])
    noncommuting = gaussian_fid(mr, cr, mg, cg)
    exact = 11 - 2 * math.sqrt(10 + 4 * math.sqrt(3))
    check("noncommuting FID closed form", noncommuting["fid"], exact)
    check("sandwich eigenvalues", np.linalg.eigvalsh(noncommuting["sandwich"]),
          [5-math.sqrt(13), 5+math.sqrt(13)])
    check("covariances do not commute", cr@cg-cg@cr, [[0., 3.], [-3., 0.]])
    theta = math.pi/5
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    rotated = gaussian_fid(rotation@mr, rotation@cr@rotation.T, rotation@mg, rotation@cg@rotation.T)
    check("FID rotation invariance", rotated["fid"], exact)
    one_d = gaussian_fid([0.], [[1.]], [2.], [[4.]])
    diagonal = gaussian_fid([0., 0.], np.diag([1., 4.]), [1., -1.], np.diag([4., 9.]))
    singular = gaussian_fid([0., 0.], np.diag([1., 0.]), [0., 0.], np.diag([0., 1.]))
    check("1D FID", one_d["fid"], 5.)
    check("diagonal FID", diagonal["fid"], 4.)
    check("singular FID", singular["fid"], 2.)
    check("identical Gaussian FID", gaussian_fid(mg, cg, mg, cg)["fid"], 0.)
    wrong_elementwise = 11 - 2*np.trace(np.sqrt(cr@cg))
    check("entrywise sqrt disagrees", abs(float(wrong_elementwise)-exact) > .1, True)
    return dict(one_d=one_d, diagonal=diagonal, singular=singular,
                noncommuting=dict(mean_real=mr, covariance_real=cr, mean_generated=mg,
                                  covariance_generated=cg, **noncommuting, exact_closed_form=exact,
                                  rotated_fid=rotated["fid"],
                                  incorrect_entrywise_sqrt_result=float(wrong_elementwise)))


def same_moments_transport():
    s = math.sqrt(2)
    real = np.array([[s, 0.], [-s, 0.], [0., s], [0., -s]])
    generated = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    cr, cg = np.cov(real, rowvar=False, ddof=1), np.cov(generated, rowvar=False, ddof=1)
    distances = np.linalg.norm(real[:, None, :] - generated[None, :, :], axis=-1)
    costs = [dict(permutation=list(p), mean_distance=float(distances[np.arange(4), p].mean()),
                  mean_squared_distance=float((distances[np.arange(4), p]**2).mean()))
             for p in permutations(range(4))]
    best = min(costs, key=lambda item: item["mean_distance"])
    expected = math.sqrt(4-2*math.sqrt(2))
    fid = sample_fid(real, generated)
    check("2D covariance equality", [cr, cg], [np.eye(2)*4/3, np.eye(2)*4/3])
    check("2D means", [real.mean(0), generated.mean(0)], np.zeros((2,2)))
    check("2D moments FID", fid["fid"], 0.)
    check("enumerated equal-mass W1", best["mean_distance"], expected)
    check("enumerated equal-mass W2 squared", min(c["mean_squared_distance"] for c in costs), 4-2*math.sqrt(2))
    return dict(real=real, generated=generated, covariance_ddof=1, covariance_real=cr,
                covariance_generated=cg, fid=fid["fid"], pairwise_distances=distances,
                all_24_matchings=costs, best=best,
                optimal_matching_count=sum(abs(c["mean_distance"]-expected)<1e-12 for c in costs),
                equal_mass_w1=expected, equal_mass_w2_squared=4-2*math.sqrt(2))


def sampled_fid():
    rng = np.random.default_rng(SEED)
    records = []
    for n in [8, 32, 128, 512]:
        values = np.array([sample_fid(rng.normal(size=(n, 2)), rng.normal(size=(n, 2)))["fid"]
                           for _ in range(100)])
        check("finite positive sampled FID n=" + str(n), bool(np.all(np.isfinite(values) & (values>0))), True)
        records.append(dict(n=n, values=values, mean=float(values.mean()), median=float(np.median(values)),
                            p05=float(np.quantile(values, .05)), p95=float(np.quantile(values, .95))))
    check("population FID", gaussian_fid([0.,0.], np.eye(2), [0.,0.], np.eye(2))["fid"], 0.)
    return dict(seed=SEED, distribution="Both sets independently sampled from N(0, I_2)",
                repeats_per_n=100, covariance_ddof=1, population_fid=0.,
                interval="5th to 95th percentile across 100 independent pairs", records=records)


def joint_conditioning():
    p = np.diag([.5, .5])
    q = np.array([[0., .5], [.5, 0.]])
    check("same condition marginal", p.sum(1), q.sum(1))
    check("same output marginal", p.sum(0), q.sum(0))
    check("joint total variation", np.abs(p-q).sum()/2, 1.)
    is_value = inception_score(np.eye(2))["score"]
    fid = gaussian_fid([.5], [[.25]], [.5], [[.25]])["fid"]
    conditional_fid = [gaussian_fid([float(x)], [[0.]], [float(1-x)], [[0.]])["fid"] for x in [0,1]]
    check("marginal IS/FID", [is_value, fid], [2., 0.])
    check("pairing accuracy", [np.trace(p), np.trace(q)], [1., 0.])
    check("conditioned FID", conditional_fid, [1., 1.])
    return dict(real_joint=p, wrong_pair_joint=q, row="condition x", column="output y",
                output_marginal=[.5,.5], marginal_is=is_value, marginal_fid=fid,
                accuracy_real=float(np.trace(p)), accuracy_wrong=float(np.trace(q)),
                joint_total_variation=1., fid_per_condition_wrong=conditional_fid)


def matching_aware_bce():
    scores = np.array([[.8,.6], [.7,.4], [.3,.2]])  # matched real, wrong real, generated
    logits = np.log(scores/(1-scores))
    weights = np.array([1., .5, .5])
    targets = np.array([[1.,1.], [0.,0.], [0.,0.]])
    def objective(z):
        return float(np.sum(weights * (np.logaddexp(0,z) - targets*z).mean(1)))
    analytic = weights[:,None] * (scores-targets) / 2
    zt = torch.tensor(logits, dtype=DTYPE, requires_grad=True)
    loss = (torch.tensor(weights, dtype=DTYPE) * F.binary_cross_entropy_with_logits(
        zt, torch.tensor(targets, dtype=DTYPE), reduction="none").mean(1)).sum()
    gradient, = torch.autograd.grad(loss, zt)
    check("matching BCE analytic vs autograd", gradient, analytic)
    check("matching BCE analytic vs FD", fd_gradient(objective, logits), analytic, atol=3e-10)
    check("matching BCE value", loss.detach(), objective(logits))
    gt = torch.tensor(logits[2], dtype=DTYPE, requires_grad=True)
    gl = F.softplus(-gt).mean()
    gg, = torch.autograd.grad(gl, gt)
    check("non-saturating G logit gradient", gg, (scores[2]-1)/2)
    pr = np.array([.4,.1,.1,.4])
    pg = np.full(4, .25)
    pm = np.array([.1,.4,.4,.1])
    denominator = pr + .5*pg + .5*pm
    optimum = pr/denominator
    derivative = -pr/optimum + (.5*pg+.5*pm)/(1-optimum)
    check("matching-aware D optimum", optimum, [16/23,4/17,4/17,16/23])
    check("matching-aware D stationary point", derivative, np.zeros(4))
    hessian = pr/optimum**2 + (.5*pg+.5*pm)/(1-optimum)**2
    check("matching-aware BCE strictly convex", bool(np.all(hessian>0)), True)
    single = -math.log(.8)-.5*math.log(1-.7)-.5*math.log(1-.3)
    check("single-example Reed loss", single, 1.0034674254465439)
    return dict(branch_order=["matched_real","wrong_real","generated"], scores=scores, logits=logits,
                branch_weights=weights, samples_per_branch=2, reduction="Mean within each branch, weighted sum across branches",
                negative_bce_loss=float(loss.detach()), gradient_by_branch=analytic,
                non_saturating_generator_loss=float(gl.detach()), generator_logit_gradient=gg,
                single_example_loss=single, density_example=dict(real=pr, generated=pg, wrong_real=pm,
                    numerator=pr, denominator=denominator, optimal_discriminator=optimum,
                    objective_derivative_at_optimum=derivative))


def patch_loss_values(y, lam):
    matrix = np.array([[2.,-1.],[-1.,2.]])
    bias = np.array([.1,-.2])
    target = np.array([0.,1.])
    logits = matrix @ np.asarray(y, float) + bias
    score = 1/(1+np.exp(-logits))
    adv = float(np.logaddexp(0,-logits).mean())
    l1 = float(np.abs(np.asarray(y)-target).mean())
    gradient_adv = matrix.T @ ((score-1)/2)
    gradient_l1 = np.sign(np.asarray(y)-target)/2
    return dict(logits=logits, patch_scores=score, adversarial_loss=adv, l1_mean=l1,
                total=adv+lam*l1, gradient_adversarial=gradient_adv, gradient_l1=gradient_l1,
                gradient_total=gradient_adv+lam*gradient_l1,
                negative_log_of_mean_score=float(-np.log(score.mean())))


def pix2pix_examples():
    targets = np.array([0.,0.,1.])
    mean, median = float(targets.mean()), float(np.median(targets))
    mean_median = dict(targets=targets, mean=mean, median=median,
                       mse_at_mean=float(np.mean((mean-targets)**2)),
                       mse_at_median=float(np.mean((median-targets)**2)),
                       mae_at_mean=float(np.mean(np.abs(mean-targets))),
                       mae_at_median=float(np.mean(np.abs(median-targets))))
    check("mean and median losses", [mean_median[k] for k in ["mse_at_mean","mse_at_median","mae_at_mean","mae_at_median"]],
          [2/9,1/3,4/9,1/3])
    plateau = np.linspace(0,1,11)
    check("two equally likely targets L1 plateau", [np.abs(v-np.array([0.,1.])).mean() for v in plateau], [.5]*11)
    y = np.array([.2,.6])
    rows = []
    for lam in [0.,1.,10.]:
        item = patch_loss_values(y, lam)
        yt = torch.tensor(y, dtype=DTYPE, requires_grad=True)
        a = torch.tensor([[2.,-1.],[-1.,2.]], dtype=DTYPE)
        logits = a@yt + torch.tensor([.1,-.2], dtype=DTYPE)
        loss = F.softplus(-logits).mean() + lam*torch.abs(yt-torch.tensor([0.,1.], dtype=DTYPE)).mean()
        gradient, = torch.autograd.grad(loss, yt)
        check("patch loss autograd lambda=" + str(lam), gradient, item["gradient_total"])
        check("patch loss FD lambda=" + str(lam), fd_gradient(lambda x:patch_loss_values(x,lam)["total"], y),
              item["gradient_total"], atol=5e-10)
        check("patch loss value lambda=" + str(lam), loss.detach(), item["total"])
        rows.append(dict(lambda_l1=lam, **item))
    check("patch logits", rows[0]["logits"], [-.1,.8])
    check("pixel mean L1", rows[0]["l1_mean"], .3)
    flip = -rows[0]["gradient_adversarial"][0]/.5
    check("first-pixel gradient sign crosses", [rows[0]["gradient_total"][0]<0, rows[1]["gradient_total"][0]>0], [True,True])
    check("mean of logs Jensen difference", rows[0]["adversarial_loss"] > rows[0]["negative_log_of_mean_score"], True)
    return dict(mean_median=mean_median, equal_prob_targets=[0.,1.], equal_prob_l1_minimizers=[0.,1.],
                patch_matrix=[[2.,-1.],[-1.,2.]], patch_bias=[.1,-.2], generated_pixels=y,
                target_pixels=[0.,1.], rows=rows, first_pixel_gradient_flip_lambda=float(flip),
                reduction="Adversarial BCE mean across two patches; L1 mean across two pixels",
                official_default_lambda_l1=100.)


def discrete_gradients():
    theta, h = .1, 1e-6
    scores = lambda t:np.array([t, -t])
    index_fd = (np.argmax(scores(theta+h))-np.argmax(scores(theta-h)))/(2*h)
    value_fd = (scores(theta+h).max()-scores(theta-h).max())/(2*h)
    check("argmax identity derivative away from tie", index_fd, 0.)
    check("max value derivative away from tie", value_fd, 1.)
    p, rewards = .4, np.array([.9,.1])
    logit = math.log(p/(1-p))
    sample_gradients = rewards*np.array([1-p,-p])
    expected_gradient = float(np.dot([p,1-p],sample_gradients))
    expected_reward = float(np.dot([p,1-p],rewards))
    def expected(t):
        a = 1/(1+np.exp(-t))
        return a*rewards[0]+(1-a)*rewards[1]
    check("score-function gradient exact", expected_gradient, .192)
    check("score-function gradient finite difference", (expected(logit+h)-expected(logit-h))/(2*h), expected_gradient)
    return dict(theta=theta, scores=scores(theta), argmax_fd=index_fd, max_value_fd=value_fd,
                p_action_a=p, reward_by_action=rewards, expected_reward=expected_reward,
                reward_times_logprob_gradient=sample_gradients, exact_expectation_gradient=expected_gradient)


def project_unit_ball(z):
    z = np.asarray(z, float)
    return z/max(float(np.linalg.norm(z)), 1.)


def glo_step():
    x = np.array([-2.,2.])
    initial = np.array([1.,-.5,.5])  # decoder w, then z_1 and z_2
    def objective(v):
        return float(.5*np.mean((v[0]*v[1:]-x)**2))
    t = torch.tensor(initial, dtype=DTYPE, requires_grad=True)
    loss = .5*((t[0]*t[1:]-torch.tensor(x,dtype=DTYPE))**2).mean()
    gradient, = torch.autograd.grad(loss,t)
    exact_gradient = np.array([-.75,.75,-.75])
    check("GLO simultaneous gradients", gradient, exact_gradient)
    check("GLO gradients FD", fd_gradient(objective,initial), exact_gradient, atol=3e-10)
    eta = .2
    joint = initial - eta*exact_gradient
    decoder_only = initial - eta*exact_gradient*np.array([1.,0.,0.])
    codes_only = initial - eta*exact_gradient*np.array([0.,1.,1.])
    check("GLO one-step weights and codes", joint, [1.15,-.65,.65])
    check("GLO one-step loss", objective(joint), .784378125)
    large = initial - 2*exact_gradient
    projected = np.array([large[0], *[project_unit_ball([z])[0] for z in large[1:]]])
    check("GLO unit-ball projection after large step", projected, [2.5,-1.,1.])
    check("GLO large-step projected/unprojected losses", [objective(projected), objective(large)], [.125,4.5])
    check("unit-ball outside projection", project_unit_ball([3.,4.]), [.6,.8])
    check("unit-ball interior unchanged", project_unit_ball([.3,.4]), [.3,.4])
    return dict(targets=x, initial=initial, objective="1/(2N) sum_i (w z_i - x_i)^2",
                initial_loss=objective(initial), gradients=exact_gradient, learning_rate=eta,
                after_joint=joint, joint_loss=objective(joint),
                decoder_only=decoder_only, decoder_only_loss=objective(decoder_only),
                codes_only=codes_only, codes_only_loss=objective(codes_only),
                large_learning_rate=2., large_unprojected=large, large_projected=projected,
                large_unprojected_loss=objective(large), large_projected_loss=objective(projected),
                projection_formula="z / max(norm(z), 1)")


def preserved_training():
    path = OUT / "training-history.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    z = np.linspace(-.5,.5,65)
    population_z_variance = float(np.mean(z*z))
    real_std = math.sqrt(130/129*(4+population_z_variance))
    max_errors = dict(global_fid=0., mean_conditional_fid=0., condition_accuracy=0.)
    for row in history:
        a = row["a"]
        global_fid = (real_std - math.sqrt(130/129*(a*a+population_z_variance)))**2
        conditional_fid = (2-a)**2
        c = np.repeat([-1.,1.],65)
        prediction = a*c + np.tile(z,2)
        accuracy = float(np.mean((prediction>0)==(c>0)))
        for key, value in dict(global_fid=global_fid,mean_conditional_fid=conditional_fid,condition_accuracy=accuracy).items():
            max_errors[key] = max(max_errors[key], abs(value-row[key]))
    check("saved history covers steps 0 to 3000", [row["step"] for row in history] == list(range(3001)), True)
    for key, value in max_errors.items():
        check("saved training metric closed form: " + key, value, 0., atol=1e-10)
    original_results = OUT/"results.json"
    return dict(path=str(path.relative_to(ROOT)).replace("\\","/"),
                history_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                original_results_sha256=hashlib.sha256(original_results.read_bytes()).hexdigest(),
                row_count=len(history), z_count=65, z_population_variance=population_z_variance,
                global_variance_ddof=1, closed_form_max_errors=max_errors,
                first=history[0], final=history[-1],
                computation="Read saved rows; recompute metrics from saved a. No parameter update.")


def make_plots(groups):
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "figure.dpi":150, "svg.fonttype":"none"})
    FIG.mkdir(parents=True, exist_ok=True)
    artifacts = []
    def save(fig, name):
        fig.savefig(FIG/(name+".png"), dpi=170, bbox_inches="tight")
        fig.savefig(FIG/(name+".svg"), bbox_inches="tight")
        plt.close(fig)
        for extension in ["png","svg"]:
            path=FIG/(name+"."+extension)
            artifacts.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    cases = groups["is"]["cases"]
    names = ["uncertain","one_class","reference_3_to_1","balanced","two_prototypes_repeated"]
    labels = ["Each image: (0.5, 0.5)","All images: (1, 0)","Confident classes: 3 to 1",
              "Confident classes: 1 to 1","Two prototypes copied: 1 to 1"]
    fig, ax = plt.subplots(figsize=(9.2,4.6))
    values = [cases[k]["score"] for k in names]
    bars = ax.barh(np.arange(5),values,color=["#8494a7","#8494a7","#e5a043","#297c8b","#805aad"])
    ax.set_yticks(np.arange(5), labels);ax.invert_yaxis()
    for bar,value in zip(bars,values):
        ax.text(value+.035,bar.get_y()+bar.get_height()/2,f"{value:.6f}",va="center")
    ax.set(xlim=(0,2.35),xlabel="Inception Score in this two-class example",
           title="Confidence and class balance determine these scores")
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,"math-is-class-balance")

    fig, axes = plt.subplots(1,2,figsize=(10.8,4.9))
    item = groups["fid"]["noncommuting"]
    angles = np.linspace(0,2*np.pi,300);circle=np.stack([np.cos(angles),np.sin(angles)])
    for mean,cov,label,color in [(item["mean_real"],item["covariance_real"],"real","#297c8b"),
                                  (item["mean_generated"],item["covariance_generated"],"generated","#d06d37")]:
        curve=np.asarray(mean)[:,None]+psd_sqrt(cov)@circle
        axes[0].plot(curve[0],curve[1],color=color,label=label)
        axes[0].scatter(*mean,color=color,s=30)
    axes[0].set(title=f"Noncommuting covariances\nGaussian FID = {item['fid']:.6f}",xlabel="feature 1",ylabel="feature 2")
    axes[0].axis("equal");axes[0].grid(alpha=.2);axes[0].legend(loc="upper right")
    item=groups["same_moments_transport"];r=np.asarray(item["real"]);g=np.asarray(item["generated"])
    for i,j in enumerate(item["best"]["permutation"]):
        axes[1].plot([r[i,0],g[j,0]],[r[i,1],g[j,1]],color="#999999",linestyle="--",linewidth=1)
    axes[1].scatter(r[:,0],r[:,1],s=75,color="#297c8b",label="axes")
    axes[1].scatter(g[:,0],g[:,1],s=75,marker="s",color="#d06d37",label="corners")
    axes[1].set(title=f"Same sample covariance: 4/3 I\nFID = 0; exact W1 = {item['equal_mass_w1']:.6f}",
                xlim=(-1.85,1.85),ylim=(-1.85,1.85),xlabel="feature 1",ylabel="feature 2")
    axes[1].set_aspect("equal");axes[1].grid(alpha=.2)
    axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    fig.tight_layout();save(fig,"math-fid-geometry")

    fig,ax=plt.subplots(figsize=(8.5,4.9))
    rows=groups["sampled_fid"]["records"];ns=np.array([r["n"] for r in rows])
    means=np.array([r["mean"] for r in rows]);medians=np.array([r["median"] for r in rows])
    lo=np.array([r["p05"] for r in rows]);hi=np.array([r["p95"] for r in rows])
    for r in rows:
        xs=r["n"]*np.exp(np.linspace(-.055,.055,100))
        ax.scatter(xs,r["values"],s=8,color="#8299a9",alpha=.3)
    ax.errorbar(ns,means,yerr=[means-lo,hi-means],fmt="o-",capsize=7,color="#297c8b",label="mean; bars = 5th–95th percentile")
    ax.plot(ns,medians,"s--",color="#d06d37",label="median")
    for n,m,u in zip(ns,means,hi):
        ax.annotate(f"mean {m:.4f}",(n,u),xytext=(0,7),textcoords="offset points",ha="center",fontsize=10)
    ax.set(xscale="log",yscale="log",xlabel="Samples in each set",
           ylabel="Plug-in FID (log scale)",
           title="Both sets come from N(0, I2); population FID = 0\n100 independent sample pairs for each n; sample covariance uses ddof=1")
    ax.set_xticks(ns,[str(n) for n in ns]);ax.grid(alpha=.2)
    ax.legend(loc="lower left",fontsize=9);ax.margins(x=.1,y=.18)
    fig.tight_layout();save(fig,"math-fid-sample-size")

    fig=plt.figure(figsize=(10.5,6.8));grid=fig.add_gridspec(2,2,height_ratios=[1,1.1])
    for i,(key,title) in enumerate([("real_joint","Correct pairs"),("wrong_pair_joint","Swapped pairs")]):
        ax=fig.add_subplot(grid[0,i]);matrix=np.asarray(groups["conditioning"][key])
        ax.imshow(matrix,vmin=0,vmax=.5,cmap="Blues")
        for row in range(2):
            for col in range(2):ax.text(col,row,f"{matrix[row,col]:.1f}",ha="center",va="center",fontsize=16,color="white" if matrix[row,col]>.25 else "#253847")
        ax.set(xticks=[0,1],yticks=[0,1],xlabel="output y",ylabel="condition x",
               title=title+f": accuracy {np.trace(matrix):.0%}")
    ax=fig.add_subplot(grid[1,:]);xvalues=np.linspace(-.4,1.2,201)
    for lam,color in [(0.,"#297c8b"),(1.,"#d06d37"),(10.,"#805aad")]:
        losses=[patch_loss_values([x,.6],lam)["total"] for x in xvalues]
        ax.plot(xvalues,losses,label=f"lambda = {lam:g}",color=color)
        ax.scatter([.2],[patch_loss_values([.2,.6],lam)["total"]],color=color,s=30)
    ax.axvline(0,color="#777777",linestyle=":",label="target first pixel = 0")
    ax.set(title="A fixed two-patch critic plus mean L1; second pixel stays at 0.6",
           xlabel="Generated first pixel (dot = current value 0.2)",ylabel="Generator loss")
    ax.grid(alpha=.2);ax.legend(loc="upper right",ncol=2,fontsize=9)
    fig.tight_layout();save(fig,"math-conditional-patch")
    return artifacts


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(DTYPE)
    groups = {
        "is":is_examples(), "fid":fid_examples(), "same_moments_transport":same_moments_transport(),
        "sampled_fid":sampled_fid(), "conditioning":joint_conditioning(),
        "matching_aware_bce":matching_aware_bce(), "pix2pix":pix2pix_examples(),
        "discrete_gradients":discrete_gradients(), "glo":glo_step(), "preserved_training":preserved_training(),
    }
    figures=make_plots(groups)
    output = dict(script=Path(__file__).relative_to(ROOT).as_posix(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                                   cpu_threads=torch.get_num_threads(),torch_dtype=str(DTYPE)),
                  groups=groups,checks=CHECKS,check_count=len(CHECKS),all_passed=all(c["passed"] for c in CHECKS),
                  figures=figures,primary_sources=[
                      "sources/papers/gan-evaluation-is-1606.03498v1.pdf#page=4",
                      "sources/papers/fid-1706.08500v6.pdf#page=6",
                      "sources/papers/gan-evaluation-matching-reed16.pdf#page=4",
                      "sources/papers/gan-evaluation-pix2pix-1611.07004v3.pdf#page=3",
                      "sources/papers/gan-evaluation-glo-1707.05776v1.pdf#page=3",
                      "sources/notes/math-pix2pix-code-acquisition-20261110.json"])
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"mechanism-examples.json"
    path.write_text(json.dumps(serial(output),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(output=path.relative_to(ROOT).as_posix(),groups=list(groups),
                         check_count=len(CHECKS),all_passed=output["all_passed"],
                         result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),figures=figures),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
