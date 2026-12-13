"""Domain Adaptation 2021: editable CPU calculations accompanying the lesson.

Run from the project root:
    python experiments/domain_adaptation_english2021.py

The source pairs, scalar losses and L/T images below are constructed teaching
examples. Source labels train the task heads; target task labels are used only
for the displayed evaluation of these constructed examples.
"""
from pathlib import Path
import copy
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

DTYPE = torch.float64
OUT = Path("experiments/output/domain-adaptation-english2021")
FIGURES = Path("assets/figures/domain-adaptation-english2021")


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value



def feature_shapes():
    first = torch.arange(1., 13., dtype=DTYPE).reshape(1, 3, 2, 2)
    images = torch.cat([first, torch.flip(first, dims=(-2, -1))])
    flat = images.flatten(1)
    pooled = images.mean(dim=(-2, -1))
    return dict(input_shape=list(images.shape), flattened_shape=list(flat.shape),
                pooled_shape=list(pooled.shape), flattened_values=plain(flat),
                pooled_values=plain(pooled))

def fine_tuning(prior=1.0, target=3.0, beta=2.0, lr=0.1, steps=8):
    """L = .5(theta-target)^2 + .5*beta*(theta-prior)^2."""
    theta = float(prior)
    rows = []
    for step in range(steps + 1):
        target_loss = 0.5 * (theta - target) ** 2
        anchor_loss = 0.5 * beta * (theta - prior) ** 2
        gradient = theta - target + beta * (theta - prior)
        rows.append(dict(step=step, theta=theta, target_loss=target_loss,
                         anchor_loss=anchor_loss, total=target_loss + anchor_loss,
                         gradient=gradient))
        if step < steps:
            theta -= lr * gradient
    return dict(prior=prior, target=target, beta=beta, lr=lr,
                optimum=(target + beta * prior) / (1 + beta), rows=rows)


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, incoming_gradient):
        return -ctx.strength * incoming_gradient, None


def scalar_dann(lam=0.5, lr=0.1, theta0=1.0, class_weight=1.0,
                domain_weight=0.5, target=(1.5, 2.5)):
    """One simultaneous F/C/D SGD step, using the earlier lesson's four points."""
    xs = torch.tensor([-1.0, 1.0], dtype=DTYPE)
    ys = torch.tensor([0.0, 1.0], dtype=DTYPE)
    xt = torch.tensor(target, dtype=DTYPE)
    theta = nn.Parameter(torch.tensor(theta0, dtype=DTYPE))
    v = nn.Parameter(torch.tensor(class_weight, dtype=DTYPE))
    w = nn.Parameter(torch.tensor(domain_weight, dtype=DTYPE))
    optimizer = torch.optim.SGD([theta, v, w], lr=lr)

    def losses(use_grl):
        source_feature = theta * xs
        target_feature = theta * xt
        task = F.binary_cross_entropy_with_logits(v * source_feature, ys)
        zs = GradientReverse.apply(source_feature, lam) if use_grl else source_feature
        zt = GradientReverse.apply(target_feature, lam) if use_grl else target_feature
        domain = 0.5 * (
            F.binary_cross_entropy_with_logits(w * zs, torch.zeros_like(xs))
            + F.binary_cross_entropy_with_logits(w * zt, torch.ones_like(xt)))
        return task, domain

    task, domain = losses(False)
    task_grad = torch.autograd.grad(task, theta, retain_graph=True)[0]
    domain_grad = torch.autograd.grad(domain, theta)[0]
    before = dict(theta=theta.item(), v=v.item(), w=w.item(),
                  task_loss=task.item(), domain_loss=domain.item())
    optimizer.zero_grad()
    task, domain = losses(True)
    (task + domain).backward()
    gradients = dict(theta=theta.grad.item(), v=v.grad.item(), w=w.grad.item())
    optimizer.step()
    after_task, after_domain = losses(False)
    return dict(lam=lam, lr=lr, source_x=plain(xs), source_y=plain(ys),
                target_x=plain(xt), before=before,
                feature_task_gradient=task_grad.item(),
                feature_domain_gradient=domain_grad.item(),
                gradients=gradients,
                expected_feature_gradient=(task_grad - lam * domain_grad).item(),
                after=dict(theta=theta.item(), v=v.item(), w=w.item(),
                           task_loss=after_task.item(), domain_loss=after_domain.item()),
                target_prob_class1=plain(torch.sigmoid(v * theta * xt)),
                domain_gradient_if_all_minimize_task_minus_lam_domain=
                    -lam * gradients["w"])


class CoordinateDANN(nn.Module):
    def __init__(self, stroke=0.6, background=1.2):
        super().__init__()
        self.feature = nn.Linear(2, 1, bias=False).double()
        self.label = nn.Linear(1, 1, bias=False).double()
        self.domain = nn.Linear(1, 1, bias=False).double()
        with torch.no_grad():
            self.feature.weight.copy_(torch.tensor([[stroke, background]], dtype=DTYPE))
            self.label.weight.fill_(2.0)
            self.domain.weight.fill_(1.0)


def coordinate_dann(lam=1.0, lr=0.1, steps=25, background=1.2):
    """First coordinate is class; second is source(-1)/target(+1) background."""
    xs = torch.tensor([[-1., -1.], [1., -1.]], dtype=DTYPE)
    xt = torch.tensor([[-1., 1.], [1., 1.]], dtype=DTYPE)
    ys = torch.tensor([[0.], [1.]], dtype=DTYPE)
    model = CoordinateDANN(background=background)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    rows = []
    first_gradients = None

    def raw_losses():
        zs, zt = model.feature(xs), model.feature(xt)
        task = F.binary_cross_entropy_with_logits(model.label(zs), ys)
        domain = 0.5 * (
            F.binary_cross_entropy_with_logits(model.domain(zs), torch.zeros_like(ys))
            + F.binary_cross_entropy_with_logits(model.domain(zt), torch.ones_like(ys)))
        return task, domain

    for step in range(steps + 1):
        with torch.no_grad():
            zs, zt = model.feature(xs), model.feature(xt)
            task, domain = raw_losses()
            ps = torch.sigmoid(model.label(zs))
            pt = torch.sigmoid(model.label(zt))
            rows.append(dict(step=step, stroke=model.feature.weight[0, 0].item(),
                             background=model.feature.weight[0, 1].item(),
                             class_weight=model.label.weight.item(),
                             domain_weight=model.domain.weight.item(),
                             source_features=plain(zs.flatten()), target_features=plain(zt.flatten()),
                             source_loss=task.item(), domain_loss=domain.item(),
                             source_accuracy=((ps >= .5) == ys.bool()).double().mean().item(),
                             target_accuracy=((pt >= .5) == ys.bool()).double().mean().item(),
                             target_prob_class1=plain(pt.flatten())))
        if step == steps:
            break
        if step == 0:
            task, domain = raw_losses()
            gy = torch.autograd.grad(task, model.feature.weight, retain_graph=True)[0]
            gd = torch.autograd.grad(domain, model.feature.weight)[0]
            first_gradients = dict(task=plain(gy.flatten()), domain=plain(gd.flatten()),
                                   combined=plain((gy - lam * gd).flatten()))
        optimizer.zero_grad()
        zs, zt = model.feature(xs), model.feature(xt)
        task = F.binary_cross_entropy_with_logits(model.label(zs), ys)
        domain = 0.5 * (
            F.binary_cross_entropy_with_logits(
                model.domain(GradientReverse.apply(zs, lam)), torch.zeros_like(ys))
            + F.binary_cross_entropy_with_logits(
                model.domain(GradientReverse.apply(zt, lam)), torch.ones_like(ys)))
        (task + domain).backward()
        optimizer.step()
    return dict(lam=lam, lr=lr, source=plain(xs), target=plain(xt),
                first_feature_gradients=first_gradients, rows=rows)


def entropy_step(logit=math.log(1.5), lr=0.5):
    u = torch.tensor(logit, dtype=DTYPE, requires_grad=True)
    p = torch.sigmoid(u)
    entropy = F.softplus(u) - p * u
    gradient = torch.autograd.grad(entropy, u)[0]
    new_u = u.detach() - lr * gradient
    new_p = torch.sigmoid(new_u)
    new_entropy = F.softplus(new_u) - new_p * new_u
    return dict(logit=logit, probability=p.item(), entropy=entropy.item(),
                gradient=gradient.item(), analytic_gradient=(-u * p * (1 - p)).item(),
                lr=lr, new_logit=new_u.item(), new_probability=new_p.item(),
                new_entropy=new_entropy.item())


def local_consistency(weight=2.0, x=0.2, epsilon=0.5):
    """For a scalar linear logit, Bernoulli KL is convex in the perturbation."""
    u = torch.tensor(weight * x, dtype=DTYPE)
    teacher = torch.sigmoid(u)
    entropy = F.softplus(u) - teacher * u
    rows = []
    for perturbation in (-epsilon, 0.0, epsilon):
        changed_logit = torch.tensor(weight * (x + perturbation), dtype=DTYPE)
        cross_entropy = F.softplus(changed_logit) - teacher * changed_logit
        kl = cross_entropy - entropy
        rows.append(dict(perturbation=perturbation, x=x + perturbation,
                         probability=torch.sigmoid(changed_logit).item(), kl=kl.item()))
    return dict(weight=weight, x=x, epsilon=epsilon, teacher_probability=teacher.item(),
                rows=rows, maximum_kl=max(r["kl"] for r in rows))


class TinyMCD(nn.Module):
    def __init__(self, bias_gap=0.5):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0., dtype=DTYPE))
        self.head1 = nn.Linear(1, 1).double()
        self.head2 = nn.Linear(1, 1).double()
        with torch.no_grad():
            self.head1.weight.fill_(2.0)
            self.head2.weight.fill_(2.0)
            self.head1.bias.fill_(-bias_gap)
            self.head2.bias.fill_(bias_gap)

    def probabilities(self, inputs):
        z = inputs + self.offset
        p1 = torch.sigmoid(self.head1(z))
        p2 = torch.sigmoid(self.head2(z))
        return p1, p2

    def losses(self, xs, ys, xt):
        zs = xs + self.offset
        source = (F.binary_cross_entropy_with_logits(self.head1(zs), ys)
                  + F.binary_cross_entropy_with_logits(self.head2(zs), ys))
        p1, p2 = self.probabilities(xt)
        # K=2: mean absolute difference of [1-p1,p1] and [1-p2,p2].
        discrepancy = (p1 - p2).abs().mean()
        return source, discrepancy


def mcd_cycle(target=0.2, bias_gap=0.5, lr=0.1, c_steps=4):
    xs = torch.tensor([[-1.], [1.]], dtype=DTYPE)
    ys = torch.tensor([[0.], [1.]], dtype=DTYPE)
    xt = torch.tensor([[target]], dtype=DTYPE)
    model = TinyMCD(bias_gap)
    feature_optimizer = torch.optim.SGD([model.offset], lr=lr)
    head_optimizer = torch.optim.SGD(
        list(model.head1.parameters()) + list(model.head2.parameters()), lr=lr)
    rows, updates = [], []

    def snapshot(stage):
        with torch.no_grad():
            source, discrepancy = model.losses(xs, ys, xt)
            p1, p2 = model.probabilities(xt)
            rows.append(dict(stage=stage, offset=model.offset.item(),
                             w1=model.head1.weight.item(), b1=model.head1.bias.item(),
                             w2=model.head2.weight.item(), b2=model.head2.bias.item(),
                             source_loss=source.item(), discrepancy=discrepancy.item(),
                             target_feature=(xt + model.offset).item(),
                             p1=p1.item(), p2=p2.item()))

    def step(stage, objective, update_feature, update_heads):
        feature_optimizer.zero_grad()
        head_optimizer.zero_grad()
        objective.backward()
        updates.append(dict(stage=stage, objective=objective.item(),
                            offset_gradient=None if model.offset.grad is None else model.offset.grad.item(),
                            w1_gradient=None if model.head1.weight.grad is None else model.head1.weight.grad.item(),
                            b1_gradient=None if model.head1.bias.grad is None else model.head1.bias.grad.item(),
                            w2_gradient=None if model.head2.weight.grad is None else model.head2.weight.grad.item(),
                            b2_gradient=None if model.head2.bias.grad is None else model.head2.bias.grad.item()))
        if update_feature:
            feature_optimizer.step()
        if update_heads:
            head_optimizer.step()
        snapshot(stage)

    snapshot("initial")
    source, _ = model.losses(xs, ys, xt)
    step("A", source, True, True)
    model.offset.requires_grad_(False)
    source, discrepancy = model.losses(xs, ys, xt)
    step("B", source - discrepancy, False, True)
    model.offset.requires_grad_(True)
    model.head1.requires_grad_(False)
    model.head2.requires_grad_(False)
    for index in range(c_steps):
        _, discrepancy = model.losses(xs, ys, xt)
        step(f"C{index + 1}", discrepancy, True, False)
    model.head1.requires_grad_(True)
    model.head2.requires_grad_(True)
    return dict(target=target, bias_gap=bias_gap, lr=lr, c_steps=c_steps,
                rows=rows, updates=updates)


def ttt_linear(lr=0.1, main_target=2.0, auxiliary_target=3.0):
    """Paper section 4, scalar form A=v=w=x=1 before the auxiliary step."""
    a = 1.0
    main_gradient = a - main_target
    auxiliary_gradient = a - auxiliary_target
    after = a - lr * auxiliary_gradient
    return dict(lr=lr, main_target=main_target, auxiliary_target=auxiliary_target,
                before=a, after=after, main_gradient=main_gradient,
                auxiliary_gradient=auxiliary_gradient,
                gradient_inner_product=main_gradient * auxiliary_gradient,
                main_loss_before=0.5 * (a - main_target) ** 2,
                main_loss_after=0.5 * (after - main_target) ** 2,
                auxiliary_loss_before=0.5 * (a - auxiliary_target) ** 2,
                auxiliary_loss_after=0.5 * (after - auxiliary_target) ** 2)


class RotationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(nn.Flatten(), nn.Linear(16, 12), nn.Tanh()).double()
        self.label = nn.Linear(12, 2).double()
        self.rotation = nn.Linear(12, 4).double()


def glyphs():
    return torch.tensor([
        [[1., 0., 0., 0.],
         [1., 0., 0., 0.],
         [1., 0., 0., 0.],
         [1., 1., 1., 0.]],
        [[1., 1., 1., 0.],
         [0., 1., 0., 0.],
         [0., 1., 0., 0.],
         [0., 1., 0., 0.]],
    ], dtype=DTYPE).unsqueeze(1)


def rotation_batch(images):
    # Concatenate angle groups: all 0 degrees, all 90, then 180 and 270.
    rotated = torch.cat([torch.rot90(images, k, dims=(-2, -1)) for k in range(4)])
    labels = torch.arange(4, dtype=torch.long).repeat_interleave(len(images))
    return rotated, labels


def train_rotation_model(seed=2021, train_steps=200, train_lr=0.1):
    torch.manual_seed(seed)
    base = glyphs().repeat_interleave(16, dim=0)
    labels = torch.tensor([0] * 16 + [1] * 16, dtype=torch.long)
    amplitude = 0.8 + 0.4 * torch.rand((32, 1, 1, 1), dtype=DTYPE)
    background = 0.1 * torch.rand((32, 1, 1, 1), dtype=DTYPE) - 0.05
    images = amplitude * base + background + 0.03 * torch.randn_like(base)
    rotated, angles = rotation_batch(images)
    model = RotationModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=train_lr)
    rows = []

    def losses():
        main = F.cross_entropy(model.label(model.feature(images)), labels)
        auxiliary = F.cross_entropy(model.rotation(model.feature(rotated)), angles)
        return main, auxiliary

    for step in range(train_steps + 1):
        if step in {0, 1, 10, 50, train_steps}:
            with torch.no_grad():
                main, auxiliary = losses()
                rows.append(dict(step=step, main_loss=main.item(),
                                 rotation_loss=auxiliary.item(),
                                 main_accuracy=(model.label(model.feature(images)).argmax(1)
                                                == labels).double().mean().item(),
                                 rotation_accuracy=(model.rotation(model.feature(rotated)).argmax(1)
                                                    == angles).double().mean().item()))
        if step == train_steps:
            break
        optimizer.zero_grad()
        main, auxiliary = losses()
        (main + auxiliary).backward()
        optimizer.step()
    return model, dict(seed=seed, train_steps=train_steps, train_lr=train_lr,
                       source_shape=list(images.shape),
                       rotation_shape=list(rotated.shape),
                       angle_counts=torch.bincount(angles).tolist(),
                       parameters=sum(p.numel() for p in model.parameters()),
                       rows=rows)


def adapt_one_image(model, image, steps=10, lr=0.05):
    """Only self-supervised angles enter this training function."""
    model.label.requires_grad_(False)
    model.rotation.requires_grad_(False)
    model.feature.requires_grad_(True)
    model.zero_grad()
    optimizer = torch.optim.SGD(model.feature.parameters(), lr=lr)
    rotated, angle_labels = rotation_batch(image)
    rows = []
    for step in range(steps + 1):
        with torch.no_grad():
            features = model.feature(rotated)
            loss = F.cross_entropy(model.rotation(features), angle_labels)
            probabilities = model.label(model.feature(image)).softmax(1)[0]
            rows.append(dict(step=step, rotation_loss=loss.item(),
                             probabilities=plain(probabilities),
                             predicted_class=int(probabilities.argmax())))
        if step == steps:
            break
        optimizer.zero_grad()
        loss = F.cross_entropy(model.rotation(model.feature(rotated)), angle_labels)
        loss.backward()
        optimizer.step()
    return rows


def ttt_images(contrast=0.35, background=0.45, test_steps=10, test_lr=0.05,
               seed=2021, train_steps=200):
    base_model, training = train_rotation_model(seed=seed, train_steps=train_steps)
    clean = glyphs()
    target_images = contrast * clean + background
    pretrained = copy.deepcopy(base_model.state_dict())
    base_feature = torch.cat([p.detach().flatten() for p in base_model.feature.parameters()])
    modes = {}
    for mode, order in [("standard", [0, 1]), ("online", [0, 1]), ("online_reversed", [1, 0])]:
        model = copy.deepcopy(base_model)
        samples = []
        for index in order:
            if mode == "standard":
                model.load_state_dict(pretrained)
            feature_before = torch.cat([p.detach().flatten() for p in model.feature.parameters()])
            # Synthetic labels are inspected for evaluation, outside the adaptation function.
            image = target_images[index:index + 1]
            label = torch.tensor([index], dtype=torch.long)
            main_loss = F.cross_entropy(model.label(model.feature(image)), label)
            rotated, angles = rotation_batch(image)
            auxiliary_loss = F.cross_entropy(model.rotation(model.feature(rotated)), angles)
            main_gradient = torch.autograd.grad(main_loss, tuple(model.feature.parameters()))
            auxiliary_gradient = torch.autograd.grad(auxiliary_loss, tuple(model.feature.parameters()))
            gradient_inner_product = sum((gm * ga).sum() for gm, ga in zip(main_gradient, auxiliary_gradient)).item()
            main_before = main_loss.item()
            trace = adapt_one_image(model, image, test_steps, test_lr)
            with torch.no_grad():
                main_after = F.cross_entropy(model.label(model.feature(image)), label).item()
            feature_after = torch.cat([p.detach().flatten() for p in model.feature.parameters()])
            samples.append(dict(class_name=["L", "T"][index], hidden_class_for_evaluation=index,
                                start_distance_from_pretrained=(feature_before - base_feature).norm().item(),
                                feature_update_norm=(feature_after - feature_before).norm().item(),
                                main_loss_before=main_before, main_loss_after=main_after,
                                gradient_inner_product=gradient_inner_product, trace=trace))
        head_change = max((model.state_dict()[key] - pretrained[key]).abs().max().item()
                          for key in pretrained if key.startswith(("label.", "rotation.")))
        modes[mode] = dict(order=order, samples=samples, max_head_parameter_change=head_change)
    return dict(training=training, contrast=contrast, background=background,
                test_steps=test_steps, test_lr=test_lr, target_shape=list(target_images.shape),
                clean_images=plain(clean[:, 0]), target_images=plain(target_images[:, 0]),
                first_image_rotations=plain(rotation_batch(target_images[:1])[0][:, 0]),
                rotation_labels=rotation_batch(target_images[:1])[1].tolist(), modes=modes)


def calculations():
    torch.set_num_threads(1)
    return {
        "description": "2021 domain-adaptation teaching examples; CPU float64; natural logarithms.",
        "feature_shapes": feature_shapes(),
        "fine_tuning": fine_tuning(),
        "fine_tuning_without_anchor": fine_tuning(beta=0.0),
        "scalar_dann": scalar_dann(),
        "scalar_dann_lambda0": scalar_dann(lam=0.0),
        "scalar_dann_lambda1": scalar_dann(lam=1.0),
        "coordinate_dann": coordinate_dann(),
        "coordinate_source_only": coordinate_dann(lam=0.0),
        "entropy": entropy_step(),
        "entropy_symmetric": entropy_step(logit=0.0),
        "local_consistency": local_consistency(),
        "mcd": mcd_cycle(),
        "mcd_identical_heads": mcd_cycle(bias_gap=0.0),
        "mcd_target_negative": mcd_cycle(target=-0.2),
        "ttt_linear": ttt_linear(),
        "ttt_linear_opposing_gradient": ttt_linear(auxiliary_target=0.0),
        "ttt_linear_large_step": ttt_linear(lr=2.0),
        "ttt_images": ttt_images(),
        "ttt_images_lr01": ttt_images(test_lr=0.1),
    }


def configure_plot_style():
    from matplotlib import font_manager
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False})


def plot_fine_tuning(experiments):
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for result in experiments:
        label = f"β={result['beta']:g}，lr={result['lr']:g}"
        line, = ax.plot([r["step"] for r in result["rows"]],
                        [r["theta"] for r in result["rows"]], "o-", label=label)
        ax.axhline(result["optimum"], color=line.get_color(), ls=":", alpha=.7)
    ax.set(xlabel="更新次數", ylabel="參數 θ",
           title="少量 target 資料：更新軌跡與平衡點（虛線）")
    ax.legend()
    return fig


def plot_coordinate_dann(experiments):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for result in experiments:
        rows = result["rows"]
        label = f"λ={result['lam']:g}"
        axes[0].plot([r["step"] for r in rows], [r["stroke"] for r in rows],
                     label=f"{label}：筆畫 a")
        axes[0].plot([r["step"] for r in rows], [r["background"] for r in rows],
                     "--", label=f"{label}：背景 b")
    axes[0].set(xlabel="更新次數", ylabel="F 的權重", title="F(s,c)=a·s+b·c")
    axes[0].legend(fontsize=10)
    result = experiments[-1]
    for row, y in [(result["rows"][0], 1), (result["rows"][-1], 0)]:
        axes[1].scatter(row["source_features"], [y + .08] * 2, c="#2471a3", marker="o", s=85)
        axes[1].scatter(row["target_features"], [y - .08] * 2, c="#e26a28", marker="s", s=85)
        for features, dy in [(row["source_features"], .08), (row["target_features"], -.08)]:
            for z, name in zip(features, ["類別 0", "類別 1"]):
                axes[1].annotate(name, (z, y + dy), xytext=(0, 8 if dy > 0 else -18),
                                 textcoords="offset points", ha="center", fontsize=9)
    axes[1].axvline(0, color="#333", lw=1, ls=":")
    axes[1].set(yticks=[0, 1],
                 yticklabels=[f"{result['rows'][-1]['step']} 步後", "更新前"],
                 ylim=(-.5, 1.5), xlabel="特徵 z",
                 title=f"λ={result['lam']:g}；藍圓 source／橘方 target")
    return fig


def plot_feature_gradients(result):
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    values = result["first_feature_gradients"]
    x = np.arange(2)
    for shift, key, label in [(-.23, "task", "任務梯度"), (0, "domain", "來源梯度"),
                              (.23, "combined", f"任務 - {result['lam']:g}×來源")]:
        bars = ax.bar(x + shift, values[key], .22, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax.axhline(0, color="#333", lw=.8)
    ax.set(xticks=x, xticklabels=["筆畫權重 a", "背景權重 b"], ylabel="梯度",
           title="第一步：三種梯度在兩個座標上的數值")
    ax.legend(loc="lower right", fontsize=10)
    ax.margins(y=.12)
    return fig


def plot_mcd(result):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    rows = result["rows"]
    stages = [r["stage"] for r in rows]
    axes[0].plot(stages, [r["p1"] for r in rows], "o-", label="分類器 1")
    axes[0].plot(stages, [r["p2"] for r in rows], "s-", label="分類器 2")
    axes[0].set(ylabel="target 屬於類別 1 的機率",
                 title=f"target={result['target']:g}；bias_gap={result['bias_gap']:g}")
    axes[0].legend()
    axes[1].plot(stages, [r["discrepancy"] for r in rows], "o-", color="#7d3c98")
    axes[1].set(ylabel="d = |p1 - p2|", title="B 更新兩個頭，C 更新 F")
    return fig


def plot_entropy_local(entropy_result, local_result):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    e = entropy_result
    logits = np.linspace(min(-4., e["logit"], e["new_logit"]),
                          max(4., e["logit"], e["new_logit"]), 300)
    prob = 1 / (1 + np.exp(-logits))
    entropy = np.logaddexp(0, logits) - prob * logits
    axes[0].plot(logits, entropy, color="#2471a3")
    axes[0].scatter([e["logit"], e["new_logit"]], [e["entropy"], e["new_entropy"]],
                     c=["#e26a28", "#27ae60"], s=70, zorder=4)
    axes[0].set(xlabel="logit u", ylabel="H(p)（nats）",
                 title=f"p={e['probability']:.3f} → {e['new_probability']:.3f}；lr={e['lr']:g}")
    local = local_result
    teacher = local["teacher_probability"]
    r = np.linspace(-local["epsilon"], local["epsilon"], 300)
    changed = local["weight"] * (local["x"] + r)
    teacher_entropy = -teacher * math.log(teacher) - (1 - teacher) * math.log(1 - teacher)
    kl = np.logaddexp(0, changed) - teacher * changed - teacher_entropy
    axes[1].plot(r, kl, color="#7d3c98")
    for item in local["rows"]:
        axes[1].scatter(item["perturbation"], item["kl"], s=60)
    axes[1].set(xlabel="輸入擾動 r", ylabel="KL（nats）",
                 title=f"局部一致性：ε={local['epsilon']:g}，w={local['weight']:g}")
    return fig


def plot_rotation_labels(result):
    fig, axes = plt.subplots(2, 6, figsize=(13, 5), constrained_layout=True)
    for index, name in enumerate(["L", "T"]):
        target = np.asarray(result["target_images"][index])
        arrays = [result["clean_images"][index], target] + [np.rot90(target, k) for k in range(4)]
        titles = [f"來源 {name}", f"target {name}", "0° → 0", "90° → 1", "180° → 2", "270° → 3"]
        for ax, array, title in zip(axes[index], arrays, titles):
            ax.imshow(array, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"target = {result['contrast']:g} × 原圖 + {result['background']:g}", fontsize=14)
    return fig


def plot_ttt_modes(result):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {"L": "#2471a3", "T": "#e26a28"}
    for mode, ls in [("standard", "-"), ("online", "--")]:
        for sample in result["modes"][mode]["samples"]:
            rows = sample["trace"]
            label = f"{mode}：{sample['class_name']}"
            color = colors[sample["class_name"]]
            axes[0].plot([r["step"] for r in rows], [r["rotation_loss"] for r in rows],
                          ls, color=color, label=label)
            axes[1].plot([r["step"] for r in rows],
                          [r["probabilities"][sample["hidden_class_for_evaluation"]] for r in rows],
                          ls, color=color, label=label)
    axes[0].set(xlabel="單張圖片更新次數", ylabel="旋轉任務 CE", title="旋轉任務的更新軌跡")
    axes[1].set(xlabel="單張圖片更新次數", ylabel="正確 L／T 類別的機率", title="用自製圖的答案觀察 L/T 分類")
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    fig.suptitle(f"contrast={result['contrast']:g}；background={result['background']:g}；"
                 f"test lr={result['test_lr']:g}", fontsize=14)
    return fig


def make_figures(results, output_dir=FIGURES):
    configure_plot_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = [
        ("fine-tuning-anchor.png", plot_fine_tuning(
            [results["fine_tuning_without_anchor"], results["fine_tuning"]])),
        ("dann-stroke-background.png", plot_coordinate_dann(
            [results["coordinate_source_only"], results["coordinate_dann"]])),
        ("dann-feature-gradients.png", plot_feature_gradients(results["coordinate_dann"])),
        ("mcd-three-stages.png", plot_mcd(results["mcd"])),
        ("entropy-and-local-consistency.png", plot_entropy_local(
            results["entropy"], results["local_consistency"])),
        ("ttt-rotation-labels.png", plot_rotation_labels(results["ttt_images"])),
        ("ttt-standard-online.png", plot_ttt_modes(results["ttt_images"])),
    ]
    for name, fig in figures:
        fig.set_layout_engine(None)
        fig.set_dpi(150)
        fig.tight_layout(pad=1.3,h_pad=3.0)
        fig.savefig(output_dir / name, dpi=150)
        plt.close(fig)


def main():
    results = calculations()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(plain(results), ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    make_figures(results)
    print(json.dumps({
        "scalar_dann": results["scalar_dann"],
        "coordinate_dann_first": results["coordinate_dann"]["rows"][0],
        "coordinate_dann_last": results["coordinate_dann"]["rows"][-1],
        "mcd": results["mcd"],
        "ttt_training": results["ttt_images"]["training"],
        "ttt_summary": {mode: [{key: value for key, value in sample.items() if key != "trace"}
                              for sample in data["samples"]]
                        for mode, data in results["ttt_images"]["modes"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
