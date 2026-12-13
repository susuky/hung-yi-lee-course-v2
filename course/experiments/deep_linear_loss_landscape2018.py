"""可重算範例：2018 Deep Linear Network 與 ReLU local minima。
執行：.venv/Scripts/python.exe experiments/deep_linear_loss_landscape2018.py
只有 NumPy / Matplotlib；資料與公式均寫在本檔。
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets/figures/deep-linear-loss-landscape-2018"

def product_except(w, excluded):
    return float(np.prod([v for i, v in enumerate(w) if i not in excluded]))

def linear_loss(w):
    return float((1 - np.prod(w)) ** 2)

def linear_grad(w):
    w = np.asarray(w, dtype=float)
    p = np.prod(w)
    return np.array([-2 * (1 - p) * product_except(w, {i}) for i in range(len(w))])

def linear_hessian(w):
    w = np.asarray(w, dtype=float)
    p = np.prod(w)
    q = np.array([product_except(w, {i}) for i in range(len(w))])
    h = 2 * np.outer(q, q)
    for i in range(len(w)):
        for j in range(len(w)):
            if i != j:
                h[i, j] -= 2 * (1 - p) * product_except(w, {i, j})
    return h

def finite_difference_check(w, eps=1e-5):
    w = np.asarray(w, dtype=float)
    eye = np.eye(len(w))
    gn = np.array([(linear_loss(w + eps * e) - linear_loss(w - eps * e)) / (2 * eps) for e in eye])
    hn = np.column_stack([(linear_grad(w + eps * e) - linear_grad(w - eps * e)) / (2 * eps) for e in eye])
    return {"w": w.tolist(), "gradient_max_abs_error": float(np.max(np.abs(gn - linear_grad(w)))),
            "hessian_max_abs_error": float(np.max(np.abs(hn - linear_hessian(w))))}

def adam(w0, steps=10000, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
    w = np.array(w0, dtype=float)
    m = np.zeros_like(w); v = np.zeros_like(w)
    history = [linear_loss(w)]
    first_small_loss = None
    for t in range(1, steps + 1):
        g = linear_grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        mh = m / (1 - beta1 ** t)
        vh = v / (1 - beta2 ** t)
        w = w - lr * mh / (np.sqrt(vh) + eps)
        history.append(linear_loss(w))
        if first_small_loss is None and history[-1] < 1e-8:
            first_small_loss = t
    return w, np.array(history), first_small_loss

def relu_predict(x, theta):
    a, b, c, d = theta
    return c * np.maximum(a * np.asarray(x) + b, 0) + d

def relu_loss(x, y, theta):
    return float(np.sum((relu_predict(x, theta) - y) ** 2))

def relu_grad(x, y, theta):
    a, b, c, d = theta
    x = np.asarray(x); y = np.asarray(y)
    z = a * x + b
    active = (z > 0).astype(float)
    r = c * np.maximum(z, 0) + d - y
    return 2 * np.array([np.sum(r * c * active * x), np.sum(r * c * active),
                         np.sum(r * np.maximum(z, 0)), np.sum(r)])

def gaussian_relu_kernel(u, v):
    u = np.asarray(u); v = np.asarray(v)
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm == 0:
        return 0.0
    theta = np.arccos(np.clip(np.dot(u, v) / norm, -1, 1))
    return float(norm * (np.sin(theta) + (np.pi - theta) * np.cos(theta)) / (2 * np.pi))

def teacher_loss(student, teacher):
    ww = sum(gaussian_relu_kernel(w, v) for w in student for v in student)
    wv = sum(gaussian_relu_kernel(w, v) for w in student for v in teacher)
    vv = sum(gaussian_relu_kernel(w, v) for w in teacher for v in teacher)
    return float(0.5 * ww - wv + 0.5 * vv)

def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=100, facecolor="white")
    plt.close(fig)

def main():
    checks = [finite_difference_check(w) for w in [[0, 0], [0, 0, 0], [0, 0, 2],
                                                  [.7, -.8], [.7, -.8, 1.2], [2, .5]]]
    assert max(c["gradient_max_abs_error"] for c in checks) < 1e-7
    assert max(c["hessian_max_abs_error"] for c in checks) < 1e-7
    hessian_cases = []
    for w in [[0, 0], [2, .5], [0, 0, 0], [0, 0, 2]]:
        h = linear_hessian(w)
        hessian_cases.append({"w": w, "loss": linear_loss(w), "gradient": linear_grad(w).tolist(),
                              "hessian": h.tolist(), "eigenvalues": np.linalg.eigvalsh(h).tolist()})
    cases = [(2, 0.0), (2, 1e-12), (3, 1e-12), (11, .01), (11, .5)]
    adam_results = []; histories = []
    for depth, initial in cases:
        initial_w = np.full(depth, initial)
        final_w, loss_history, first = adam(initial_w)
        result = {"weights": depth, "hidden_layers": depth - 1, "initial": initial,
                  "initial_gradient_component": float(linear_grad(initial_w)[0]),
                  "final_loss": float(loss_history[-1]), "minimum_loss": float(loss_history.min()),
                  "first_step_loss_below_1e-8": first, "final_w": final_w.tolist()}
        adam_results.append(result); histories.append(loss_history)
    x = np.array([-1, 1, 3, 4, 5], dtype=float)
    y = np.array([3, -3, 0, 1, 2], dtype=float)
    red = (1, -3, 1, 0); blue = (-7, -4, 1, 0)
    relu_rows = [{"x": float(a), "target": float(b), "red_prediction": float(c),
                  "red_squared_error": float((c - b) ** 2), "blue_prediction": float(d),
                  "blue_squared_error": float((d - b) ** 2)}
                 for a, b, c, d in zip(x, y, relu_predict(x, red), relu_predict(x, blue))]
    assert relu_loss(x, y, red) == 18 and relu_loss(x, y, blue) == 14
    # Same function along a positive rescaling: (a,b,c) -> (q*a,q*b,c/q).
    scale_examples = [{"q": q, "loss": relu_loss(x, y, (q, -3*q, 1/q, 0))} for q in [.5, .9, 1, 1.1, 2]]
    # Deterministic grid supports the algebraic local-minimum argument in the lesson.
    perturb_losses = [relu_loss(x, y, np.array(red) + delta)
                      for delta in np.array(np.meshgrid(*([[-.05, 0, .05]] * 4))).T.reshape(-1, 4)]
    dead_x = np.array([-1, 1]); dead_y = np.array([-1, 1])
    dead = (0, -2, 1, 0); alive = (1, 0, 2, -1)
    X = np.array([[1., 1.]])
    Y = np.array([[1., 2.]])
    best_product = np.linalg.lstsq(X.T, Y.T, rcond=None)[0]
    teacher = np.eye(2)
    matched_student = np.vstack([teacher, np.zeros((1, 2))])
    teacher_case = {"teacher": teacher.tolist(), "student": matched_student.tolist(),
                    "exact_population_loss": teacher_loss(matched_student, teacher)}
    assert abs(teacher_case["exact_population_loss"]) < 1e-12

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 7.2), constrained_layout=True)
    grid = np.linspace(-2, 2, 401)
    a, b = np.meshgrid(grid, grid)
    cs = axs[0].contourf(a, b, (1 - a*b)**2, levels=[0,.05,.2,.5,1,2,4,9,25], cmap="Blues")
    axs[0].plot(grid, grid, color="#c74720", label="w2 = w1: descent near 0")
    axs[0].plot(grid, -grid, color="#7b3bb0", label="w2 = -w1: ascent near 0")
    axs[0].scatter([0,1,-1], [0,1,-1], color="black", s=35)
    axs[0].set(xlim=(-2,2), ylim=(-2,2), xlabel="w1", ylabel="w2", title="Same linear function, factorized parameters")
    axs[0].legend(fontsize=9, loc="upper left")
    fig.colorbar(cs, ax=axs[0], label="Loss")
    t = np.linspace(-.7, .7, 301)
    for depth, color in [(2,"#22729b"),(3,"#b04b19"),(11,"#6d3ea1")]:
        axs[1].plot(t, (1-t**depth)**2 - 1, label=f"{depth} weights: L(t,...,t)-1", color=color)
    axs[1].axhline(0, color="#aaa", lw=1); axs[1].axvline(0, color="#aaa", lw=1)
    axs[1].set(xlabel="Shared weight t", ylabel="Loss change from the origin", title="Extra factors flatten the origin")
    axs[1].legend(fontsize=10)
    save_fig(fig, "01-factorization-and-flatness.png")

    fig, axs = plt.subplots(1, 2, figsize=(12.8, 7.2), constrained_layout=True)
    for result, hist in zip(adam_results, histories):
        label=f"K={result['weights']}, init={result['initial']:g}"
        axs[0].plot(hist, label=label)
        axs[1].plot(np.maximum(hist, 1e-32), label=label)
    axs[0].set(xlabel="Adam update", ylabel="Loss", title="Early updates (same five runs)", xlim=(0,300), ylim=(-.03,1.05))
    axs[1].set(xlabel="Adam update", ylabel="Loss (floor 1e-32 for display)", yscale="log", title="Same runs, log step and loss", xscale="log", xlim=(1,10000))
    axs[0].legend(fontsize=9); axs[1].legend(fontsize=9)
    save_fig(fig, "02-adam-initialization.png")

    fig, ax = plt.subplots(figsize=(12.8,7.2), constrained_layout=True)
    xs = np.linspace(-1.4,5.4,500)
    ax.plot(xs,relu_predict(xs,red),color="#c63337",lw=2.5,label="Red: ReLU(x - 3), SSE = 18")
    ax.plot(xs,relu_predict(xs,blue),color="#205aa7",lw=2.5,label="Blue: ReLU(-7x - 4), SSE = 14")
    ax.scatter(x,y,s=80,color="#202020",zorder=3,label="Five training points")
    for xi,yi in zip(x,y): ax.annotate(f"({xi:g}, {yi:g})",(xi,yi),xytext=(7,8),textcoords="offset points")
    ax.axhline(0,color="#aaa",lw=1); ax.set(xlabel="x",ylabel="Prediction / target",ylim=(-4,6),title="A ReLU local minimum with a better solution elsewhere")
    ax.legend(loc="upper right")
    save_fig(fig,"03-relu-five-points.png")

    fig, axs = plt.subplots(1,2,figsize=(12.8,7.2),constrained_layout=True)
    depth = np.arange(2,12)
    for initial,color in [(.1,"#22729b"),(.01,"#b04b19")]:
        vals=[abs(linear_grad(np.full(k,initial))[0]) for k in depth]
        axs[0].plot(depth,vals,"o-",label=f"All weights = {initial}",color=color)
    axs[0].set(xlabel="Number of weights K",ylabel="Absolute gradient of one weight",yscale="log",title="Each derivative contains K - 1 factors",xticks=depth)
    axs[0].legend()
    ds=np.linspace(-1,1,201)
    vals=[relu_loss(dead_x,dead_y,(0,-2,1,d)) for d in ds]
    axs[1].plot(ds,vals,label="Dead hidden unit: SSE = 2 + 2d^2",color="#7b3bb0")
    axs[1].scatter([0],[2],color="black")
    axs[1].set(xlabel="Output bias d",ylabel="Loss",title="Hidden gradients stop; output bias fits the mean")
    axs[1].legend()
    save_fig(fig,"04-gradients-and-dead-relu.png")

    results = {"loss_convention": "Squared-error sum for scalar and five-point examples; one-half population MSE for teacher-student.",
               "finite_difference_checks": checks, "hessian_cases": hessian_cases,
               "adam_settings": {"steps":10000,"lr":.01,"beta1":.9,"beta2":.999,"epsilon":1e-8,
                                 "initial_moments":"zero","dtype":"float64","initialization":"all weights equal, deterministic"},
               "adam_results": adam_results, "relu_five_points": relu_rows,
               "relu_red_loss":relu_loss(x,y,red),"relu_blue_loss":relu_loss(x,y,blue),
               "relu_rescaling":scale_examples,"small_grid_min_loss":float(min(perturb_losses)),
               "dead_relu":{"theta":dead,"loss":relu_loss(dead_x,dead_y,dead),
                            "gradient":relu_grad(dead_x,dead_y,dead).tolist(),
                            "active_alternative_theta":alive,"active_alternative_loss":relu_loss(dead_x,dead_y,alive)},
               "nonzero_linear_global_minimum":{"X":X.tolist(),"Y":Y.tolist(),"best_product":float(best_product[0,0]),
                                                "sse":float(np.sum((best_product@X-Y)**2))},
               "teacher_student":teacher_case,
               "plots":[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.png"))]}
    out=ROOT/"sources/notes/20261114-evening-deep-linear-results.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
