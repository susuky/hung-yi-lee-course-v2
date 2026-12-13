from pathlib import Path
import json, ast, sys
import numpy as np

follow = json.loads(Path("experiments/morning_trainingtip2025_follow_along.ipynb").read_text(encoding="utf-8"))
ns = {"np": np}
exec("".join(follow["cells"][3]["source"]), ns)
original = json.loads(Path("sources/notebooks/morning-trainingtip2025-original.ipynb").read_text(encoding="utf-8"))
source_ns = {"np": np}
for index in [9, 13]:
    tree = ast.parse("".join(original["cells"][index]["source"]))
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)], type_ignores=[])
    exec(compile(functions, f"original-cell-{index}", "exec"), source_ns)

def scalar_run(lr):
    w, b = -2, 2.5
    sw = sb = 0
    path, losses = [[w, b]], [source_ns["rosenbrock_function"](w, b)]
    for _ in range(1000):
        gw, gb = source_ns["gradient_rosenbrock"](w, b)
        w, b, sw, sb = source_ns["rmsprop_optimizer"](w, b, gw, gb, sw, sb, lr, .9)
        path.append([w, b])
        losses.append(source_ns["rosenbrock_function"](w, b))
    return np.array(path), np.array(losses)

def vector_variant(lr, square_grouping, pow_gradient):
    theta = np.array([-2, 2.5])
    sq = np.zeros_like(theta)
    path = [theta.copy()]
    for _ in range(1000):
        w, b = theta
        ws = w**2 if pow_gradient else w*w
        g = np.array([-2*(1-w)-400*w*(b-ws), 200*(b-ws)])
        sq = .9*sq+(1-.9)*(g**2) if square_grouping else .9*sq+(1-.9)*g*g
        theta -= lr*g/(np.sqrt(sq)+1e-8)
        path.append(theta.copy())
    return np.array(path)

out = {
    "python": sys.version.split()[0], "python_executable": sys.executable, "numpy": np.__version__,
    "start": [-2, 2.5], "alpha": .9, "square_average_initial": [0, 0], "steps": 1000,
    "source_cells_zero_based": [9, 13], "follow_along_definition_cell_zero_based": 3,
    "runs": []
}
for lr in [1, .01]:
    p, losses = scalar_run(lr)
    run = ns["optimize"](ns["banana_loss"], ns["banana_grad"], [-2, 2.5], "rms", lr, 1000)
    q = run["path"]
    different = np.flatnonzero(np.any(p != q, axis=1))
    first = int(different[0]) if len(different) else None
    row = {
        "lr": lr,
        "original_scalar_final_loss": float(losses[-1]),
        "original_scalar_last": p[-1].tolist(),
        "follow_along_vector_final_loss": float(run["loss"][-1]),
        "follow_along_vector_last": q[-1].tolist(),
        "first_different_update": first,
        "max_parameter_difference_first_update": None if first is None else float(np.max(np.abs(p[first]-q[first]))),
        "first_scalar": None if first is None else p[first].tolist(),
        "first_vector": None if first is None else q[first].tolist(),
        "variants": []
    }
    for square in [False, True]:
        for power in [False, True]:
            variant = vector_variant(lr, square, power)
            diff = np.flatnonzero(np.any(variant != p, axis=1))
            row["variants"].append({
                "group_square_before_coefficient": square, "use_w_power_two": power,
                "first_difference_from_scalar": int(diff[0]) if len(diff) else None,
                "final_loss": float(ns["banana_loss"](variant[-1])),
                "last_parameters": variant[-1].tolist()
            })
    out["runs"].append(row)
Path("sources/notes/trainingtip2025-rms-operation-order-peer-20261112.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
