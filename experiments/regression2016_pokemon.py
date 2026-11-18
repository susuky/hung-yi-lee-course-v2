"""2016 Regression: indicator features and a fixed OpenIntro data split.

Run from the project folder:
    python experiments/regression2016_pokemon.py
All candidates, the split seed, and the validation criterion are fixed below.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/regression2016-pokemon-go.csv"
OUTPUT = ROOT / "experiments/output/regression2016-pokemon"
FIGURES = ROOT / "assets/figures/regression2016-pokemon"
SPECIES = ("Pidgey", "Weedle", "Caterpie", "Eevee")
SPLIT_COUNTS = ((23, 8, 8), (12, 4, 4), (6, 2, 2), (4, 1, 1))
ALPHAS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
SEED = 2016


def load_data(path=DATA):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric = {key: np.array([float(row[key]) for row in rows])
               for key in ("cp", "hp", "height", "weight", "cp_new")}
    species = np.array([row["species"] for row in rows])
    indicators = (species[:, None] == np.array(SPECIES)[None, :]).astype(float)
    return rows, numeric, species, indicators


def split_indices(species):
    rng = np.random.default_rng(SEED)
    parts = {name: [] for name in ("train", "validation", "test")}
    for kind, counts in zip(SPECIES, SPLIT_COUNTS):
        order = rng.permutation(np.flatnonzero(species == kind))
        n_train, n_valid, n_test = counts
        pieces = (order[:n_train],
                  order[n_train:n_train+n_valid],
                  order[n_train+n_valid:n_train+n_valid+n_test])
        for name, piece in zip(parts, pieces):
            parts[name].extend(piece.tolist())
    return {name: np.array(sorted(indices), dtype=int)
            for name, indices in parts.items()}


def base_design(cp, indicators, kind):
    u = np.asarray(cp) / 100.0
    if kind.startswith("cp-poly-"):
        degree = int(kind.rsplit("-", 1)[1])
        return np.column_stack([u**power for power in range(degree + 1)])
    if kind == "species-intercepts":
        return np.column_stack([indicators, u])
    if kind == "species-interactions":
        return np.column_stack([indicators, indicators*u[:, None]])
    raise ValueError(kind)


def extended_design(numeric, indicators):
    cp = numeric["cp"]
    pieces = [indicators, indicators*cp[:, None],
              indicators*(cp**2)[:, None]]
    for key in ("hp", "height", "weight"):
        pieces.extend([numeric[key][:, None], (numeric[key]**2)[:, None]])
    return np.column_stack(pieces)


def metrics(prediction, target):
    error = prediction-target
    return {"count": len(target), "SSE": float(error@error),
            "MSE": float(np.mean(error**2)),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "MAE": float(np.mean(abs(error)))}


def fit_candidates(numeric, indicators, parts):
    target = numeric["cp_new"]
    train, validation = parts["train"], parts["validation"]
    records = []
    predictions = {}
    names = [f"cp-poly-{d}" for d in range(1, 6)]
    names += ["species-intercepts", "species-interactions"]
    for name in names:
        design = base_design(numeric["cp"], indicators, name)
        beta, _, rank, _ = np.linalg.lstsq(design[train], target[train], rcond=None)
        prediction = design@beta
        records.append({"name": name, "parameters": design.shape[1],
                        "training_rank": int(rank), "coefficients": beta.tolist(),
                        "train": metrics(prediction[train], target[train]),
                        "validation": metrics(prediction[validation], target[validation])})
        predictions[name] = prediction

    raw = extended_design(numeric, indicators)
    means = raw[train, 4:].mean(axis=0)
    scales = raw[train, 4:].std(axis=0, ddof=0)
    design = raw.copy()
    design[:, 4:] = (raw[:, 4:]-means)/scales
    penalty = np.diag([0.0]*4+[1.0]*14)
    for alpha in ALPHAS:
        name = f"extended-ridge-{alpha:g}"
        augmented = np.vstack([design[train], np.sqrt(alpha)*penalty])
        targets = np.r_[target[train], np.zeros(18)]
        beta, _, rank, _ = np.linalg.lstsq(augmented, targets, rcond=None)
        prediction = design@beta
        raw_beta = beta.copy()
        raw_beta[4:] = beta[4:]/scales
        raw_beta[:4] -= np.sum(beta[4:]*means/scales)
        norm2 = float(beta[4:]@beta[4:])
        record = {"name": name, "parameters": 18, "alpha": alpha,
                  "augmented_rank": int(rank), "coefficients": beta.tolist(),
                  "raw_feature_coefficients": raw_beta.tolist(),
                  "slope_norm_squared": norm2,
                  "train": metrics(prediction[train], target[train]),
                  "validation": metrics(prediction[validation], target[validation])}
        record["training_objective"] = record["train"]["SSE"]+alpha*norm2
        records.append(record)
        predictions[name] = prediction

    # Selection uses the validation rows. The test rows enter the next block.
    chosen = min(records, key=lambda item: item["validation"]["MAE"])["name"]
    ridge_records = [item for item in records if "alpha" in item]
    chosen_ridge = min(ridge_records, key=lambda item: item["validation"]["MAE"])["name"]
    test = parts["test"]
    for record in records:
        record["test"] = metrics(predictions[record["name"]][test], target[test])
    transform = {"columns": [
        "Pidgey bias", "Weedle bias", "Caterpie bias", "Eevee bias",
        "Pidgey cp", "Weedle cp", "Caterpie cp", "Eevee cp",
        "Pidgey cp^2", "Weedle cp^2", "Caterpie cp^2", "Eevee cp^2",
        "hp", "hp^2", "height", "height^2", "weight", "weight^2"],
        "training_means_of_last14": means.tolist(),
        "training_stds_of_last14": scales.tolist(), "ddof": 0,
        "unpenalized_columns": [0, 1, 2, 3],
        "objective": "sum squared errors + alpha * sum standardized slope coefficients squared"}
    return records, predictions, chosen, chosen_ridge, transform


def small_examples():
    x = np.array([-3., 0., 1., 2.])
    y = np.array([0., -1., 1., 0.])
    constant = np.full(4, y.mean())
    design = np.c_[np.ones(4), x]
    linear_beta = np.linalg.lstsq(design, y, rcond=None)[0]
    nesting = {"x": x.tolist(), "y": y.tolist(),
               "constant": {"coefficients": [float(y.mean())],
                            "prediction": constant.tolist(), **metrics(constant, y)},
               "line": {"coefficients": linear_beta.tolist(),
                        "prediction": (design@linear_beta).tolist(),
                        **metrics(design@linear_beta, y)}}

    x = np.array([1., 2., 1., 2.])
    y = np.array([3., 5., 2., 3.])
    indicator = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    toy_designs = {"pooled": np.c_[np.ones(4), x],
                  "separate-intercepts": np.c_[indicator, x],
                  "separate-lines": np.c_[indicator, indicator*x[:, None]]}
    toy = {"x": x.tolist(), "y": y.tolist(), "species": ["P", "P", "W", "W"],
           "units": "100 CP", "models": {}}
    for name, design in toy_designs.items():
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        toy["models"][name] = {"design": design.tolist(), "coefficients": beta.tolist(),
                              "prediction": (design@beta).tolist(),
                              **metrics(design@beta, y)}
    cp = 500.
    terms = [6.4, 0.66*cp, 0.0043*cp**2, -0.0000018*cp**3]
    polynomial = {"cp": cp, "cubic_terms": terms,
                  "cubic_prediction": sum(terms),
                  "quadratic_prediction": -10.3+cp+0.0027*cp**2,
                  "source": "代入原課顯示的已四捨五入係數"}
    delta = 1.
    sensitivity = {"x": cp, "delta": delta,
                   "feature_delta": [delta, (cp+delta)**2-cp**2],
                   "linear_term_change": delta,
                   "quadratic_term_change": 0.0027*((cp+delta)**2-cp**2),
                   "total_change": delta+0.0027*((cp+delta)**2-cp**2),
                   "derivative": 1+2*0.0027*cp}
    x = np.array([-1., 0., 1.])
    y = np.array([8., 10., 12.])
    design = np.c_[np.ones(3), x]
    bias = {"x": x.tolist(), "y": y.tolist(), "alpha": 2., "target_shift": 100.,
            "models": {}}
    for name, mask in (("free-intercept", [0., 1.]), ("penalized-intercept", [1., 1.])):
        augmented = np.vstack([design, np.sqrt(2.)*np.diag(mask)])
        states = []
        for shift in (0., 100.):
            beta = np.linalg.lstsq(augmented, np.r_[y+shift, [0., 0.]], rcond=None)[0]
            states.append({"target_shift": shift, "coefficients": beta.tolist(),
                           "prediction": (design@beta).tolist()})
        bias["models"][name] = states
    return {"nested_SSE_and_MAE": nesting, "indicator_toy": toy,
            "small_coefficient_large_feature": polynomial,
            "feature_and_raw_sensitivity": sensitivity,
            "unpenalized_intercept_shift": bias}


def make_figures(numeric, species, indicators, parts, records, chosen_ridge):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#2463a8", "#b77712", "#237c53", "#b73d4b"]
    by_name = {row["name"]: row for row in records}
    train = parts["train"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    for ax, name, title in zip(axes, ["cp-poly-1", "species-interactions"],
                              ["One line for all species", "One line for each species"]):
        for j, kind in enumerate(SPECIES):
            indices = train[species[train] == kind]
            ax.scatter(numeric["cp"][indices], numeric["cp_new"][indices],
                       color=colors[j], label=kind, s=33)
            if name == "species-interactions":
                cp = np.linspace(numeric["cp"][indices].min(),
                                 numeric["cp"][indices].max(), 100)
                ind = np.zeros((len(cp), 4)); ind[:, j] = 1
                beta = np.array(by_name[name]["coefficients"])
                ax.plot(cp, base_design(cp, ind, name)@beta, color=colors[j], lw=2)
        if name == "cp-poly-1":
            cp = np.linspace(numeric["cp"][train].min(), numeric["cp"][train].max(), 200)
            beta = np.array(by_name[name]["coefficients"])
            ax.plot(cp, base_design(cp, None, name)@beta, color="#262626", lw=2)
        ax.set(title=title, xlabel="CP before evolution", ylabel="CP after evolution")
        ax.text(.03, .96, f"Training MAE: {by_name[name]['train']['MAE']:.3f}",
                transform=ax.transAxes, va="top")
    axes[0].legend(loc="lower right", frameon=False)
    fig.savefig(FIGURES/"01-species-lines.png", dpi=160); plt.close(fig)

    selected = ["cp-poly-1", "cp-poly-3", "cp-poly-5", "species-intercepts",
                "species-interactions", chosen_ridge]
    labels = ["CP degree 1", "CP degree 3", "CP degree 5", "Species intercepts",
              "Species lines", "18 features + ridge"]
    pos = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    for offset, split, color in [(-.18, "train", "#2463a8"), (.18, "validation", "#ca681a")]:
        values = [by_name[name][split]["MAE"] for name in selected]
        bars = ax.bar(pos+offset, values, width=.36, color=color, label=split.title())
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(pos, labels, rotation=12, ha="right")
    ax.set(ylabel="MAE in CP", title="Fixed 45-row training and 15-row validation split")
    ax.legend(frameon=False)
    ax.set_ylim(0, ax.get_ylim()[1]*1.13)
    fig.savefig(FIGURES/"02-fixed-candidates.png", dpi=160); plt.close(fig)

    ridge = [row for row in records if "alpha" in row]
    alpha = [row["alpha"] for row in ridge]
    selected_alpha = by_name[chosen_ridge]["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)
    for ax, split, metric, label, color in [
            (axes[0], "train", "MSE", "Training MSE (CP squared)", "#2463a8"),
            (axes[1], "validation", "MAE", "Validation MAE (CP)", "#ca681a")]:
        values = [row[split][metric] for row in ridge]
        ax.plot(alpha, values, "o-", color=color, lw=2)
        ax.set_xscale("symlog", linthresh=.01)
        ax.set_xticks(alpha, [f"{a:g}" for a in alpha], rotation=30)
        ax.axvline(selected_alpha, color="#237c53", ls="--", lw=1.5)
        ax.set(xlabel="alpha in SSE + alpha * squared slope norm", ylabel=label)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_title("Same 18 features; four free intercepts")
    axes[1].set_title(f"Validation selects alpha = {selected_alpha:g}")
    fig.savefig(FIGURES/"03-ridge-path.png", dpi=160); plt.close(fig)
    return [str((FIGURES/name).relative_to(ROOT)).replace("\\", "/")
            for name in ("01-species-lines.png", "02-fixed-candidates.png", "03-ridge-path.png")]


def run():
    rows, numeric, species, indicators = load_data()
    parts = split_indices(species)
    records, predictions, chosen, chosen_ridge, transform = fit_candidates(numeric, indicators, parts)
    test = parts["test"]
    per_species = {}
    for kind in SPECIES:
        indices = test[species[test] == kind]
        per_species[kind] = metrics(predictions[chosen][indices], numeric["cp_new"][indices])
    interaction = next(row for row in records if row["name"] == "species-interactions")
    beta = interaction["coefficients"]
    result = {
        "data": {"url": "https://openintro.org/data/csv/pokemon_go.csv",
                 "path": str(DATA.relative_to(ROOT)).replace("\\", "/"),
                 "rows": len(rows), "fields_read": ["name", "species", "cp", "hp", "height", "weight", "cp_new"],
                 "species_order": list(SPECIES),
                 "species_counts": {kind: int(np.sum(species == kind)) for kind in SPECIES}},
        "protocol": {"seed": SEED, "selection_metric": "validation MAE",
                     "split_indices_0_based": {name: ids.tolist() for name, ids in parts.items()},
                     "split_names": {name: [rows[i]["name"] for i in ids] for name, ids in parts.items()},
                     "split_counts": {name: len(ids) for name, ids in parts.items()},
                     "species_split_counts": {kind: dict(zip(parts, counts))
                                              for kind, counts in zip(SPECIES, SPLIT_COUNTS)}},
        "models": records, "extended_feature_transform": transform,
        "selected_model": chosen, "selected_ridge": chosen_ridge,
        "selected_test_by_species": per_species,
        "selected_test_rows": [{"name": rows[i]["name"], "species": species[i],
                               "cp": float(numeric["cp"][i]), "target": float(numeric["cp_new"][i]),
                               "prediction": float(predictions[chosen][i]),
                               "absolute_error": float(abs(predictions[chosen][i]-numeric["cp_new"][i]))}
                              for i in test],
        "interaction_raw_CP_lines": {
            kind: {"intercept": beta[j], "slope_per_CP": beta[4+j]/100}
            for j, kind in enumerate(SPECIES)},
        "small_examples": small_examples(),
        "reported_lecture_results": {
            "polynomial_degrees": [1, 2, 3, 4, 5],
            "training_average_error": [31.9, 15.4, 15.3, 14.9, 12.8],
            "testing_average_error_on_individual_slides": [35.0, 18.4, 18.1, 28.8, 232.1],
            "degree4_summary_table_value": 28.2,
            "species_linear": {"training": 3.8, "testing": 14.3},
            "extended18": {"training": 1.9, "testing": 102.3},
            "regularization_lambda": [0, 1, 10, 100, 1000, 10000, 100000],
            "regularization_training": [1.9, 2.3, 3.5, 4.1, 5.6, 6.3, 8.5],
            "regularization_testing": [102.3, 68.7, 25.7, 11.1, 12.8, 18.7, 26.8],
            "source": "2016 official PDF pp19-35; source row indices and unrounded coefficients were not published in these slides"}
    }
    result["figures"] = make_figures(numeric, species, indicators, parts, records, chosen_ridge)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("split", result["protocol"]["split_counts"])
    print("model, train MAE, validation MAE, test MAE")
    for row in records:
        print(row["name"], *(f"{row[part]['MAE']:.9f}" for part in parts))
    print("selected", chosen, "selected ridge", chosen_ridge)
    print("species lines", json.dumps(result["interaction_raw_CP_lines"]))
    print("small examples", json.dumps(result["small_examples"], ensure_ascii=False))
    return result


if __name__ == "__main__":
    run()
