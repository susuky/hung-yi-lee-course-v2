"""Plot saved LM training records without changing or rerunning the model."""
from pathlib import Path
import matplotlib.pyplot as plt


def plot_training(models, outdir, label):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    colors = {'softmax': '#1864ab', 'class': '#2b8a3e', 'nce': '#c05a17'}
    names = {'softmax': 'Full softmax', 'class': 'Class softmax', 'nce': 'NCE'}
    paths = []
    fig, ax = plt.subplots(figsize=(8.5, 4.7), constrained_layout=True)
    for method, result in models.items():
        xs = [0] + [row['update'] for row in result['history']]
        ys = [result['initial_evaluation']['ppl']] + [
            row['evaluation_after_update']['ppl'] for row in result['history']]
        ax.plot(xs, ys, label=names[method], color=colors[method], linewidth=2)
    ax.set(xlabel='Completed parameter updates', ylabel='Training-corpus PPL',
           title=label + ': exact normalized probabilities, 8 real tokens')
    ax.grid(alpha=.2)
    ax.legend()
    path = outdir / ('training-' + label.lower() + '-ppl.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), constrained_layout=True)
    for ax, method in zip(axes, ['softmax', 'class', 'nce']):
        result = models[method]
        ax.plot([r['update'] for r in result['history']],
                [r['training_objective_before_update'] for r in result['history']],
                color=colors[method], linewidth=1.8)
        ax.set(title=names[method], ylabel='Loss / real token')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Update about to be applied')
    fig.suptitle(label + ': objective measured before each update')
    path = outdir / ('training-' + label.lower() + '-objectives.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))
    return paths
