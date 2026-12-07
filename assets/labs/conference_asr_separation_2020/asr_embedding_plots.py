from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_plots(config, results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    for row, (key, label) in enumerate([('E01', 'CE + vector regularization'),
                                      ('E02', 'Fused CE + vector regularization')]):
        c, r = config[key], results[key]
        ax = axes[row, 0]
        x = np.arange(len(c['vocabulary']))
        field = 'p_fused' if key == 'E02' else 'p_phi'
        for delta, stage, color in [(-.18, 'before', '#9cabbc'), (.18, 'after', '#27836c')]:
            vals = r[stage][field]
            ax.bar(x + delta, vals, .34, label=stage.title(), color=color)
            for i, val in enumerate(vals):
                ax.text(i + delta, val + .012, f'{val:.3f}', ha='center', fontsize=9)
        ax.set(xticks=x, xticklabels=c['vocabulary'], ylim=(0, 1), ylabel='Probability',
               title=label + '\nTarget: ' + c['vocabulary'][c['target']])
        ax.legend(loc='upper right', fontsize=9)
        ax = axes[row, 1]
        E = np.asarray(c['E'])
        ax.scatter(E[:, 0], E[:, 1], s=45, color='#94612f', label='Fixed vocabulary')
        for word, xy in zip(c['vocabulary'], E):
            ax.annotate(word, xy, xytext=(6, 6), textcoords='offset points')
        for stage, color in [('before', '#33465c'), ('after', '#27836c')]:
            e = np.asarray(r[stage]['embedding'])
            ax.annotate('', xy=e, xytext=(0, 0),
                        arrowprops={'arrowstyle': '->', 'lw': 2, 'color': color})
            ax.plot([], [], color=color, label='e ' + stage)
            ax.scatter(*e, color=color, s=24)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='#ddd', linestyle='--'))
        ax.axhline(0, color='#ddd', lw=1)
        ax.axvline(0, color='#ddd', lw=1)
        all_xy = np.vstack([E, r['before']['embedding'], r['after']['embedding']])
        ax.set(xlim=(min(-1.15, all_xy[:, 0].min() - .25), max(1.3, all_xy[:, 0].max() + .25)),
               ylim=(min(-.3, all_xy[:, 1].min() - .25), max(1.3, all_xy[:, 1].max() + .25)),
               xlabel='Embedding dimension 0', ylabel='Embedding dimension 1', aspect='equal',
               title=f"Loss: {r['loss_before']:.5f} -> {r['loss_after']:.5f}")
        ax.legend(loc='lower left', fontsize=9)
    path = output / 'two-head-updates.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout='constrained')
    for ax, key in zip(axes, ['E01', 'E02']):
        r = results[key]
        x = np.arange(len(r['grad_h_total']))
        for shift, field, label, color in [(-.25, 'grad_h_probability', 'Word head', '#3a7e9a'),
                                           (0, 'grad_h_embedding', 'Embedding head', '#c2812d'),
                                           (.25, 'grad_h_total', 'Sum', '#63754c')]:
            vals = r[field]
            ax.bar(x + shift, vals, .23, label=label, color=color)
            for i, val in enumerate(vals):
                ax.annotate(f'{val:.4f}', (i + shift, val), xytext=(0, 4 if val >= 0 else -12),
                            textcoords='offset points', ha='center', fontsize=9)
        ax.axhline(0, color='#69717a', lw=.8)
        all_values = np.asarray([r['grad_h_probability'], r['grad_h_embedding'], r['grad_h_total']])
        low, high = min(0., all_values.min()), max(0., all_values.max())
        span = high - low
        ax.set_ylim(low - .25 * span, high + .65 * span)
        ax.set(xticks=x, xticklabels=[f'h[{i}]' for i in x], ylabel='Derivative of total loss',
               title=key + ': both branches meet at h')
        ax.legend(loc='best', fontsize=9)
    path = output / 'branch-gradients.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    c, r = config['E03'], results['E03']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    lambdas = [row['lambda_f'] for row in r['sweep']]
    colors = ['#26768d', '#ca7927', '#7660a2', '#647b41']
    for ax, field, title in [(axes[0], 'probability_mixture', 'Linear mixture of probabilities'),
                             (axes[1], 'log_probability_mixture', 'Weighted logs, then softmax')]:
        for i, word in enumerate(c['vocabulary']):
            vals = [row[field][i] for row in r['sweep']]
            ax.plot(lambdas, vals, marker='o', lw=2, color=colors[i % len(colors)], label=word)
        ax.set(xlabel='Fusion weight lambda', ylabel='Probability', ylim=(0, 1), xlim=(-.02, 1.02),
               title=title)
        ax.legend(ncol=2, loc='upper center')
        ax.grid(alpha=.15)
    path = output / 'mixture-paths.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    c, r = config['E04'], results['E04']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout='constrained')
    ordered = r['all_paths']
    labels = [' '.join(x['tokens']) for x in ordered]
    vals = [x['log_score'] for x in ordered]
    best = r['exhaustive_ranking'][0]
    colors = ['#27836c' if x['indices'] == best['indices'] else '#91a6bc' for x in ordered]
    axes[0].barh(np.arange(len(vals)), vals, color=colors)
    axes[0].set(yticks=np.arange(len(vals)), yticklabels=labels, xlabel='log ASR + mu log LM',
                title='All nine complete paths (higher is better)')
    axes[0].invert_yaxis()
    for i, value in enumerate(vals):
        axes[0].text(value - .03, i, f'{value:.4f}', ha='right', va='center', fontsize=9)
    axes[0].set_xlim(min(vals) - 1, 0)
    beam_rows = r['beams']
    scores = [x['second_kept'][0]['log_score'] for x in beam_rows]
    axes[1].bar(np.arange(len(scores)), scores,
                color=['#27836c' if x['equals_exhaustive'] else '#c2812d' for x in beam_rows])
    axes[1].axhline(best['log_score'], color='#27836c', linestyle='--', label='Exhaustive best')
    axes[1].set(xticks=np.arange(len(scores)), xticklabels=[str(x['width']) for x in beam_rows],
                xlabel='Beam width', ylabel='Best complete log score', title='What survives pruning')
    axes[1].set_ylim(min(scores) * 1.3, 0)
    for i, row in enumerate(beam_rows):
        name = ' '.join(c['vocabulary'][j] for j in row['winner'])
        axes[1].text(i, scores[i] - .10, f'{name}\n{scores[i]:.4f}', ha='center', va='top', fontsize=10)
    axes[1].legend(loc='lower right', fontsize=9)
    fig.suptitle(f"lambda = {c['lambda_f']}, external LM weight = {c['lm_weight']}", fontsize=12)
    path = output / 'beam-paths.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths
