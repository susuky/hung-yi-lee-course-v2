"""2022 HW11: train once and draw both report views at three checkpoints.
Run with .qa/torch-env/Scripts/python.exe experiments/domain_adaptation_report_2022.py
"""
from pathlib import Path
import argparse
import ast
import json
import time
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import domain_adaptation_workshop as old

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/output/domain-adaptation-report-2022'
FIG = ROOT / 'assets/experiments/domain-adaptation-report-2022'
NB = ROOT / 'sources/notebooks/ml2022-hw11.ipynb'

def models_from_notebook():
    data = json.loads(NB.read_text(encoding='utf-8'))
    tree = ast.parse(''.join(data['cells'][11]['source']))
    namespace = {'nn': nn}
    exec(compile(tree, str(NB) + ':cell11', 'exec'), namespace)
    class StableFeatures(namespace['FeatureExtractor']):
        def forward(self, x):
            return self.conv(x).flatten(1)
    return [StableFeatures(), namespace['LabelPredictor'](), namespace['DomainClassifier']()]

@torch.no_grad()
def feature_array(model, x):
    model.eval()
    return torch.cat([model(chunk) for chunk in x.split(32)]).numpy()

def nearest_stats(x, labels, kind):
    distances = pairwise_distances(x)
    np.fill_diagonal(distances, np.inf)
    idx = np.argsort(distances, axis=1, kind='stable')[:, :5]
    same = (labels[idx] == labels[:, None]).mean()
    return {kind: float(same), 'neighbors': 5}

def embedding(x, random_state=5):
    reduced = PCA(n_components=50, svd_solver='full').fit(x)
    z = reduced.transform(x)
    tsne = TSNE(n_components=2, perplexity=20, init='random',
                learning_rate='auto', max_iter=1000, random_state=random_state)
    raw = tsne.fit_transform(z)
    span = np.ptp(raw, axis=0)
    normalized = (raw - raw.min(0)) / span
    return normalized, {'pca_components': 50,
        'pca_explained_variance': float(reduced.explained_variance_ratio_.sum()),
        'kl_divergence': float(tsne.kl_divergence_), 'perplexity': 20,
        'random_state': random_state, 'init': 'random', 'max_iter': 1000}

def main():
    args = argparse.ArgumentParser()
    args.add_argument('--epochs', type=int, default=12)
    a = args.parse_args()
    assert a.epochs >= 2
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(2022)
    np.random.seed(2022)
    started = time.perf_counter()
    manifest = json.loads(old.DATA.read_text(encoding='utf-8'))
    train, valid, target, tensors, labels = old.mini_data(manifest)
    xs, xv, xt = tensors
    ys, yv = labels
    all_x, all_y = torch.cat([xs, xv]), torch.cat([ys, yv]).numpy()
    # The domain view uses the same 60 source and 60 target images at every checkpoint.
    source_sel = np.concatenate([np.flatnonzero(all_y == c)[:6] for c in range(10)])
    mixed_x = torch.cat([all_x[source_sel], xt[:60]])
    domains = np.array([1]*60 + [0]*60)
    models = models_from_notebook()
    opts = old.optimizers_of(models)
    rng = torch.Generator().manual_seed(2022)
    stages = sorted(set([0, a.epochs//2, a.epochs]))
    snapshots, history = [], []

    def capture(epoch):
        F, C, D = models
        source_h = feature_array(F, all_x)
        mixed_h = feature_array(F, mixed_x)
        source_map, smeta = embedding(source_h)
        domain_map, dmeta = embedding(mixed_h)
        train_score = old.evaluate_source(models, xs, ys)
        valid_score = old.evaluate_source(models, xv, yv)
        mix = nearest_stats(mixed_h, domains, 'same_domain_fraction')
        mix['cross_domain_fraction'] = 1 - mix['same_domain_fraction']
        result = {'epoch': epoch, 'updates': epoch*5,
            'source_train': train_score, 'source_valid': valid_score,
            'source_neighbors': nearest_stats(source_h, all_y, 'same_class_fraction'),
            'domain_neighbors': mix,
            'domain_classifier': old.domain_summary(models, xs, xt),
            'source_embedding': smeta, 'domain_embedding': dmeta}
        torch.save({'F':F.state_dict(), 'C':C.state_dict(), 'D':D.state_dict(), 'epoch':epoch},
                   OUT/f'epoch-{epoch:02d}.pt')
        np.savez(OUT/f'features-{epoch:02d}.npz', source=source_h, mixed=mixed_h,
                 source_map=source_map, domain_map=domain_map, classes=all_y, domains=domains)
        snapshots.append(result)
        for view, points, colors in [('classes', source_map, all_y), ('domains', domain_map, domains)]:
            fig, ax = plt.subplots(figsize=(7.2,5.8))
            if view == 'classes':
                for c in range(10):
                    keep = colors == c
                    ax.scatter(points[keep,0], points[keep,1], s=27,
                               color=plt.get_cmap('tab10')(c), label=f'{c} {old.NAMES[c]}', alpha=.85)
                ax.legend(ncol=2, fontsize=9, loc='upper center', bbox_to_anchor=(.5,-.1))
            else:
                for value, color, marker, title in [(1,'#2563eb','o','Source photos (60)'),(0,'#d97706','^','Target drawings (60)')]:
                    keep = colors == value
                    ax.scatter(points[keep,0], points[keep,1], s=36, c=color, marker=marker,
                               label=title, alpha=.8)
                ax.legend(fontsize=10, loc='upper center', bbox_to_anchor=(.5,-.1))
            ax.set(xlabel='t-SNE coordinate 1 (min-max scaled)',
                   ylabel='t-SNE coordinate 2 (min-max scaled)',
                   title=f'Epoch {epoch} / {epoch*5} updates: {view}', xlim=(-.05,1.05), ylim=(-.05,1.05))
            ax.grid(alpha=.15)
            fig.tight_layout()
            fig.savefig(FIG/f'{view}-{epoch:02d}.png', dpi=150)
            plt.close(fig)
        print(json.dumps({'captured':epoch,'train':train_score['accuracy'],'valid':valid_score['accuracy']}),flush=True)

    with threadpool_limits(limits=2):
        capture(0)
        for epoch in range(1, a.epochs+1):
            order = torch.randperm(len(ys), generator=rng)
            target_order = torch.cat([torch.randperm(len(xt), generator=rng) for _ in range(3)])
            logs=[]
            for start in range(0,len(ys),32):
                si, ti=order[start:start+32], target_order[start:start+32]
                logs.append(old.adaptation_step(models,opts,xs[si],ys[si],xt[ti],lamb=.1))
            history.append({'epoch':epoch,'source_accuracy_in_train_mode':sum(x['source_hits'] for x in logs)/len(ys),
                            'class_ce':sum(x['class_ce'] for x in logs)/len(logs),
                            'domain_before':sum(x['domain_before'] for x in logs)/len(logs)})
            if epoch in stages:
                capture(epoch)

    fig,ax=plt.subplots(figsize=(7.2,4.5))
    ax.plot([s['epoch'] for s in snapshots],[s['source_train']['accuracy'] for s in snapshots],'o-',label='160 source train')
    ax.plot([s['epoch'] for s in snapshots],[s['source_valid']['accuracy'] for s in snapshots],'s-',label='40 held-out source')
    ax.set(xlabel='Epoch (5 updates)',ylabel='Accuracy',ylim=(0,1))
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(FIG/'source-accuracy.png',dpi=150);plt.close(fig)
    result={'source_notebook':NB.relative_to(ROOT).as_posix(),'source_cells':[9,11,13,15,17,21,23,25],
       'implementation':'original three networks; flatten(1); existing DANN step with frozen D parameters in F phase; fixed preprocessing',
       'data_manifest':old.DATA.relative_to(ROOT).as_posix(),
       'data':{'source_train':160,'source_valid':40,'target_unlabeled':64,'classes_view':200,'domains_view':120,
               'source_train_ids':[r['id'] for r in train],'source_valid_ids':[r['id'] for r in valid],
               'target_ids':[r['id'] for r in target],
               'source_view_ids':[r['id'] for r in train+valid],
               'domain_source_ids':[(train+valid)[i]['id'] for i in source_sel],
               'domain_target_ids':[r['id'] for r in target[:60]]},
       'training':{'device':'cpu','torch':torch.__version__,'threads':2,'seed':2022,'epochs':a.epochs,
                   'updates':a.epochs*5,'lambda':.1,'augmentation':False},
       'model_parameters':{k:sum(p.numel() for p in m.parameters()) for k,m in zip(['F','C','D'],models)},
       'snapshots':snapshots,'history':history,'elapsed_seconds':time.perf_counter()-started,
       'figures':[p.relative_to(ROOT).as_posix() for p in sorted(FIG.glob('*.png'))]}
    (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'done':True,'elapsed_seconds':result['elapsed_seconds'],'figures':len(result['figures'])}),flush=True)

if __name__ == '__main__':
    main()
