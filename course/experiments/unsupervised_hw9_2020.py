"""HW9: paired autoencoder training with complete epoch evaluations.
Run prepare once, then one independent process for each of the four routes.
All labels are used only after an unsupervised clustering result is formed.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, math, os, platform, time
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from sklearn.decomposition import KernelPCA
from sklearn.manifold import TSNE
from sklearn.cluster import MiniBatchKMeans
import sklearn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'sources/data/ml2020-hw9'
OUT = ROOT / 'experiments/output/unsupervised-hw9-2020'
ROUTES = {
    'ta_lr1e5': dict(width=64, lr=1e-5, noise=0.0),
    'ta_lr1e4': dict(width=64, lr=1e-4, noise=0.0),
    'small_lr1e4': dict(width=16, lr=1e-4, noise=0.0),
    'small_denoise': dict(width=16, lr=1e-4, noise=0.1),
}
REPORT_INDICES = [1, 2, 3, 6, 7, 9]

def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def preprocess(raw):
    return np.ascontiguousarray(((raw.transpose(0, 3, 1, 2) / 255.0) * 2 - 1).astype(np.float32))

class Autoencoder(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(width, 2*width, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(2*width, 4*width, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(4*width, 2*width, 5, 1), nn.ReLU(True),
            nn.ConvTranspose2d(2*width, width, 9, 1), nn.ReLU(True),
            nn.ConvTranspose2d(width, 3, 17, 1), nn.Tanh(),
        )
    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z)

def state_numpy(model):
    return {name: value.detach().cpu().numpy().copy() for name, value in model.state_dict().items()}

def load_model(path, width):
    model = Autoencoder(width)
    with np.load(path) as z:
        model.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in model.state_dict()})
    return model.eval()

def clustering_accuracy(truth, pred):
    direct = float(np.mean(np.asarray(truth) == np.asarray(pred)))
    return {'direct_accuracy': direct, 'permutation_accuracy': max(direct, 1-direct),
            'flip_for_evaluation': bool(direct < .5),
            'correct_after_alignment': int(round(max(direct, 1-direct)*len(truth)))}

def cluster_original_style(latent, readout_seed=0, components=200):
    """Each call fits this split separately, following the original Colab data flow."""
    latent = np.asarray(latent, dtype=np.float64)
    n_components = min(components, len(latent)-1)
    with threadpool_limits(limits=1):
        kpca = KernelPCA(n_components=n_components, kernel='rbf',
                         gamma=1.0/latent.shape[1], eigen_solver='dense',
                         remove_zero_eig=False, random_state=0, n_jobs=1)
        reduced = kpca.fit_transform(latent)
        tsne = TSNE(n_components=2, perplexity=30.0, early_exaggeration=12.0,
                    learning_rate=200.0, max_iter=1000, n_iter_without_progress=300,
                    min_grad_norm=1e-7, metric='euclidean', init='random',
                    random_state=int(readout_seed), method='barnes_hut', angle=.5, n_jobs=1)
        embedded = tsne.fit_transform(reduced)
        km = MiniBatchKMeans(n_clusters=2, init='k-means++', max_iter=100,
                            batch_size=100, compute_labels=True, random_state=0,
                            tol=0.0, max_no_improvement=10, init_size=None,
                            n_init=3, reassignment_ratio=.01)
        pred = km.fit_predict(embedded)
    arrays = {'kpca': reduced, 'embedding': embedded, 'prediction': pred,
              'kpca_eigenvalues': kpca.eigenvalues_, 'kpca_eigenvectors': kpca.eigenvectors_,
              'kpca_fit_rows_mean': kpca._centerer.K_fit_rows_,
              'kpca_fit_all_mean': np.array(kpca._centerer.K_fit_all_),
              'kmeans_centers': km.cluster_centers_, 'kmeans_counts': km._counts}
    stats = {'readout_seed': int(readout_seed), 'kpca_components': int(reduced.shape[1]),
             'gamma': 1.0/latent.shape[1], 'tsne_kl': float(tsne.kl_divergence_),
             'tsne_iterations': int(tsne.n_iter_), 'kmeans_inertia': float(km.inertia_),
             'cluster_counts': np.bincount(pred, minlength=2).tolist(),
             'kmeans_steps': int(km.n_steps_)}
    return arrays, stats

def encode(model, images, batch_size=128):
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            z, _ = model(images[start:start+batch_size])
            chunks.append(z.flatten(1).cpu().numpy())
    return np.concatenate(chunks)

def evaluate(model, train, val, val_y, folder, epoch, readout_seed=0):
    model.eval()
    per_image, latent_val, val_mse = [], [], []
    with torch.no_grad():
        for start in range(0, len(train), 128):
            x = train[start:start+128]
            _, y = model(x)
            per_image.extend((y-x).double().square().flatten(1).mean(1).cpu().tolist())
        for start in range(0, len(val), 128):
            x = val[start:start+128]
            z, y = model(x)
            latent_val.append(z.flatten(1).cpu().numpy())
            val_mse.extend((y-x).double().square().flatten(1).mean(1).cpu().tolist())
        report_z, report_reconstruction = model(train[REPORT_INDICES])
    latent_val = np.concatenate(latent_val)
    arrays, cluster_stats = cluster_original_style(latent_val, readout_seed)
    accuracy = clustering_accuracy(val_y, arrays['prediction'])
    arrays.update(latent_val=latent_val, train_mse_per_image=np.array(per_image),
                  val_mse_per_image=np.array(val_mse), report_indices=np.array(REPORT_INDICES),
                  report_latent=report_z.cpu().numpy(), report_reconstruction=report_reconstruction.cpu().numpy())
    np.savez_compressed(folder / ('evaluation-%03d.npz'%epoch), **arrays)
    return {'epoch': int(epoch), 'train_mse': float(np.mean(per_image)),
            'val_mse': float(np.mean(val_mse)), 'latent_dimension': int(latent_val.shape[1]),
            **accuracy, **cluster_stats}

def prepare(out=OUT, epochs=12, initial_seed=17, order_seed=20201109, train_count=8500):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    train_raw, val_raw, val_y = [np.load(DATA / f'{name}.npy', allow_pickle=False) for name in ['trainX','valX','valY']]
    assert len(train_raw) == 8500 and len(val_raw) == len(val_y) == 500
    rng = np.random.default_rng(order_seed)
    orders = np.stack([rng.permutation(train_count) for _ in range(epochs)]).astype(np.int32)
    batches_per_epoch = math.ceil(train_count/64)
    noise_seeds = np.arange(epochs*batches_per_epoch, dtype=np.int64)+37100000
    np.savez_compressed(out/'inputs.npz', orders=orders, noise_seeds=noise_seeds,
                        report_indices=np.array(REPORT_INDICES), train_indices=np.arange(train_count),
                        val_indices=np.arange(500))
    protocol = {
      'lesson_id':'unsupervised-hw9-2020','created_at':datetime.now(timezone.utc).isoformat(),
      'data_paths':{n:(DATA/f'{n}.npy').relative_to(ROOT).as_posix() for n in ['trainX','valX','valY']},
      'data_shapes':{'train':list(train_raw.shape),'val':list(val_raw.shape),'val_labels':list(val_y.shape)},
      'train_count':train_count,'epochs':epochs,'batch_size':64,'batches_per_epoch':batches_per_epoch,
      'updates_per_fit':epochs*batches_per_epoch,'initial_seed':initial_seed,'order_seed':order_seed,
      'routes':ROUTES,'optimizer':{'name':'Adam','betas':[.9,.999],'epsilon':1e-8,'weight_decay':1e-5,
                                  'decoupled_weight_decay':False,'amsgrad':False,'gradient_clipping':None},
      'input_transform':'NHWC uint8 -> NCHW float32 via (x/255.0)*2-1',
      'training_objective':'mean squared error across all batch pixels and channels; coupled Adam L2 weight_decay',
      'noise':'small_denoise adds NumPy default_rng(noise_seed).normal(0,.1) as float32 then clips input to [-1,1]; clean target',
      'evaluation':'clean all-8500-train pixel MSE and clean all-500-val features; val clustering independently fit for each checkpoint',
      'checkpoint_selection':'maximum permutation-invariant val accuracy at fixed readout_seed=0; earliest exact tie, including epoch0',
      'original_comparison':f'original Colab uses width64/lr1e-5 and 100 epochs; this paired run uses {epochs} epochs for all configured routes',
      'readout':{'kernel':'rbf','gamma':'1 / latent_dimension','kpca_components':200,'kpca_eigen_solver':'dense',
                 'tsne_perplexity':30,'tsne_learning_rate':200,'tsne_init':'random','tsne_max_iter':1000,
                 'tsne_seed':0,'minibatch_kmeans_seed':0,'minibatch_kmeans_batch_size':100,'minibatch_kmeans_n_init':3},
      'saved_scope':{'weights':'initial, epoch0 through epoch12, selected, final',
                     'full_update_audits':'first batch of epoch1 and epoch12: input/target, before/after weights, raw gradients, Adam m/v before/after',
                     'all_updates':'sample order, noise seed, MSE, raw gradient norm, parameter norm',
                     'all_evaluations':'all 8500 per-image train MSE, all 500 val latent/reduced/2D/cluster outputs and report reconstructions',
                     'not_saved':'full gradients for the intermediate updates'},
      'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__},
    }
    save_json(out/'protocol.json',protocol)
    return protocol

def train_run(route, out=OUT, threads=4):
    out = Path(out)
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    config=protocol['routes'][route]; epochs=protocol['epochs']; seed=protocol['initial_seed']
    folder=out/route;folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model=Autoencoder(config['width'])
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],betas=(.9,.999),eps=1e-8,
                               weight_decay=1e-5,amsgrad=False,foreach=False,fused=False)
    train_raw=np.load(DATA/'trainX.npy',allow_pickle=False)[:protocol['train_count']]
    val_raw=np.load(DATA/'valX.npy',allow_pickle=False)
    val_y=np.load(DATA/'valY.npy',allow_pickle=False)
    train=torch.from_numpy(preprocess(train_raw));val=torch.from_numpy(preprocess(val_raw))
    with np.load(out/'inputs.npz') as z:
        orders=z['orders'].copy();noise_seeds=z['noise_seeds'].copy()
    np.savez_compressed(folder/'initial.npz',**state_numpy(model))
    records=[];losses=[];norms=[];parameter_norms=[];sizes=[];audit_files=[]
    t0=time.perf_counter();best_epoch=0;best_accuracy=-1.
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            for batch_id,start in enumerate(range(0,len(train),64)):
                step=(epoch-1)*protocol['batches_per_epoch']+batch_id
                ids=orders[epoch-1,start:start+64]
                target=train[ids]
                if config['noise']:
                    nrng=np.random.default_rng(int(noise_seeds[step]))
                    perturbation=nrng.normal(0,config['noise'],size=tuple(target.shape)).astype(np.float32)
                    x=(target+torch.from_numpy(perturbation)).clamp(-1,1)
                else:
                    x=target
                audit=(batch_id==0 and epoch in [1,epochs])
                before={}
                if audit:
                    before.update({'input':x.numpy().copy(),'target':target.numpy().copy(),'indices':ids.copy(),
                                   'step':np.array(step),'noise_seed':np.array(noise_seeds[step])})
                    for name,p in model.named_parameters():
                        st=optimizer.state.get(p,{})
                        before['before::'+name]=p.detach().numpy().copy()
                        before['m_before::'+name]=st.get('exp_avg',torch.zeros_like(p)).detach().numpy().copy()
                        before['v_before::'+name]=st.get('exp_avg_sq',torch.zeros_like(p)).detach().numpy().copy()
                optimizer.zero_grad(set_to_none=True)
                latent,reconstruction=model(x)
                loss=torch.nn.functional.mse_loss(reconstruction,target,reduction='mean')
                loss.backward()
                raw_norm=math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in model.parameters()))
                if audit:
                    before.update({'reconstruction':reconstruction.detach().numpy().copy(),
                                   'latent':latent.detach().numpy().copy(),'loss':np.array(float(loss.detach())),
                                   'raw_gradient_norm':np.array(raw_norm)})
                    for name,p in model.named_parameters():before['gradient::'+name]=p.grad.detach().numpy().copy()
                optimizer.step()
                losses.append(float(loss.detach()));norms.append(raw_norm);sizes.append(len(ids))
                parameter_norms.append(math.sqrt(sum(float(p.detach().double().square().sum()) for p in model.parameters())))
                if audit:
                    for name,p in model.named_parameters():
                        st=optimizer.state[p]
                        before['after::'+name]=p.detach().numpy().copy()
                        before['m_after::'+name]=st['exp_avg'].detach().numpy().copy()
                        before['v_after::'+name]=st['exp_avg_sq'].detach().numpy().copy()
                    ap=folder/('audit-epoch%03d.npz'%epoch)
                    np.savez_compressed(ap,**before);audit_files.append(ap.relative_to(ROOT).as_posix())
        np.savez_compressed(folder/('epoch-%03d.npz'%epoch),**state_numpy(model))
        record=evaluate(model,train,val,val_y,folder,epoch,readout_seed=0)
        record.update(cumulative_updates=len(losses),elapsed_seconds=time.perf_counter()-t0)
        if epoch:
            start=(epoch-1)*protocol['batches_per_epoch']
            record['training_batch_mean_sum']=float(sum(losses[start:]))
            record['training_online_sample_weighted_mean']=float(np.average(losses[start:],weights=sizes[start:]))
        records.append(record)
        if record['permutation_accuracy']>best_accuracy:
            best_accuracy=record['permutation_accuracy'];best_epoch=epoch
            np.savez_compressed(folder/'selected.npz',**state_numpy(model))
        save_json(folder/'history.json',records)
        print(json.dumps({'route':route,**record},ensure_ascii=False),flush=True)
    np.savez_compressed(folder/'final.npz',**state_numpy(model))
    moments={}
    for name,p in model.named_parameters():
        moments['m::'+name]=optimizer.state[p]['exp_avg'].detach().numpy().copy()
        moments['v::'+name]=optimizer.state[p]['exp_avg_sq'].detach().numpy().copy()
    np.savez_compressed(folder/'training.npz',loss=np.array(losses),raw_gradient_norm=np.array(norms),
                        parameter_norm_after=np.array(parameter_norms),batch_size=np.array(sizes),**moments)
    result={'route':route,'config':config,'seed':seed,'threads':threads,'device':'cpu','dtype':'float32',
            'parameters':sum(p.numel() for p in model.parameters()),'latent_dimension':config['width']*64,
            'epochs':epochs,'updates':len(losses),'selected_epoch':best_epoch,
            'selected':records[best_epoch],'final':records[-1],'audit_files':audit_files,
            'elapsed_seconds':time.perf_counter()-t0,'complete':True}
    save_json(folder/'result.json',result)
    print('DONE '+json.dumps(result,ensure_ascii=False),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true');p.add_argument('--route',choices=ROUTES)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if args.prepare:print(json.dumps(prepare(args.out),ensure_ascii=False),flush=True)
    elif args.route:train_run(args.route,args.out,args.threads)
    else:p.error('Use --prepare or --route')
if __name__=='__main__':main()
