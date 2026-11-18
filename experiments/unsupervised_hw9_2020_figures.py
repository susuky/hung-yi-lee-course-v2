"""Figures from saved HW9 arrays. This module performs no training or refitting."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/unsupervised-hw9-2020'
DATA=ROOT/'sources/data/ml2020-hw9'
DEST=ROOT/'assets/experiments/unsupervised-hw9-2020'
BASE='20261116-thirtyseventh-unsupervised-hw9-2020'
ROUTES=['ta_lr1e5','ta_lr1e4','small_lr1e4','small_denoise']
LABEL=['Wide / lr 1e-5','Wide / lr 1e-4','Small / clean','Small / denoising']
COLOR=['#2878b5','#df7d23','#3b9b73','#b05aa1']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':140})
manifest=[]

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def arrays(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def finish(fig,name,kind='computed'):
    fig.tight_layout(pad=1.4)
    path=DEST/(name+'.png');fig.savefig(path,dpi=140,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    with Image.open(path) as im:w,h=im.size
    manifest.append({'path':path.relative_to(ROOT).as_posix(),'width':w,'height':h,'kind':kind})
def heat(ax,a,title,cmap='Blues',vmin=None,vmax=None,numbers=True,fmt='.2f'):
    im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest',aspect='auto')
    ax.set_title(title)
    ax.set_xticks(np.arange(a.shape[1]) if a.shape[1]<=10 else np.arange(0,a.shape[1],5))
    ax.set_yticks(np.arange(a.shape[0]) if a.shape[0]<=10 else np.arange(0,a.shape[0],5))
    if numbers:
        for (i,j),v in np.ndenumerate(a):
            rgb=im.cmap(im.norm(v))[:3];lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
            ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=8,
                    color='black' if lum>.52 else 'white')
    return im
def photos(axes,a):
    for ax,x in zip(np.asarray(axes).ravel(),a):
        if x.shape[0]==3:x=np.clip((x.transpose(1,2,0)+1)/2,0,1)
        ax.imshow(x,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
def scatter_labels(ax,xy,labels,title,size=10):
    for c,color in [(0,'#2878b5'),(1,'#df7d23')]:
        take=labels==c;ax.scatter(xy[take,0],xy[take,1],s=size,alpha=.65,color=color,label=f'reference {c}')
    ax.set_title(title);ax.set_xlabel('Coordinate 1');ax.set_ylabel('Coordinate 2')

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    train=np.load(DATA/'trainX.npy');val=np.load(DATA/'valX.npy');truth=np.load(DATA/'valY.npy')
    result={r:read(OUT/r/'result.json') for r in ROUTES}
    history={r:read(OUT/r/'history.json') for r in ROUTES}
    selected={r:arrays(OUT/r/f"evaluation-{result[r]['selected_epoch']:03d}.npz") for r in ROUTES}
    m=arrays(OUT/'mechanisms/small.npz');summary=read(OUT/'mechanisms/small.json')
    follow=read(OUT/'readout-followup/results.json')
    re=arrays(OUT/'mechanisms/rescaling.npz');rs=read(OUT/'mechanisms/rescaling.json')

    fig,ax=plt.subplots(2,8,figsize=(11,3.6))
    for row,(data,name) in enumerate([(train,'train'),(val,'validation')]):
        photos(ax[row],data[:8])
        for i,a in enumerate(ax[row]):a.set_title(f'{name} {i}',fontsize=9)
    finish(fig,'01-data-samples','dataset')

    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    params=[result[r]['parameters'] for r in [ROUTES[0],ROUTES[2]]]
    ax[0].bar(['Wide','Small'],params,color=[COLOR[1],COLOR[2]])
    for i,p in enumerate(params):ax[0].text(i,p,f'{p:,}',ha='center',va='bottom')
    ax[0].set_ylabel('Trainable parameters');ax[0].set_ylim(0,max(params)*1.15)
    ax[1].bar(['Input','Wide latent','Small latent'],[3072,4096,1024],color=['#718096',COLOR[1],COLOR[2]])
    for i,d in enumerate([3072,4096,1024]):ax[1].text(i,d,str(d),ha='center',va='bottom')
    ax[1].set_ylabel('Scalars per image');ax[1].set_ylim(0,4800)
    finish(fig,'02-shapes-parameters')

    fig,ax=plt.subplots(2,3,figsize=(10,6.4))
    heat(ax[0,0],m['convtranspose_input'],'Input',vmin=0,vmax=4)
    heat(ax[0,1],m['convtranspose_kernel'],'Kernel',cmap='coolwarm',vmin=-2,vmax=2)
    heat(ax[0,2],m['convtranspose_output'],'Sum of all four patches',cmap='coolwarm',vmin=-8,vmax=8)
    for a,i in zip(ax[1],[0,1,3]):
        heat(a,m['convtranspose_contributions'][i],f'Contribution from input {i}',cmap='coolwarm',vmin=-8,vmax=8)
    finish(fig,'03-transpose-scatter')

    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    ax[0].bar(range(6),m['mse_per_image'],color=['#2878b5']*4+['#df7d23']*2)
    ax[0].set_xlabel('Image');ax[0].set_ylabel('Per-image MSE');ax[0].set_title('Batch sizes: 4 and 2')
    vals=[summary['mse'][k] for k in ['sum_batch_means','mean_batch_means','all_image_mean']]
    ax[1].bar(['Sum of means','Mean of means','Weighted mean'],vals,color=['#b05aa1','#df7d23','#2878b5'])
    for i,v in enumerate(vals):ax[1].text(i,v,f'{v:.6f}',ha='center',va='bottom')
    ax[1].set_ylim(0,.42);ax[1].set_ylabel('Reported value');finish(fig,'04-mse-reductions')

    fig,ax=plt.subplots(1,3,figsize=(11,3.4))
    heat(ax[0],m['kpca_gram'],'K: pairwise RBF similarity',numbers=False)
    heat(ax[1],m['kpca_H'],'H: centering matrix',cmap='coolwarm',vmin=-1,vmax=1,numbers=False)
    heat(ax[2],m['kpca_centered'],'Centered kernel H K H',cmap='coolwarm',vmin=-1,vmax=1,numbers=False)
    finish(fig,'05-kernel-centering')

    fig,ax=plt.subplots(1,2,figsize=(9,3.6))
    for a,key,newkey,title in [(ax[0],'kpca_input','kpca_new_input','Original coordinates'),
                               (ax[1],'kpca_coordinates','kpca_new_coordinates','Kernel PCA coordinates')]:
        x=m[key];q=m[newkey];a.scatter(x[:,0],x[:,1],label='fit points');a.scatter(q[:,0],q[:,1],marker='x',s=70,label='new points')
        for i,p in enumerate(x):a.annotate(str(i),p,xytext=(4,4),textcoords='offset points')
        a.set_title(title);a.set_xlabel('Coordinate 1');a.set_ylabel('Coordinate 2');a.legend(fontsize=8)
    finish(fig,'06-kernel-new-points')

    fig,ax=plt.subplots(1,3,figsize=(11,3.4))
    heat(ax[0],m['tsne_conditional'],'Conditional neighbors',vmin=0,vmax=.65)
    heat(ax[1],m['tsne_p'],'Symmetric P',vmin=0,vmax=.25)
    heat(ax[2],m['tsne_initial_q'],'Initial low-dimensional Q',vmin=0,vmax=.25)
    finish(fig,'07-tsne-probabilities')

    fig,ax=plt.subplots(1,2,figsize=(9,3.6));trail=m['tsne_trajectory']
    ax[0].plot(range(len(m['tsne_loss'])),m['tsne_loss']);ax[0].set_xlabel('Gradient updates');ax[0].set_ylabel('KL(P || Q)')
    for j in range(4):
        ax[1].plot(trail[:,j,0],trail[:,j,1],color=COLOR[j],linewidth=1.4)
        ax[1].scatter(trail[0,j,0],trail[0,j,1],color=COLOR[j],marker='x')
        ax[1].scatter(trail[-1,j,0],trail[-1,j,1],color=COLOR[j],marker='o')
        ax[1].annotate(str(j),trail[-1,j],xytext=(4,4),textcoords='offset points')
    ax[1].set_title('x: initial / circle: after 40 updates');ax[1].set_xlabel('Coordinate 1');ax[1].set_ylabel('Coordinate 2')
    finish(fig,'08-tsne-updates')

    fig,ax=plt.subplots(1,2,figsize=(9,3.3));cent=m['mbk_centers'][:,:,0]
    for i in range(2):ax[0].plot(range(4),cent[:,i],marker='o',label=f'center {i}')
    ax[0].set_xticks(range(4));ax[0].set_xlabel('Completed mini-batches');ax[0].set_ylabel('Center');ax[0].legend()
    heat(ax[1],m['mbk_counts'].T.astype(float),'Accumulated assignments',vmin=0,vmax=3,fmt='.0f')
    ax[1].set_xlabel('Completed mini-batches');ax[1].set_ylabel('Cluster');finish(fig,'09-minibatch-centers')

    fig,ax=plt.subplots(figsize=(8,3))
    heat(ax,np.stack([m['label_truth'],m['label_prediction'],m['label_flipped']]).astype(float),
         'One global swap of cluster names',vmin=0,vmax=1,fmt='.0f')
    ax.set_yticks([0,1,2],['reference','cluster IDs','flipped IDs']);ax.set_xlabel('Image index')
    finish(fig,'10-label-alignment')

    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for r,label,c in zip(ROUTES,LABEL,COLOR):
        h=history[r];e=[v['epoch'] for v in h]
        ax[0].plot(e,[v['train_mse'] for v in h],color=c,label=label)
        ax[1].plot(e,[v['permutation_accuracy'] for v in h],color=c,marker='o',markersize=3,label=label)
    for a in ax:a.set_xlabel('Completed epochs');a.set_xticks(range(0,13,2))
    ax[0].set_ylabel('Clean training pixel MSE');ax[0].legend(fontsize=8)
    ax[1].set_ylabel('Validation clustering accuracy');ax[1].set_ylim(.48,.84)
    finish(fig,'11-training-curves')

    fig,ax=plt.subplots(figsize=(9,3.8));x=np.arange(4)
    best=[result[r]['selected']['permutation_accuracy'] for r in ROUTES]
    final=[result[r]['final']['permutation_accuracy'] for r in ROUTES]
    ax.bar(x-.18,best,.36,label='Selected checkpoint',color='#2878b5');ax.bar(x+.18,final,.36,label='Final epoch 12',color='#a9c7df')
    for i,r in enumerate(ROUTES):
        ax.text(i-.18,best[i]+.01,f"{round(best[i]*500)}/500\nepoch {result[r]['selected_epoch']}",ha='center',fontsize=8)
        ax.text(i+.18,final[i]+.01,f'{round(final[i]*500)}/500',ha='center',fontsize=8)
    ax.set_xticks(x,LABEL);ax.set_ylabel('Validation clustering accuracy');ax.set_ylim(0,.93);ax.legend(fontsize=8)
    finish(fig,'12-selected-final')

    indices=[1,2,3,6,7,9];fig,ax=plt.subplots(5,6,figsize=(10.5,8.7))
    photos(ax[0],train[indices])
    for j,i in enumerate(indices):ax[0,j].set_title(f'index {i}')
    ax[0,0].set_ylabel('Original')
    for row,(r,label) in enumerate(zip(ROUTES,LABEL),1):
        photos(ax[row],selected[r]['report_reconstruction']);ax[row,0].set_ylabel(f"{label}\nepoch {result[r]['selected_epoch']}",fontsize=9)
    finish(fig,'13-report-reconstructions')

    fig,ax=plt.subplots(2,2,figsize=(9,7))
    for a,r,label in zip(ax.ravel(),ROUTES,LABEL):
        scatter_labels(a,selected[r]['embedding'],truth,f"{label} / epoch {result[r]['selected_epoch']}")
    ax[0,0].legend(fontsize=8);finish(fig,'14-validation-clusters')

    fig,ax=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for a,method,title in zip(ax,['kpca200-tsne2','pca50-tsne2'],['KPCA200 -> t-SNE2','PCA50 -> t-SNE2']):
        for i,r in enumerate(ROUTES):
            vals=np.array([q['permutation_accuracy'] for q in follow['rows'] if q['route']==r and q['method']==method])
            a.scatter(i+np.linspace(-.13,.13,10),vals,color=COLOR[i],s=27)
            a.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='_',color='black',markersize=18,capsize=5)
        a.set_xticks(range(4),['Wide\n1e-5','Wide\n1e-4','Small\nclean','Small\ndenoise']);a.set_title(title)
    ax[0].set_ylabel('Validation clustering accuracy');ax[0].set_ylim(.47,.84)
    finish(fig,'15-readout-seeds')

    fig,ax=plt.subplots(figsize=(11,3.8));methods=['kpca200-tsne2','pca50-tsne2','pca50-kmeans','train-fit-pca50-kmeans']
    for r,c,label in zip(ROUTES,COLOR,LABEL):
        vals=[next(q['permutation_accuracy'] for q in follow['rows'] if q['route']==r and q['method']==method and q['seed']==0) for method in methods]
        ax.plot(range(4),vals,color=c,marker='o',label=label)
    ax.set_xticks(range(4),['val-fit KPCA + t-SNE','val-fit PCA + t-SNE','val-fit PCA + KMeans','train-fit PCA + KMeans'])
    ax.set_ylabel('Validation clustering accuracy');ax.legend(fontsize=8,ncol=2);finish(fig,'16-readout-methods')

    mapping=arrays(OUT/'readout-followup/ta_lr1e4/train-fit-pca50-kmeans.npz')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    xy=mapping['train_reduced']
    for label,c in [(0,'#2878b5'),(1,'#df7d23')]:
        take=mapping['train_prediction']==label;ax[0].scatter(xy[take,0],xy[take,1],s=3,color=c,alpha=.35,label=f'cluster {label}')
    ax[0].set_title('Train / first two PCA coordinates');ax[0].legend(fontsize=8)
    scatter_labels(ax[1],mapping['val_reduced'],truth,'Validation / same PCA axes')
    for a in ax:a.set_xlabel('PCA coordinate 1');a.set_ylabel('PCA coordinate 2')
    finish(fig,'17-train-fit-map')

    fig,ax=plt.subplots(3,6,figsize=(10,5.2))
    photos(ax[0],val[:6]);photos(ax[1],re['reconstruction_before']);photos(ax[2],re['reconstruction_after'])
    for row,name in enumerate(['Original','Before scaling','After scaling']):ax[row,0].set_ylabel(name)
    finish(fig,'18-rescaling-reconstruction')

    fig,ax=plt.subplots(1,3,figsize=(11,3.5));ax[0].plot(re['scales']);ax[0].set_xlabel('Latent channel');ax[0].set_ylabel('Positive scale')
    limit=max(re['squared_distances_before'].max(),re['squared_distances_after'].max())
    heat(ax[1],re['squared_distances_before'],'Before / squared distance',vmin=0,vmax=limit,numbers=False)
    im=heat(ax[2],re['squared_distances_after'],'After / squared distance',vmin=0,vmax=limit,numbers=False)
    fig.colorbar(im,ax=ax[2],fraction=.046,pad=.04);finish(fig,'19-rescaling-distances')

    fig,ax=plt.subplots(1,2,figsize=(10,4))
    scatter_labels(ax[0],re['before::embedding'],truth,'Before: 391 / 500')
    scatter_labels(ax[1],re['after::embedding'],truth,'After: 382 / 500')
    ax[0].legend(fontsize=8);finish(fig,'20-rescaling-clusters')

    audit=arrays(OUT/'small_denoise/audit-epoch001.npz')
    fig,ax=plt.subplots(3,6,figsize=(10,5.3))
    for row,key,name in [(0,'target','Clean target'),(1,'input','Noisy input'),(2,'reconstruction','Before update')]:
        photos(ax[row],audit[key][:6]);ax[row,0].set_ylabel(name)
    finish(fig,'21-denoising-input')

    original_epochs=np.arange(10,101,10)
    original_mse=np.array([.0917026652,.0763518097,.0685810199,.0626143150,.0586790936,.0556180231,.0530396530,.0509019457,.0491112323,.0476513814])
    original_acc=np.array([.522,.568,.612,.58,.656,.708,.728,.736,.798,.744])
    fig,ax=plt.subplots(1,2,figsize=(10,3.5))
    ax[0].plot(original_epochs,original_mse,marker='o');ax[0].set_ylabel('Saved full-train pixel MSE')
    ax[1].plot(original_epochs,original_acc,marker='o',color='#df7d23');ax[1].set_ylabel('Saved validation clustering accuracy')
    for a in ax:a.set_xlabel('Original Colab checkpoint epoch');a.set_xticks([10,30,50,70,90,100])
    finish(fig,'22-original-notebook-history')

    full=arrays(OUT/'full-transductive/train-original-pipeline.npz');info=read(OUT/'full-transductive/result.json')
    fig,ax=plt.subplots(figsize=(8,5));xy=full['embedding'];pred=full['prediction']
    for label,c in [(0,'#2878b5'),(1,'#df7d23')]:
        take=pred==label;ax.scatter(xy[take,0],xy[take,1],s=3,color=c,alpha=.4,label=f'cluster {label}: {take.sum():,}')
    ax.set_xlabel('t-SNE coordinate 1');ax.set_ylabel('t-SNE coordinate 2');ax.legend();finish(fig,'23-full-training-clusters')

    dest=ROOT/'sources/notes'/f'{BASE}-computed-assets.json'
    dest.write_text(json.dumps({'images':manifest,'count':len(manifest),'neural_updates':0},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'images':len(manifest),'manifest':str(dest),'full_images':info['images']},ensure_ascii=False))

if __name__=='__main__':main()
