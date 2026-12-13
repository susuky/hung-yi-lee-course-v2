"""Figures derived from the exact saved Basic DNN runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from train_mnist import unpack
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.dpi':140})
COLORS=['#006b8f','#e07a1f','#4c956c','#b13c63','#7763a6','#7d6747']
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def make_figures(bundle):
    out=bundle['out'];fd=out/'figures';fd.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(fig,num,title,caption,section):
        name=f'{num:02d}-{title}.png';path=fd/name
        fig.savefig(path,dpi=140,bbox_inches='tight',facecolor='white');plt.close(fig)
        with PILImage.open(path) as im:w,h=im.size
        manifest.append({'id':num,'path':'figures/'+name,'width':w,'height':h,'caption':caption,'section_id':section})
    ori=bundle['original'];sho=bundle['short'];root=bundle['original_dir'];new=bundle['short_dir']
    data=np.load(root/'data.npz');X=data['validation_images'];Y=data['validation_labels'];IDs=data['validation_ids']
    inds=[int(np.flatnonzero(Y==k)[0]) for k in range(10)]
    fig,axs=plt.subplots(2,5,figsize=(10,4.6),layout='constrained')
    for a,i in zip(axs.flat,inds):
        a.imshow(X[i],cmap='gray',vmin=0,vmax=255);a.set_title(f'Label {Y[i]} | IDX {IDs[i]}',pad=7);a.axis('off')
    save(fig,1,'mnist-inputs','保存資料中的validation每類第一筆。圖像使用共同0–255灰階；輸入網路前逐像素除以255。','mnist-data-and-splits')
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for color,r in zip(COLORS,ori['runs']):
        h=r['history'];ep=[v['epoch'] for v in h];b=r['best_checkpoint']
        axs[0].plot(ep,[v['validation_loss'] for v in h],label=r['id'],color=color)
        axs[0].plot(b['epoch'],b['validation_loss'],'o',mfc='white',mec=color,ms=7,zorder=4)
        axs[1].plot(ep,[v['validation_accuracy'] for v in h],color=color)
    axs[0].set(xlabel='Epoch',ylabel='Mean unsquared L2',title='Validation objective')
    axs[1].set(xlabel='Epoch',ylabel='Accuracy',title='Validation classification',ylim=(0,1))
    for a in axs:a.grid(alpha=.2)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=9)
    save(fig,2,'six-validation-trajectories','六組20個epoch的validation曲線。空心圈依validation L2最小值選checkpoint；右圖顯示相同參數的分類正確率。','mnist-six-model-results')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for color,r in zip(COLORS[:3],ori['runs'][:3]):
        h=r['history'];v=[q['train_loss'] for q in h]
        axs[0].plot([q['epoch'] for q in h],v,label=r['id'],color=color,marker='.',ms=3)
        axs[1].plot([q['step'] for q in h],v,color=color,marker='.',ms=3)
    for a in axs:a.set_ylabel('Training mean L2');a.grid(alpha=.2)
    axs[0].set(xlabel='Epoch',title='Equal data passes');axs[1].set(xlabel='Parameter updates',title='Different update counts')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=9)
    save(fig,3,'batch-epoch-and-update','隨機seed17的三組batch／學習率曲線。左圖按epoch，右圖按實際更新數；B32每輪188步，B256每輪24步。','mnist-batch-and-learning-rate')
    picked=[ori['runs'][i] for i in [0,3,4]]
    matrices=[]
    for r in picked:
        rd=root/r['id'];lay=load(rd/'parameter-layout.json')
        matrices.extend([unpack(np.load(rd/(stage+'.npz'))['theta'],lay)['W1'] for stage in ['initial','best']])
    bound=max(float(np.max(np.abs(a))) for a in matrices)
    fig,axs=plt.subplots(3,2,figsize=(11,7),layout='constrained')
    for j,(r,aa) in enumerate(zip(picked,axs)):
        for k,a in enumerate(aa):
            im=a.imshow(matrices[2*j+k],cmap='coolwarm',vmin=-bound,vmax=bound,aspect='auto',interpolation='nearest')
            a.set(title=r['id']+' / '+['initial','best'][k],xlabel='Input pixel (0–783)',ylabel='Hidden unit')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='W1 value',shrink=.85)
    save(fig,4,'hidden-weight-symmetry','三種初始化的完整W1矩陣：每列對應一個hidden單元，784欄對應輸入像素。六張矩陣共用同一對稱色階；相同與全零初值組在訓練後仍保持相同的列。','mnist-symmetry-through-training')
    rid=ori['selection']['selected_run'];rd=root/rid;f=np.load(rd/'first-step.npz')
    fig,axs=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
    im=axs[0].imshow(f['target'],cmap='viridis',vmin=0,vmax=1,aspect='auto');axs[0].set_title('One-hot targets')
    axs[1].imshow(f['output'],cmap='viridis',vmin=0,vmax=1,aspect='auto');axs[1].set_title('Initial sigmoid outputs')
    bound=float(np.max(np.abs(f['d_z2'])));im2=axs[2].imshow(f['d_z2'],cmap='coolwarm',vmin=-bound,vmax=bound,aspect='auto');axs[2].set_title('Gradient at output logits')
    for a in axs:a.set(xlabel='Class 0–9',ylabel='First-batch row');a.set_xticks(range(10))
    fig.colorbar(im,ax=axs[:2],label='Target / sigmoid value',shrink=.8);fig.colorbar(im2,ax=axs[2],label='dC / dz2',shrink=.8)
    save(fig,5,'first-batch-backpropagation','依validation選出的seed29／B32模型，其初始第一批的標籤、輸出與output logit梯度。左兩圖共用0–1色階，梯度圖使用對稱色階；每列對應同一筆資料。','mnist-first-batch-output-gradients')
    z=np.load(rd/'best-test-predictions.npz');cm=z['confusion']
    fig,a=plt.subplots(figsize=(7.3,6.3),layout='constrained');im=a.imshow(cm,cmap='Blues',vmin=0)
    for i in range(10):
        for j in range(10):a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()*.5 else '#12232e')
    a.set(xlabel='Predicted class',ylabel='True class',title=f'{rid} | best checkpoint | 10,000 test images');a.set_xticks(range(10));a.set_yticks(range(10));fig.colorbar(im,ax=a,label='Count')
    save(fig,6,'selected-test-confusion','依validation成本選出的模型，在完整10,000筆test上的混淆矩陣。列是真實類別、欄是預測類別，格內數字是樣本數。','mnist-selected-test-confusion')
    wrong=np.flatnonzero(z['labels']!=z['predictions'])[:12]
    fig,axs=plt.subplots(3,4,figsize=(10,8),layout='constrained')
    fig.get_layout_engine().set(h_pad=.12,w_pad=.06,hspace=.1)
    for a,i in zip(axs.flat,wrong):
        a.imshow(data['test_images'][i],cmap='gray',vmin=0,vmax=255)
        a.set_title(f"IDX {z['ids'][i]}: true {z['labels'][i]} → {z['predictions'][i]}\nScore {z['output'][i,z['predictions'][i]]:.4f}",pad=8);a.axis('off')
    for a in list(axs.flat)[len(wrong):]:a.axis('off')
    save(fig,7,'selected-test-errors','已選模型按原test順序的前12筆錯誤。每張列出原IDX索引、真實／預測類別及預測類別的sigmoid分數；所有影像共用0–255灰階。','mnist-read-errors-by-id')
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for color,r in zip(COLORS,sho['runs']):
        h=r['history'];b=r['best_checkpoint'];ep=[v['epoch'] for v in h]
        axs[0].plot(ep,[v['validation_loss'] for v in h],label=r['id'],color=color,marker='.',ms=4)
        axs[0].plot(b['epoch'],b['validation_loss'],'o',mfc='white',mec=color,ms=7,zorder=4)
        axs[1].plot(ep,[v['validation_accuracy'] for v in h],color=color,marker='.',ms=4)
    for a in axs:a.grid(alpha=.2);a.set_xlabel('Epoch')
    axs[0].set(ylabel='Mean L2',title='This run: validation loss');axs[1].set(ylabel='Accuracy',title='This run: validation accuracy',ylim=(0,1))
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=9)
    cfg=bundle['config']['short']
    save(fig,8,'short-run-validation',f"本次CONFIG新跑的六組模型：hidden={cfg['hidden']}、train每類{cfg['train_per_class']}筆、split seed={cfg['split_seed']}。空心圈仍依validation L2選checkpoint。",'rerun-short-mnist')
    fig,axs=plt.subplots(1,2,figsize=(11,5.8),layout='constrained')
    y=np.arange(len(sho['runs']));labs=[r['id'] for r in sho['runs']]
    axs[0].barh(y,[r['scores']['best']['validation']['accuracy'] for r in sho['runs']],color=COLORS)
    axs[1].barh(y,[r['scores']['best']['test']['accuracy'] for r in sho['runs']],color=COLORS)
    for a,split in zip(axs,['validation','test']):
        a.set_yticks(y,labs);a.invert_yaxis();a.set_xlim(0,1);a.set_xlabel('Accuracy');a.set_title('This run: '+split)
        for j,r in enumerate(sho['runs']):
            val=r['scores']['best'][split];a.text(val['accuracy']+.015,j,f"{val['correct']}/{sho['data']['splits'][split]['count']}",va='center',fontsize=8)
        a.set_xlim(0,1.15);a.grid(axis='x',alpha=.2)
    save(fig,9,'short-run-heldout-results','本次新訓練各組在其validation所選checkpoint的結果。兩圖使用相同accuracy刻度；文字列出正確筆數與實際分母。','rerun-short-mnist')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for color,r in zip(COLORS,sho['runs']):
        h=r['history'];ep=[v['epoch'] for v in h]
        axs[0].plot(ep,[v['hidden_permutation_symmetry_gap'] for v in h],label=r['id'],color=color,marker='.',ms=4)
        axs[1].plot(ep,[v['train_loss'] for v in h],color=color,marker='.',ms=4)
    axs[0].set(xlabel='Epoch',ylabel='Maximum parameter difference',title='This run: hidden-unit symmetry')
    axs[1].set(xlabel='Epoch',ylabel='Training mean L2',title='This run: training objective')
    for a in axs:a.grid(alpha=.2)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=9)
    save(fig,10,'short-run-symmetry','本次新訓練的hidden對稱性與training成本。對稱差距取W1各列、b1各項、W2各欄相對第一單元的最大絕對差；零差距的曲線重疊在0。','rerun-short-mnist')
    (fd/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
