"""由保存模型與本輪新訓練結果製作實訓圖。"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from PIL import Image
from notebook_training_tools import read_result,history_table,summary_table,first_tables,score_grid
from intro_examples import diamond
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
COLORS=['#14638a','#cb5d24','#5c4b99','#22816d']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})

def rel(path):
    path=Path(path).resolve()
    try:return path.relative_to(ROOT).as_posix()
    except ValueError:return path.as_posix()

def make_figures(saved_dir,new_dir,out,inspect_run):
    saved_dir=Path(saved_dir);new_dir=Path(new_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    saved=read_result(saved_dir);new=read_result(new_dir);records=[]
    def put(fig,number,slug,title,caption,section,source=None):
        path=out/f'{number:02}-{slug}.png';fig.savefig(path,dpi=130,bbox_inches='tight',facecolor='white');plt.close(fig)
        w,h=Image.open(path).size;records.append(dict(id=f'training-{number:02}',path=rel(path),title=title,caption=caption,alt=caption,width=w,height=h,section_id=section,source_url=rel(source or saved_dir/'results.json')))

    axis=np.linspace(-1,1,241);xx,yy=np.meshgrid(axis,axis)
    truth=diamond(np.column_stack([xx.ravel(),yy.ravel()]))[2].reshape(xx.shape)
    data=np.load(saved_dir/'train-data.npz')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].imshow(truth,extent=(-1,1,-1,1),origin='lower',cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
    ax[0].set_title('Target: 16 diamonds')
    ax[1].scatter(data['X'][:,0],data['X'][:,1],c=data['y'],cmap=ListedColormap(['#b4c4ce','#123f68']),vmin=0,vmax=1,s=2,alpha=.65,rasterized=True)
    ax[1].set_title(f"Saved training inputs: {len(data['y']):,}")
    for a in ax:a.set(xlabel='x0',ylabel='x1',xlim=(-1,1),ylim=(-1,1),aspect='equal')
    fig.tight_layout();put(fig,1,'target-data','Target and saved data','左圖由明列距離公式畫出16個菱形，右圖為保存的10000筆訓練輸入；深色表示標籤1。','diamond-target-formula')

    def history_plot(result,directory):
        architectures=list(result['config']['architectures']);sizes=result['config']['train_sizes'];seeds=result['config']['initialization_seeds']
        fig,axes=plt.subplots(len(architectures),len(sizes),figsize=(4*len(sizes),3.1*len(architectures)),squeeze=False)
        h=history_table(directory);v=np.r_[h.train_bce,h.validation_bce];lo=min(v.min(),np.log(2));hi=max(v.max(),np.log(2));pad=max(.01,.08*(hi-lo))
        for i,arch in enumerate(architectures):
            for j,n in enumerate(sizes):
                a=axes[i,j]
                for k,seed in enumerate(seeds):
                    name=f'{arch}-n{n}-s{seed}';q=h[h.run==name]
                    a.plot(q.epoch,q.train_bce,color=COLORS[k%4],lw=1.2)
                    a.plot(q.epoch,q.validation_bce,color=COLORS[k%4],lw=1.2,ls='--')
                a.axhline(np.log(2),color='#777777',ls=':',lw=.8)
                a.set(title=f'{arch} | n={n:,}',xlabel='Epoch',ylabel='Mean BCE',ylim=(lo-pad,hi+pad))
                a.grid(alpha=.18)
        handles=[Line2D([0],[0],color=COLORS[k%4],label=f'seed {s}') for k,s in enumerate(seeds)]
        handles += [Line2D([0],[0],color='black',label='train'),Line2D([0],[0],color='black',ls='--',label='validation')]
        fig.legend(handles=handles,loc='lower center',ncol=len(handles),frameon=False)
        fig.tight_layout(rect=(0,.06,1,1));return fig
    put(history_plot(saved,saved_dir),2,'all-history','All saved learning curves','十二組完整學習曲線共用BCE縱軸；實線為訓練，虛線為驗證，灰點線為log 2。','all-twelve-training-results')

    fig,axes=plt.subplots(1,2,figsize=(11,4.2));baseline=saved['split_counts']['test']['positive']/saved['split_counts']['test']['n']
    for i,arch in enumerate(saved['config']['architectures']):
        q=[r for r in saved['selected'] if r['architecture']==arch]
        axes[0].plot([r['n'] for r in q],[r['metrics']['validation']['bce'] for r in q],'-o',label=arch,color=COLORS[i])
        axes[1].plot([r['n'] for r in q],[r['metrics']['test']['accuracy'] for r in q],'-o',label=arch,color=COLORS[i])
        for r in q:axes[1].annotate(f"{100*r['metrics']['test']['accuracy']:.2f}%",(r['n'],r['metrics']['test']['accuracy']),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8,color=COLORS[i])
    axes[0].set(title='Selected by validation BCE',xlabel='Training examples',ylabel='Validation BCE')
    axes[1].axhline(baseline,color='#555555',ls=':',label=f'always 1: {100*baseline:.2f}%')
    axes[1].set(title='Selected checkpoints on the shared test set',xlabel='Training examples',ylabel='Accuracy',ylim=(.46,.73))
    for a in axes:a.legend(frameon=False,fontsize=8);a.grid(alpha=.18)
    fig.tight_layout();put(fig,3,'selected-comparison','Validation selection and test accuracy','每個架構及筆數先依驗證BCE選epoch與seed，再讀共同測試集。固定猜1的測試基準為50.39%。','training-size-comparison')

    def regions(result,directory):
        architectures=list(result['config']['architectures']);sizes=result['config']['train_sizes']
        fig,axes=plt.subplots(len(architectures),len(sizes),figsize=(3.6*len(sizes)+.6,3.7*len(architectures)),squeeze=False)
        for i,arch in enumerate(architectures):
            for j,n in enumerate(sizes):
                r=next(r for r in result['selected'] if r['architecture']==arch and r['n']==n)
                axis,prob,truth=score_grid(directory,r['selected_run'])
                a=axes[i,j];im=a.imshow(prob,extent=(-1,1,-1,1),origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
                for cx in [-.75,-.25,.25,.75]:
                    for cy in [-.75,-.25,.25,.75]:
                        a.plot([cx-.25,cx,cx+.25,cx,cx-.25],[cy,cy+.25,cy,cy-.25,cy],color='#ffdd66',lw=.6)
                if prob.min()<.5<prob.max():a.contour(axis,axis,prob,levels=[.5],colors=['white'],linewidths=.9)
                a.set(title=f"{arch}, n={n:,}\n{r['selected_run'].split('-')[-1]} | test {100*r['metrics']['test']['accuracy']:.2f}%",xlabel='x0',ylabel='x1',aspect='equal')
        fig.subplots_adjust(left=.07,right=.87,bottom=.09,top=.9,wspace=.25,hspace=.38)
        cax=fig.add_axes([.9,.19,.018,.61]);fig.colorbar(im,cax=cax,label='P(y=1)')
        fig.text(.48,.02,'Yellow: target boundary   White: learned p=0.5 boundary',ha='center',fontsize=9)
        return fig
    put(regions(saved,saved_dir),4,'selected-regions','Saved selected decision regions','六個保存checkpoint共用0至1機率色階；黃色為目標菱形邊界，白色為模型p=.5邊界。','decision-regions-from-checkpoints')

    tab=summary_table(saved);cats=[(arch,n)for arch in saved['config']['architectures']for n in saved['config']['train_sizes']]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,(arch,n) in enumerate(cats):
        for k,seed in enumerate(saved['config']['initialization_seeds']):
            q=tab[tab.run==f'{arch}-n{n}-s{seed}'].iloc[0];x=i+(k-.5)*.15
            axes[0].scatter(x,q.validation_bce,color=COLORS[k],s=45)
            axes[1].scatter(x,q.test_accuracy,color=COLORS[k],s=45)
    labels=[f'{a}\n{n:,}'for a,n in cats]
    for a in axes:a.set_xticks(range(len(cats)),labels,fontsize=8);a.grid(axis='y',alpha=.18)
    axes[0].set(title='Best validation BCE within each seed',ylabel='Validation BCE')
    axes[1].set(title='Corresponding test accuracy',ylabel='Test accuracy',ylim=(.46,.73));axes[1].axhline(baseline,color='#777777',ls=':')
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color=COLORS[k],label=f'seed {s}')for k,s in enumerate(saved['config']['initialization_seeds'])],loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1));put(fig,5,'seed-differences','Initialization differences','每個點對應該seed內驗證BCE最小的epoch；兩個seed的驗證成本與測試正確率分列。','seed-and-optimization-differences')

    target='deep14-n5000-s17';h=history_table(saved_dir);h=h[h.run==target];best=next(r['best_epoch']for r in saved['runs']if r['name']==target)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a,col,label in zip(ax,['validation_bce','validation_accuracy'],['Validation BCE','Validation accuracy']):
        a.plot(h.epoch,h[col],color=COLORS[0]);a.axvline(best,color=COLORS[1],ls='--');a.set(xlabel='Epoch',ylabel=label,title=target);a.grid(alpha=.18)
        for e in [99,100]:
            y=float(h.loc[h.epoch==e,col].iloc[0]);a.scatter([e],[y],color=COLORS[1],s=25)
            text_y=(.20 if e==99 else .34) if col=='validation_bce' else (.62 if e==99 else .83)
            a.annotate(f'{e}: {y:.6f}',(e,y),xytext=(.43,text_y),textcoords='axes fraction',fontsize=8,ha='left',va='center',bbox=dict(fc='white',alpha=.9,ec='none'),arrowprops=dict(arrowstyle='-',lw=.7,color='#555555'))
    fig.tight_layout();put(fig,6,'selection-metric','Loss and accuracy choose different epochs','deep14、5000筆、seed17依BCE選第99輪；第100輪的驗證正確率較高，BCE也較高。','validation-checkpoint-selection')

    first=first_tables(saved_dir,inspect_run);p=first['parameters']
    fig,ax=plt.subplots(2,1,figsize=(10,5.6),sharex=True)
    ax[0].plot(np.arange(len(p)),p.gradient,lw=.8,color=COLORS[0]);ax[0].set(ylabel='Gradient',title=inspect_run+' | first batch')
    ax[1].plot(np.arange(len(p)),p.params_after-p.params_before,lw=.8,color=COLORS[1]);ax[1].set(xlabel='Flattened parameter index',ylabel='Applied parameter change')
    for a in ax:a.axhline(0,color='#666666',lw=.7);a.grid(alpha=.15)
    fig.tight_layout();put(fig,7,'first-gradient-update','Gradient and applied Adam step',f'{inspect_run}首批全部{len(p)}個參數梯度及實際參數變化；下圖為更新後減更新前。','adam-first-update')

    first=first_tables(saved_dir,inspect_run);b=first['batch']
    fig,ax=plt.subplots(1,2,figsize=(10,4.1))
    for label,col in [(0,COLORS[0]),(1,COLORS[1])]:
        q=b[b.target==label];ax[0].scatter(q.x0,q.x1,c=col,s=16,label=f'y={label}',alpha=.75)
        ax[1].hist(q.probability,bins=np.linspace(0,1,21),alpha=.6,color=col,label=f'y={label}')
    ax[0].set(xlabel='x0',ylabel='x1',title=f'First batch: {len(b)} saved examples',aspect='equal')
    ax[1].axvline(.5,color='#555555',ls=':');ax[1].set(xlabel='Initial P(y=1)',ylabel='Examples',title=f'Mean BCE {first["loss"]:.9f}')
    handles,labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.08,1,1));put(fig,8,'first-batch','First batch inputs and probabilities',f'{inspect_run}首批的全部輸入與初始機率分布，顏色依原標籤分開。','first-training-batch')

    put(history_plot(new,new_dir),9,'new-history','New run learning curves',f'本輪新訓練：data seed {new["config"]["data_seed"]}、{new["config"]["epochs"]} epochs；實線訓練、虛線驗證，所有panel共用BCE尺度。','rerun-diamond-experiment',new_dir/'results.json')
    put(regions(new,new_dir),10,'new-regions','New run selected regions',f'本輪新資料與設定選出的模型；data seed {new["config"]["data_seed"]}，色階固定0至1，黃線為同一明列目標。','rerun-diamond-experiment',new_dir/'results.json')
    (out/'manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return records
