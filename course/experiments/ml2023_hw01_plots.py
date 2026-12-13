"""Figures for the active 2023 HW1 run; all numbers come from passed results."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter
from ml2023_hw01_mechanics import load_data

plt.rcParams.update({'font.family':'Microsoft JhengHei','font.size':12,
  'axes.unicode_minus':False,'figure.facecolor':'white','axes.spines.top':False,
  'axes.spines.right':False})
BLUE='#246a92';ORANGE='#d06b2c';GREEN='#39765a';GRAY='#929aa3'
LABEL={'random':'隨機留出','ordered_gap':'州內後段留出',
       'with_id':'保留 id','without_id':'刪除 id'}

def save(fig,figdir,name):
    p=Path(figdir)/name;p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,dpi=160,bbox_inches='tight',facecolor='white');plt.close(fig)
    return str(p)

def plot_all(mechanics,reference,batch_metrics,figdir):
    h,d,_,test=load_data();sp=mechanics['splits'];paths={}
    fig,ax=plt.subplots(figsize=(12,4.4))
    parts=[('id（0）',0,1,GRAY),('34 州',1,34,BLUE),('Day 1：18',35,18,GREEN),
           ('Day 2：18',53,18,'#68856c'),('Day 3：17',71,17,'#8cb19b'),
           ('答案',88,1,ORANGE)]
    for label,left,width,c in parts:
        ax.add_patch(Rectangle((left,.6),width,.65,facecolor=c,edgecolor='white'))
        if width>1:ax.text(left+width/2,.925,label,ha='center',va='center',color='white',fontsize=13)
        else:ax.annotate(label,(left+.5,1.25),(left+.5,1.6),ha='center',
             arrowprops={'arrowstyle':'-','color':c},color=c)
    ax.set_xlim(-2,91);ax.set_ylim(0,2.05);ax.set_yticks([])
    ax.set_xticks([1,35,53,71,88]);ax.set_xlabel('原 CSV 欄索引（0 起算）')
    ax.set_title('2023 CSV：序號 1 欄＋州別 34 欄＋三天資料',pad=18)
    ax.text(44,.15,f"train {d.shape[0]} × {d.shape[1]}　｜　test {test.shape[0]} × {test.shape[1]}　｜　移除 id 後輸入 {d.shape[1]-2} 欄",
       ha='center',fontsize=13)
    paths['schema']=save(fig,figdir,'01-schema.png')

    start=sp['random']['overlap']['first_target_reappearance']
    start=0 if start is None else start
    trset=set(sp['random']['train_rows']);n=6
    fig,ax=plt.subplots(figsize=(12,5.4))
    for row in range(n):
        idx=start+row
        for j,col in enumerate([52,70,88]):
            ax.add_patch(Rectangle((row+j,row),1,1,
              facecolor=ORANGE if j==2 else BLUE,alpha=.15,edgecolor='white',lw=3))
            ax.text(row+j+.5,row+.4,f'{d[idx,col]:.4f}',ha='center',va='center',fontsize=12)
            ax.text(row+j+.5,row+.73,'target' if j==2 else f'Day {j+1}',
              ha='center',va='center',fontsize=9,color=ORANGE if j==2 else BLUE)
    ax.set_xlim(-.1,n+2.1);ax.set_ylim(n+.1,-.1)
    ax.set_yticks(np.arange(n)+.5,[f"id {start+i}：{'訓練' if start+i in trset else '驗證'}" for i in range(n)])
    ax.set_xticks(np.arange(n+2)+.5,[f'位置 {j}' for j in range(n+2)])
    ax.set_xlabel('沿視窗向前移的相對位置；CSV 未提供日期')
    ax.set_title('同一個值，會從前一列的 target 移到下一列的 Day 2',pad=16)
    ax.tick_params(length=0)
    paths['windows']=save(fig,figdir,'02-overlapping-windows.png')

    first=np.flatnonzero(np.argmax(d[:,1:35],axis=1)==0)
    colors=np.full((2,len(first)),1)
    for ri,name in enumerate(['random','ordered_gap']):
        a=sp[name];val=set(a['valid_rows']);excluded=set(a['excluded_rows'])
        colors[ri]=[2 if i in val else 0 if i in excluded else 1 for i in first]
    fig,ax=plt.subplots(figsize=(12,4))
    ax.imshow(colors,aspect='auto',cmap=ListedColormap(['#dddddd',BLUE,ORANGE]),vmin=0,vmax=2)
    ax.set_yticks([0,1],['隨機留出','州內後段留出']);ax.set_xlabel(f'{h[1]} 州內原始列序號')
    ax.set_title(f"同一份 CSV，兩種驗證題目（後段切分隔 {mechanics['settings']['ordered_gap_rows']} 列）",pad=18)
    handles=[Rectangle((0,0),1,1,color=c) for c in [BLUE,ORANGE,'#ddd']]
    ax.legend(handles,['訓練','驗證','隔開的視窗'],loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False)
    paths['splits']=save(fig,figdir,'03-splits.png')

    names=['Day 2 原值','兩天平均','線性：2 欄','線性：88 欄','線性：87 欄','線性：53 欄']
    fig,ax=plt.subplots(figsize=(12,5.8));xx=np.arange(len(names))
    for offset,name,c in [(-.18,'random',BLUE),(.18,'ordered_gap',ORANGE)]:
        a=sp[name];vals=[a['baseline_mse']['copy_day2'],a['baseline_mse']['mean_history']]+[a['ols'][k]['mse'] for k in ['history2','all88','all87','survey53']]
        bars=ax.bar(xx+offset,vals,width=.34,color=c,label=f"{LABEL[name]}（{a['counts']['valid']} 筆）")
        ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
    ax.set_xticks(xx,names);ax.set_ylabel('逐筆平均 MSE');ax.set_ylim(0,ax.get_ylim()[1]*1.13)
    ax.set_title('先看歷史值基準，再比較同一套線性擬合')
    ax.legend(frameon=False)
    paths['baselines']=save(fig,figdir,'04-baselines.png')

    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for name,c in [('random',BLUE),('ordered_gap',ORANGE)]:
        rows=sp[name]['ridge'];alphas=[r['alpha'] for r in rows]
        axs[0].plot(alphas,[r['mse'] for r in rows],'o-',color=c,label=LABEL[name])
        axs[0].axhline(sp[name]['ols']['all87']['mse'],ls='--',color=c,alpha=.5)
        axs[1].plot(alphas,[r['coefficient_l2'] for r in rows],'o-',color=c,label=LABEL[name])
    for ax in axs:
        ax.set_xscale('log');ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'));ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('alpha（SSE 的正則化係數）');ax.grid(alpha=.15)
    axs[0].set_ylabel('驗證 MSE');axs[1].set_ylabel('標準化後權重的 L2 長度')
    axs[0].set_title('虛線：87 欄普通最小平方');axs[1].set_title('懲罰增強，係數縮小')
    axs[0].legend(frameon=False);fig.suptitle('同一個 alpha 同時改變係數大小與預測誤差',y=1.04,fontsize=16)
    paths['ridge']=save(fig,figdir,'05-ridge.png')

    ranked=sp['random']['correlations'][:mechanics['settings']['top_k']]
    fig,ax=plt.subplots(figsize=(12,max(4.5,.42*len(ranked)+1.2)))
    ax.barh(range(len(ranked)),[r['r'] for r in ranked],color=BLUE)
    ax.set_yticks(range(len(ranked)),[r['label'] for r in ranked]);ax.invert_yaxis()
    lo=min(0,min(r['r'] for r in ranked));ax.set_xlim(lo-.04,1.12)
    for i,r in enumerate(ranked):ax.text(r['r']+.012 if r['r']>=0 else r['r']-.012,i,f"{r['r']:.4f}",
        ha='left' if r['r']>=0 else 'right',va='center')
    ax.axvline(0,color=GRAY,lw=.8);ax.set_xlabel('與 target 的 Pearson r（依絕對值排序）')
    ax.set_title(f"只用 {sp['random']['counts']['train']} 筆訓練列選前 {len(ranked)} 欄")
    paths['correlation']=save(fig,figdir,'06-correlations.png')

    fig,ax=plt.subplots(figsize=(12,5.6))
    for name,c in [('with_id',BLUE),('without_id',ORANGE)]:
        arm=reference['arms'][name];rec=arm['records']
        ax.plot([r['epoch'] for r in rec],[r['valid_sample_mse'] for r in rec],color=c,lw=1.1,label=LABEL[name])
        b=arm['best_by_original_metric']
        ax.scatter([b['epoch']],[b['valid_sample_mse']],color=c,marker='*',s=150,zorder=3)
    ax.set_yscale('log');ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}'));ax.yaxis.set_minor_formatter(NullFormatter());ax.set_xlabel('epoch');ax.set_ylabel('601 筆逐筆 MSE' if len(reference['arms']['with_id']['validation_target'])==601 else '逐筆 MSE')
    ax.set_title('相同其餘初始權重、相同批次順序；星號是原規則選中的檢查點')
    ax.legend(frameon=False);ax.grid(alpha=.15)
    paths['training']=save(fig,figdir,'07-training.png')

    fig,axs=plt.subplots(1,2,figsize=(12,5.2))
    labels=[];orig=[];changed=[];delta=[]
    for name in ['with_id','without_id']:
        a=reference['arms'][name];labels.append(f"{LABEL[name]}\n{a['input_dim']} 欄／{a['parameters']} 參數")
        orig.append(a['best_checkpoint_sample_mse']);changed.append(a['id_reversal_sample_mse'])
        delta.append(a['id_reversal_prediction_mean_absolute_change'])
    x=np.arange(2)
    for off,values,c,lab in [(-.18,orig,BLUE,'原始輸入'),(.18,changed,ORANGE,'反轉 id 順序')]:
        bars=axs[0].bar(x+off,values,width=.34,color=c,label=lab)
        axs[0].bar_label(bars,fmt='%.4f',padding=4)
    bars=axs[1].bar(x,delta,width=.55,color=[BLUE,ORANGE])
    axs[1].bar_label(bars,fmt='%.4f',padding=4)
    for ax in axs:ax.set_xticks(x,labels);ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    axs[0].set_ylabel('驗證 MSE');axs[1].set_ylabel('預測平均絕對變動')
    axs[0].legend(frameon=False);fig.suptitle('其他特徵不動，只換 id 的排列',y=1.02,fontsize=16)
    paths['id_effect']=save(fig,figdir,'08-id-effect.png')

    fig,ax=plt.subplots(figsize=(12,5))
    rows=[batch_metrics['arms'][name] for name in ['with_id','without_id']]
    b=ax.boxplot([r['unweighted_batch_mses'] for r in rows],positions=[1,2],widths=.35,patch_artist=True)
    for box,c in zip(b['boxes'],[BLUE,ORANGE]):box.set_facecolor(c);box.set_alpha(.3)
    ax.scatter([1,2],[r['sample_mse'] for r in rows],marker='D',s=75,color=GREEN,label='逐筆 MSE（固定）',zorder=4)
    ax.set_xticks([1,2],[f"{LABEL[n]}\nbatch 大小：{','.join(map(str,r['batch_sizes']))}" for n,r in zip(['with_id','without_id'],rows)])
    ax.set_ylabel('驗證分數');ax.set_title(f"固定模型與預測，重排 {batch_metrics['repeats']} 次驗證批次")
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
    paths['batch_metric']=save(fig,figdir,'09-batch-metric.png')

    fig,axs=plt.subplots(1,2,figsize=(12,5.2),sharex=True,sharey=True)
    lo=min(min(a['validation_target']) for a in reference['arms'].values())
    hi=max(max(a['validation_target']) for a in reference['arms'].values())
    for ax,name,c in zip(axs,['with_id','without_id'],[BLUE,ORANGE]):
        a=reference['arms'][name];ax.scatter(a['validation_target'],a['validation_prediction'],s=12,alpha=.5,color=c)
        ax.plot([lo,hi],[lo,hi],'--',color=GRAY);ax.set_xlabel('真實 tested_positive')
        ax.set_title(f"{LABEL[name]}：MSE {a['best_checkpoint_sample_mse']:.4f}")
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15)
    axs[0].set_ylabel('最佳檢查點的預測');fig.suptitle('每個點是一筆保留的驗證資料',y=1.02,fontsize=16)
    paths['predictions']=save(fig,figdir,'10-predictions.png')
    return paths
