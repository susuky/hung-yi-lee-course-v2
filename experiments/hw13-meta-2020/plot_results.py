from pathlib import Path
import argparse,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures' if (ROOT/'data').is_dir() else ROOT.parent.parent/'assets/figures/hw13-meta-2020'
FIG.mkdir(parents=True,exist_ok=True)
COLORS={'maml':'#2166ac','fomaml':'#d95f02','pretrain':'#428c57','maml5':'#7b3294','adagrad5':'#bd3d60','cosine':'#008b8b','reptile':'#9c7a00'}
LABELS={'maml':'MAML (1 train / 3 test steps)','fomaml':'FOMAML (1 / 3)','maml5':'MAML + SGD (5 / 5)','adagrad5':'MAML + AdaGrad (5 / 5)','cosine':'MAML + cosine (1 / 3)','reptile':'Reptile + SGD (5 / 5)'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
def save(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight',facecolor='white');plt.close(fig);print(FIG/name,flush=True)
def regression():
    data={k:json.loads((ROOT/'results/regression'/k/'results.json').read_text()) for k in ['maml','fomaml','pretrain']}
    fig,ax=plt.subplots(figsize=(8.5,4.5));steps=[0,1,5,10]
    for k,v in data.items():
        y=[v['evaluation']['metrics'][str(t)]['mean_mse'] for t in steps]
        ax.plot(steps,y,'o-',label=k.upper() if k!='pretrain' else 'Pretraining',color=COLORS[k],lw=2)
        for t,m in zip(steps,y):
            if t==0:continue
            ax.annotate(f'{m:.3f}',(t,m),xytext=(0,-10 if k=='maml' else 8),textcoords='offset points',ha='center',fontsize=9,color=COLORS[k])
    ax.set(xlabel='SGD adaptation steps (learning rate 0.01)',ylabel='Mean query-grid MSE',title='50,000 training updates | 100 new tasks | 10 support points',xticks=steps,ylim=(0,5.2));ax.grid(alpha=.18);ax.legend();fig.tight_layout();save(fig,'regression-adaptation.png')
    fig,axes=plt.subplots(2,2,figsize=(10.5,7),sharex=True)
    for i,ax in enumerate(axes.flat):
        base=data['maml']['evaluation']['first_four_tasks'][i];x=base['grid_x']
        ax.plot(x,base['true_y'],color='#222',lw=2,label='Target sine')
        for k,v in data.items():
            task=v['evaluation']['first_four_tasks'][i]
            ax.plot(x,task['predictions']['1'],color=COLORS[k],lw=1.7,label=k.upper()+' after 1 step' if k!='pretrain' else 'Pretraining after 1 step')
        ax.scatter(base['support_x'],base['support_y'],color='#222',s=23,zorder=5,label='10 support points')
        ax.set(title=f"Fixed task {i}: a={base['amplitude']:.2f}, phase={base['phase']:.2f}",xlabel='x',ylabel='y');ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9);fig.suptitle('50,000 training updates | first four fixed evaluation tasks',y=1.02);fig.tight_layout(rect=(0,.1,1,1));save(fig,'regression-first-four-tasks.png')
def classification():
    variants=['maml','fomaml','maml5','adagrad5','cosine','reptile']
    rows={k:json.loads((ROOT/'results/classification'/k/'test.json').read_text()) for k in variants}
    fig,ax=plt.subplots(figsize=(9.8,5.7))
    for k in variants:
        h=json.loads((ROOT/'results/classification'/k/'history.json').read_text())
        ax.plot([r['update'] for r in h],[r['validation_accuracy']*100 for r in h],marker='o',markersize=3,label=LABELS[k],color=COLORS[k],lw=1.8)
    ax.set(xlabel='Outer updates (8 tasks per update)',ylabel='Validation accuracy (%)',ylim=(0,100),title='Fixed 80 validation tasks | 400 queries | same initial model and training tasks');ax.grid(alpha=.18);ax.legend(ncol=2,loc='lower right',fontsize=9);fig.tight_layout();save(fig,'classification-validation.png')
    fig,ax=plt.subplots(figsize=(10,5));pos=np.arange(len(variants));values=[rows[k]['accuracy']*100 for k in variants]
    bars=ax.bar(pos,values,color=[COLORS[k] for k in variants],width=.65)
    for bar,k,v in zip(bars,variants,values):
        ax.text(bar.get_x()+bar.get_width()/2,v+1.5,f"{v:.2f}%\n{rows[k]['correct']}/600",ha='center',fontsize=10)
    ax.set(xticks=pos,xticklabels=['MAML\n1/3 steps','FOMAML\n1/3 steps','SGD\n5/5 steps','AdaGrad\n5/5 steps','Cosine\n1/3 steps','Reptile\n5/5 steps'],ylim=(0,108),ylabel='Test accuracy (%)',title='Current official archive | 120 fixed tasks | 600 queries');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);fig.tight_layout();save(fig,'classification-test.png')
    reference=ROOT/'results/reference-budget/maml';h=json.loads((reference/'history.json').read_text());test=json.loads((reference/'test.json').read_text())
    fig,ax=plt.subplots(figsize=(8.5,4.5));ax.plot([r['update'] for r in h],[r['validation_accuracy']*100 for r in h],'o-',color=COLORS['maml'],label='Validation: 120 tasks / 600 queries')
    ax.scatter([800],[test['accuracy']*100],marker='*',s=190,color='#bd3d60',zorder=5,label=f"Final test: {test['correct']}/600 ({test['accuracy']*100:.2f}%)")
    ax.set(xlabel='Outer updates (32 tasks per update)',ylabel='Accuracy (%)',ylim=(0,103),title='Original training budget: 800 updates = 25,600 task exposures');ax.grid(alpha=.18);ax.legend(loc='lower right');fig.tight_layout();save(fig,'reference-budget.png')
def main():
    p=argparse.ArgumentParser();p.add_argument('--regression-only',action='store_true');args=p.parse_args();regression()
    if not args.regression_only:classification()
if __name__=='__main__':main()
