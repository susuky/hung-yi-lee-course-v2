"""MLDS2018 導論的七組可重跑補算。Python 3.9+；圖表另用 matplotlib。"""
from pathlib import Path
import argparse, json, math

def linear_fit(xs, ys):
    mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
    a=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    return a, my-a*mx

def mse(pred, truth):
    return sum((a-b)**2 for a,b in zip(pred,truth))/len(truth)

def run(cfg):
    out={}
    out['rounding']=[{'x':x,'toward_zero':math.trunc(x),'nearest_even':round(x)} for x in cfg['rounding']]
    xs=cfg['expressiveness']['x']; ys=[abs(x) for x in xs]; a,b=linear_fit(xs,ys)
    pred=[a*x+b for x in xs]; relu=[max(0,x)+max(0,-x) for x in xs]
    out['expressiveness']={'x':xs,'target':ys,'linear_a':a,'linear_b':b,'linear_predictions':pred,
        'two_relu_predictions':relu,'linear_mse':mse(pred,ys),'two_relu_mse':mse(relu,ys)}
    c=cfg['optimization']; paths=[]
    for eta in c['learning_rates']:
        w=list(c['initial']); rows=[]
        for step in range(c['steps']+1):
            err=[w[j]-c['target'][j] for j in range(2)]
            grad=[2*c['curvature'][j]*err[j] for j in range(2)]
            rows.append({'step':step,'w':w[:],'gradient':grad,'loss':sum(c['curvature'][j]*err[j]**2 for j in range(2))})
            w=[w[j]-eta*grad[j] for j in range(2)]
        paths.append({'eta':eta,'error_factors':[1-2*eta*k for k in c['curvature']],'rows':rows})
    out['optimization']={'curvature':c['curvature'],'target':c['target'],'paths':paths}
    c=cfg['generalization']; a,b=linear_fit(c['train_x'],c['train_y'])
    lookup=dict(zip(c['train_x'],c['train_y'])); mean=sum(c['train_y'])/len(c['train_y'])
    pred_lookup=[lookup.get(x,mean) for x in c['test_x']]
    pred_line=[a*x+b for x in c['test_x']]
    out['generalization']={'train_x':c['train_x'],'train_y':c['train_y'],'test_x':c['test_x'],'test_y':c['test_y'],
        'line_a':a,'line_b':b,'lookup_default':mean,'lookup_test_predictions':pred_lookup,'line_test_predictions':pred_line,
        'lookup_train_mse':mse([lookup[x] for x in c['train_x']],c['train_y']),
        'line_train_mse':mse([a*x+b for x in c['train_x']],c['train_y']),
        'lookup_test_mse':mse(pred_lookup,c['test_y']),'line_test_mse':mse(pred_line,c['test_y'])}
    c=cfg['sequence']; rows=[]
    for first in ['A','B']:
        for second in ['E','F']:
            rows.append({'sequence':first+second,'first_probability':c['first'][first],
                'conditional_probability':c['second'][first][second],
                'joint_probability':c['first'][first]*c['second'][first][second]})
    first=max(['A','B'],key=lambda v:c['first'][v]);second=max(['E','F'],key=lambda v:c['second'][first][v])
    best=max(rows,key=lambda v:v['joint_probability'])
    out['sequence']={'candidates':rows,'sum':sum(x['joint_probability'] for x in rows),
        'greedy':first+second,'greedy_probability':c['first'][first]*c['second'][first][second],
        'best':best['sequence'],'best_probability':best['joint_probability']}
    c=cfg['return']; values=[]
    for gamma in c['gammas']:
        delayed=sum(gamma**t*r for t,r in enumerate(c['delayed_rewards']))
        immediate=sum(gamma**t*r for t,r in enumerate(c['immediate_rewards']))
        values.append({'gamma':gamma,'delayed_return':delayed,'immediate_return':immediate,
            'higher_return':'delayed' if delayed>immediate else 'immediate' if immediate>delayed else 'tie'})
    out['return']={'delayed_rewards':c['delayed_rewards'],'immediate_rewards':c['immediate_rewards'],'rows':values}
    out['grade']={'homework_scores':cfg['grade'],'weighted_contributions':[x*.25 for x in cfg['grade']],
        'weighted_homework_score':sum(cfg['grade'])/4}
    return out

def plots(cfg, result, directory, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    r=result['expressiveness']; lo=min(r['x'])-1;hi=max(r['x'])+1
    grid=[lo+(hi-lo)*i/200 for i in range(201)]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(grid,[abs(x) for x in grid],label='Two ReLU units: |x|',color='#008b8b')
    ax.plot(grid,[r['linear_a']*x+r['linear_b'] for x in grid],label='Best affine fit',color='#c85c36')
    ax.scatter(r['x'],r['target'],label='Training targets',color='#132f55',zorder=4)
    ax.set(xlabel='x',ylabel='prediction');ax.legend();ax.grid(alpha=.18);fig.tight_layout()
    fig.savefig(directory/(name+'-function-set.png'),dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for p in result['optimization']['paths']:
        ax.plot([r['step'] for r in p['rows']],[r['loss'] for r in p['rows']],marker='o',label='eta = '+str(p['eta']))
    ax.set(xlabel='update step',ylabel='loss (log scale)',yscale='log');ax.legend();ax.grid(alpha=.18);fig.tight_layout()
    fig.savefig(directory/(name+'-optimization.png'),dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    r=result['generalization']
    axes[0].scatter(r['train_x'],r['train_y'],label='Training targets',color='#132f55')
    axes[0].scatter(r['test_x'],r['test_y'],marker='x',s=80,label='Held-out targets',color='#008b8b')
    axes[0].plot(r['test_x'],r['lookup_test_predictions'],'o--',label='Lookup prediction',color='#c85c36')
    axes[0].plot(r['test_x'],r['line_test_predictions'],'s:',label='Affine prediction',color='#008b8b')
    axes[0].set(xlabel='x',ylabel='y');axes[0].legend(fontsize=8)
    labels=['Lookup','Affine'];axes[1].bar([0-.16,1-.16],[r['lookup_train_mse'],r['line_train_mse']],.32,label='Train')
    axes[1].bar([0+.16,1+.16],[r['lookup_test_mse'],r['line_test_mse']],.32,label='Held-out')
    axes[1].set_xticks([0,1]);axes[1].set_xticklabels(labels);axes[1].set_ylabel('MSE');axes[1].legend()
    fig.tight_layout();fig.savefig(directory/(name+'-generalization.png'),dpi=180);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=here/'data/default.json')
    ap.add_argument('--output',type=Path);ap.add_argument('--plots',action='store_true')
    args=ap.parse_args();cfg=json.loads(args.input.read_text(encoding='utf-8'));result=run(cfg)
    target=args.output or here/('results-'+args.input.stem+'.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.plots:plots(cfg,result,here/'figures',args.input.stem)
    print(json.dumps({'output':str(target),'groups':len(result),'results':result},ensure_ascii=False))

if __name__=='__main__':main()
