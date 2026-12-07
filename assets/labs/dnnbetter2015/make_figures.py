from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dnnbetter2015_examples import shallow_cost

COLORS=['#146c94','#e36b31','#367d4a','#8354a4']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17})

def make_figures(result,out):
    g=result['groups'];out=Path(out);out.mkdir(parents=True,exist_ok=True);paths=[]
    def save(fig,name):
        path=out/name;fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white');plt.close(fig);paths.append(str(path))
    d=g['original_data'];x=np.array(d['x']);y=np.array(d['y']);fit=np.array(d['mse_optimum']['theta']);ref=np.array(d['reference']['theta'])
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    axs[0].scatter(x,y,color=COLORS[0],s=25,label=f'{len(x)} displayed samples')
    axs[0].plot(x,x*ref[0]+ref[1],color=COLORS[1],label=f'Reference: w={ref[0]:g}, b={ref[1]:g}')
    axs[0].plot(x,x*fit[0]+fit[1],color=COLORS[2],ls='--',label=f'MSE fit: w={fit[0]:.6f}, b={fit[1]:.3f}')
    axs[0].set(xlabel='x',ylabel='prediction / target',title='The same data, two named objectives');axs[0].legend(fontsize=9)
    residual=y-(x*ref[0]+ref[1]);axs[1].bar(x,residual,width=.34,color=np.where(residual>=0,COLORS[0],COLORS[1]))
    axs[1].axhline(0,color='#444',lw=1);axs[1].set(xlabel='x',ylabel='target - reference prediction',title=f'Reference MAE = {d["reference"]["mae"]:.3f}')
    save(fig,'01-data-and-objectives.png')
    lr=g['learning_rates'];opt=lr['mse_optimum']['mse']
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    for color,(key,run) in zip(COLORS,lr['runs'].items()):
        tr=run['trace'];steps=np.array([a['step'] for a in tr]);vals=np.array([a['loss_after'] for a in tr])
        if run['eta']<lr['eta_upper_bound']:
            axs[0].semilogy(steps,np.maximum(vals-opt,1e-16),label=f'eta={run["eta"]:g}',color=color)
            xy=np.array([run['initial']]+[a['after'] for a in tr])
            axs[2].plot(xy[:,1],xy[:,0],label=f'eta={run["eta"]:g}',color=color,alpha=.85)
        else:axs[1].semilogy(steps,vals,label=f'eta={run["eta"]:g}',color=color)
    axs[0].set(xlabel='update',ylabel='MSE - minimum',title='Stable rates approach the minimum');axs[0].legend()
    axs[1].set(xlabel='update',ylabel='MSE',title=f'Constant-step limit: eta < {lr["eta_upper_bound"]:.5f}');axs[1].legend()
    fit=lr['mse_optimum']['theta'];axs[2].scatter(fit[1],fit[0],marker='*',s=100,color='black',label='MSE optimum')
    axs[2].set(xlabel='bias b',ylabel='weight w',title='Parameter paths (same start)');axs[2].legend(fontsize=9)
    save(fig,'02-learning-rates.png')
    b=g['batch_comparison'];fig,axs=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
    for color,(name,run) in zip(COLORS,b['methods'].items()):
        one=[r for r in run['trace'] if r['epoch']==1];xy=np.array([b['initial']]+[r['after'] for r in one])
        axs[0].plot(xy[:,1],xy[:,0],'.-',color=color,label=f'{name}: {len(one)} update'+('s' if len(one)!=1 else ''))
        spent=np.cumsum([len(r['indices']) for r in run['trace']]);ys=[r['full_mse_after'] for r in run['trace']]
        axs[1].semilogy(spent,ys,color=color,label=name,alpha=.85)
    axs[0].set(xlabel='bias b',ylabel='weight w',title=f'One epoch, eta={b["eta"]:g}');axs[0].legend(fontsize=9)
    axs[1].set(xlabel='sample gradients processed',ylabel='full-data MSE',title=f'{b["epochs"]} epochs with saved permutations');axs[1].legend(fontsize=9)
    save(fig,'03-batch-paths.png')
    s=g['fixed_theta_sampling'];n=len(s['all_example_gradients']);cov=np.array(s['population_covariance']);bs=np.arange(1,n+1)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    eg=np.array(s['all_example_gradients']);mean=np.array(s['full_gradient'])
    axs[0].scatter(eg[:,1],eg[:,0],c=np.arange(n),cmap='viridis',s=35)
    axs[0].scatter(mean[1],mean[0],marker='*',color=COLORS[1],s=140,label='full mean')
    axs[0].set(xlabel='gradient of b',ylabel='gradient of w',title='All gradients at one fixed parameter vector');axs[0].legend()
    factors=(n-bs)/(bs*(n-1));axs[1].plot(bs,factors*np.trace(cov),color=COLORS[0])
    for r in s['without_replacement_uniform_subsets']:
        axs[1].scatter(r['batch_size'],np.trace(r['covariance_enumerated']),color=COLORS[1],s=40)
    axs[1].set(xlabel='uniform batch size B (without replacement)',ylabel='trace of gradient covariance',title='Enumeration agrees with finite-population formula')
    save(fig,'04-gradient-sampling.png')

    sy=g['symmetry'];fig,axs=plt.subplots(2,2,figsize=(10.5,7.5),layout='constrained')
    for ax,(name,run) in zip(axs.flat[:3],sy['configs'].items()):
        grad=np.array(run['trace'][0]['grad_W']);idx=np.arange(2)
        ax.bar(idx-.16,grad[0],width=.32,label='hidden unit 1',color=COLORS[0])
        ax.bar(idx+.16,grad[1],width=.32,label='hidden unit 2',color=COLORS[1],alpha=.75)
        ax.set_xticks(idx,['input coordinate 1','input coordinate 2'])
        ax.set(ylabel='first gradient of incoming weight',title=name.replace('_',' '));ax.legend(fontsize=9)
    for color,(name,run) in zip(COLORS,sy['configs'].items()):
        vals=[np.linalg.norm(np.array(run['initial']['W'])[0]-np.array(run['initial']['W'])[1])]
        vals +=[np.linalg.norm(np.array(r['new_W'])[0]-np.array(r['new_W'])[1]) for r in run['trace']]
        axs[1,1].plot(range(len(vals)),vals,'.-',label=name.replace('_',' '),color=color)
    axs[1,1].set(xlabel='update',ylabel='distance between the two hidden weight rows',title='Equivalent hidden units keep their symmetry')
    axs[1,1].legend(fontsize=8)
    save(fig,'05-initialization-symmetry.png')
    init=g['initialization'];row=init['rows'][-1];fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for ax,std,key,title in [(axs[0],row['unscaled_normal_sum_std'],'unscaled_normal_prob_abs_z_gt4','Normal weights with standard deviation 1'),
                             (axs[1],row['scaled_normal_sum_std'],'scaled_normal_prob_abs_z_gt4','Normal weights scaled by fan-in')]:
        zz=np.linspace(-4*std,4*std,801);density=np.exp(-.5*(zz/std)**2)/(np.sqrt(2*np.pi)*std)
        ax.plot(zz,density,color=COLORS[0]);ax.fill_between(zz,density,where=np.abs(zz)>4,color=COLORS[1],alpha=.45)
        ax.axvline(-4,color='#555',lw=.8,ls='--');ax.axvline(4,color='#555',lw=.8,ls='--')
        ax.set(xlabel='preactivation z',ylabel='probability density',title=title)
        ax.text(.5,.95,f'fan-in={row["fan_in"]}, std(z)={std:g}\nP(|z|>4)={row[key]:.6g}',transform=ax.transAxes,ha='center',va='top',fontsize=10,bbox={'facecolor':'white','edgecolor':'none','alpha':1})
    save(fig,'06-fanin-scaling.png')
    e=g['early_stopping'];tr=e['trace'];steps=[r['step'] for r in tr]
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for ax,key,label in [(axs[0],'train_half_sse','training'),(axs[1],'validation_half_sse','validation')]:
        ax.plot(steps,[r[key] for r in tr],color=COLORS[0],label=label)
        selected=e['selected'];last=e['last'];ax.axvline(selected['step'],color=COLORS[2],ls='--',label=f'selected step {selected["step"]}')
        ax.scatter(last['step'],last[key],color=COLORS[1],label=f'last step {last["step"]}')
        ax.set(xlabel='update',ylabel='half squared error',title=f'{label.capitalize()} target = {e[label+"_target"]:g}');ax.legend(fontsize=9)
    save(fig,'07-early-stopping.png')
    noisy=g['local_minimum_noise'];theta=[0.]+[r['after'] for r in noisy['noisy_steps']]
    later=[theta[-1]]+[r['after'] for r in noisy['subsequent_full_gradient_steps']]
    lo=min(-.4,*theta,*later);hi=max(3.5,*theta,*later);zz=np.linspace(lo,hi,600)
    fig,ax=plt.subplots(figsize=(9.5,4.4),layout='constrained');ax.plot(zz,shallow_cost(zz),color='#444',label='mean objective (constant 10 removed)')
    ax.plot(theta,shallow_cost(np.array(theta)),'o-',color=COLORS[1],label='two specified single-example updates',lw=2)
    ax.plot(later,shallow_cost(np.array(later)),'.-',color=COLORS[0],label='then full-gradient updates')
    for a,b in zip(theta[:-1],theta[1:]):
        ax.annotate('',xy=(b,float(shallow_cost(b))),xytext=(a,float(shallow_cost(a))),arrowprops={'arrowstyle':'->','color':COLORS[1],'lw':1.5})
    for r in noisy['stationary_points']:
        ax.scatter(r['theta'],r['C'],s=65,edgecolor='black',facecolor='white',zorder=5)
    ax.set(xlabel='parameter theta',ylabel='C(theta)',title=f'Two specified single-example draws (eta={noisy["eta"]:g})')
    ax.legend(fontsize=9)
    save(fig,'08-noisy-gradient-example.png')
    ref=g['reference_calculations'];a=ref['sigmoid_output'];zz=np.linspace(min(-8,a['z']-2),max(8,a['z']+2),500);aa=np.exp(-np.logaddexp(0.0,-zz));yy=a['target']
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    axs[0].plot(zz,(aa-yy)*aa*(1-aa),label='half squared error',color=COLORS[0])
    axs[0].plot(zz,aa-yy,label='binary cross-entropy',color=COLORS[1])
    axs[0].axvline(a['z'],ls='--',color='#555',lw=.8);axs[0].set(xlabel='output preactivation z',ylabel='derivative with respect to z',title=f'Sigmoid output, target={yy:g}');axs[0].legend()
    m=ref['momentum'];tr=m['trace'];ww=[m['initial_weight']]+[r['w_after'] for r in tr];plain=[m['initial_weight']*(1-m['eta'])**t for t in range(len(ww))]
    axs[1].plot(range(len(ww)),ww,'o-',label=f'momentum mu={m["mu"]:g}',color=COLORS[1])
    axs[1].plot(range(len(plain)),plain,'o-',label='gradient descent',color=COLORS[0])
    axs[1].set(xlabel='update',ylabel='w',title=f'Quadratic objective, eta={m["eta"]:g}');axs[1].legend()
    save(fig,'09-reference-calculations.png')
    return paths

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    r=json.loads((root/'results.json').read_text('utf-8'))
    print(json.dumps(make_figures(r,root/'figures'),ensure_ascii=False))
