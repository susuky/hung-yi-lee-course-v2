"""Readable tables and computed figures for the MRF/Gibbs teaching Notebooks."""
from pathlib import Path
import csv,json,itertools,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Rectangle
from IPython.display import display,Markdown,HTML
BLUE='#276FBF';GREEN='#18866B';ORANGE='#D87813';RED='#B74849';GRAY='#718096'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'figure.dpi':150,'savefig.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [plain(x) for x in v]
    return v
def scalar_rows(value,path=''):
    if isinstance(value,dict):
        for k,v in value.items():yield from scalar_rows(v,(path+'.'+str(k)).lstrip('.'))
    elif isinstance(value,(list,tuple,np.ndarray)):
        for i,v in enumerate(value):yield from scalar_rows(v,f'{path}[{i}]')
    else:yield {'path':path,'value':plain(value),'type':type(plain(value)).__name__}
def export_all(R,out):
    out=Path(out);folder=out/'csv';folder.mkdir(parents=True,exist_ok=True);manifest=[]
    for key,g in R['groups'].items():
        frame=pd.DataFrame(scalar_rows(g));p=folder/(key+'.csv');frame.to_csv(p,index=False,encoding='utf-8-sig')
        manifest.append({'file':p.name,'rows':len(frame),'group':key})
    (out/'csv-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return manifest
def show_table(frame):
    display(HTML(frame.to_html(index=True,escape=True,float_format=lambda x:f'{x:.12g}',max_rows=None,max_cols=None)))
def show_tree(value,title=''):
    if title:display(Markdown('#### '+title))
    if isinstance(value,dict):
        small={k:v for k,v in value.items() if not isinstance(v,(dict,list,tuple,np.ndarray))}
        if small:show_table(pd.DataFrame({'field':list(small),'value':list(small.values())}))
        for k,v in value.items():
            if k not in small:show_tree(v,k)
    elif isinstance(value,(list,tuple,np.ndarray)):
        value=plain(value)
        if not value:display(Markdown('（空集合）'));return
        if all(isinstance(v,dict) for v in value):
            show_table(pd.DataFrame([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in value]))
        else:
            try:a=np.asarray(value)
            except ValueError:a=np.asarray([json.dumps(v,ensure_ascii=False) for v in value])
            if a.ndim==1:show_table(pd.DataFrame({'value':a}))
            elif a.ndim==2:show_table(pd.DataFrame(a))
            else:
                indexes=list(np.ndindex(a.shape[:-1]));frame=pd.DataFrame(a.reshape(-1,a.shape[-1]));frame.insert(0,'array_indices',list(map(str,indexes)));show_table(frame)
    else:display(Markdown(str(value)))
def show_group(R,key):
    g=R['groups'][key]
    show_tree(g['inputs'],'這組輸入')
    show_tree(g['outputs'],'本次計算')
def spinlabel(y):return ''.join('+' if z==1 else '-' for z in y)
def figures(R,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);G=R['groups'];manifest=[]
    def g(key):return G[key]['outputs']
    def save(fig,name,title,keys):
        fig.savefig(out/name,bbox_inches='tight',facecolor='white');plt.close(fig)
        from PIL import Image
        with Image.open(out/name) as im:w,h=im.size
        manifest.append({'filename':name,'title':title,'groups':keys,'width':w,'height':h,'path':str(out/name)})
    q=g('01_sequence_phi');fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    axs[0].bar(range(6),np.array(q['unary_sums']).ravel(),color=BLUE);axs[0].set(xticks=range(6),xticklabels=['A1','A2','B1','B2','C1','C2'],ylabel='Sum of input features',title='Six unary coordinates')
    im=axs[1].imshow(q['transition_counts'],cmap='Blues',vmin=0);axs[1].set(xticks=range(3),yticks=range(3),xticklabels=list('ABC'),yticklabels=list('ABC'),xlabel='Current label',ylabel='Previous label',title='Nine transition coordinates')
    for i,j in itertools.product(range(3),repeat=2):axs[1].text(j,i,str(q['transition_counts'][i][j]),ha='center',va='center',color='white' if q['transition_counts'][i][j] else '#172B4D')
    save(fig,'01-sequence-features.png','四個位置怎麼累成十五維特徵',['01_sequence_phi'])
    q=g('05_maximal_cliques');nodes=G['05_maximal_cliques']['inputs']['nodes'];edges=G['05_maximal_cliques']['inputs']['edges']
    xy={'A':(.08,1),'B':(.5,1),'C':(.92,1),'D':(.5,.55),'E':(.92,.55),'F':(.72,.1),'G':(1.12,.1)}
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for a,b in edges:axs[0].plot([xy[a][0],xy[b][0]],[xy[a][1],xy[b][1]],color=GRAY,lw=2)
    for name,(xx,yy) in xy.items():axs[0].scatter(xx,yy,s=800,color=BLUE,zorder=3);axs[0].text(xx,yy,name,color='white',ha='center',va='center',zorder=4)
    axs[0].set(xlim=(-.08,1.3),ylim=(-.08,1.18),aspect='equal',title='Original seven-node graph');axs[0].axis('off')
    cl=q['maximal'];mat=np.array([[int(n in z) for n in nodes] for z in cl]);axs[1].imshow(mat,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    axs[1].set(xticks=range(7),xticklabels=nodes,yticks=range(len(cl)),yticklabels=[''.join(z) for z in cl],title='All maximal cliques',xlabel='Node')
    for i,z in enumerate(cl):
        for j,n in enumerate(nodes):
            if n in z:axs[1].text(j,i,'1',color='white',ha='center',va='center')
    save(fig,'02-maximal-cliques.png','AB、AD、BC、CDE、EFG 都已無法再加點',['05_maximal_cliques'])
    q=g('07_one_hot_tables');p=g('08_perceptron_update');fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axs[0].imshow(q['selected_features'],cmap='Blues',vmin=0,vmax=1,aspect='auto');axs[0].set(xticks=range(12),xticklabels=[f'a{i}' for i in range(8)]+[f'b{i}' for i in range(4)],yticks=range(4),yticklabels=[spinlabel(s) for s in q['y_states']],xlabel='Lookup-table weight index',ylabel='Candidate y',title='Two active coordinates per candidate')
    xx=np.arange(4);axs[1].bar(xx-.18,p['scores_before'],width=.36,label='Before',color=BLUE);axs[1].bar(xx+.18,p['scores_after'],width=.36,label='After update',color=GREEN);axs[1].set(xticks=xx,xticklabels=[spinlabel(s) for s in q['y_states']],ylabel='F(x,y)',title='One perceptron update');axs[1].axhline(0,color=GRAY,lw=.7);axs[1].legend()
    save(fig,'03-onehot-perceptron.png','查表特徵與一次 perceptron 更新',['07_one_hot_tables','08_perceptron_update'])
    q=g('09_structural_svm_qp');fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained');xx=np.arange(len(q['alpha']))
    axs[0].bar(xx,q['alpha'],color=BLUE);axs[0].set(xlabel='Constraint index (example, candidate)',ylabel='Dual multiplier',title='Twelve constraints and learned multipliers',xticks=xx)
    axs[1].bar(xx,q['margin_residuals'],color=GREEN);axs[1].set(xlabel='Constraint index',ylabel='Margin residual',title='A w + slack - loss',xticks=xx);axs[1].axhline(0,color=GRAY,lw=.8)
    save(fig,'04-ssvm-constraints.png','十二條限制、對偶乘子與剩餘 margin',['09_structural_svm_qp'])
    q=g('10_joint_conditional');fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,key,title in zip(axs,['joint','conditional_direct'],['Joint P(x,y)','Conditional P(y | x)']):
        a=np.array(q[key]);im=ax.imshow(a,cmap='Blues',vmin=0,vmax=1)
        for i,j in itertools.product(range(4),repeat=2):ax.text(j,i,f'{a[i,j]:.4f}',ha='center',va='center',color='white' if a[i,j]>.55 else '#172B4D')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=['--','-+','+-','++'],yticklabels=['--','-+','+-','++'],xlabel='y',ylabel='x',title=title)
    save(fig,'05-joint-conditional.png','固定觀測 x 後，沿著同一列重新正規化',['10_joint_conditional'])
    q=g('11_onehot_nll_gradient');s=g('27_spin_nll_gradient');p=g('28_pseudolikelihood_gradient');fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    axs[0].bar(range(12),q['gradient'],color=BLUE);axs[0].set(xticks=range(12),xlabel='Parameter index',ylabel='Gradient',title='Regularized one-hot mean NLL');axs[0].axhline(0,color=GRAY,lw=.7)
    xx=np.arange(2);axs[1].bar(xx-.18,s['gradient'],.36,color=BLUE,label='Mean NLL + L2');axs[1].bar(xx+.18,p['gradient'],.36,color=ORANGE,label='Mean node PL');axs[1].set(xticks=xx,xticklabels=['a','b'],ylabel='Gradient',title='Two different objectives / normalizations');axs[1].axhline(0,color=GRAY,lw=.7);axs[1].legend()
    save(fig,'06-objective-gradients.png','期望特徵減去正解特徵，得到學習方向',['11_onehot_nll_gradient','27_spin_nll_gradient','28_pseudolikelihood_gradient'])
    q=g('12_four_pixel_distribution');S=np.array(q['states']);pi=np.array(q['probabilities']);fig,axs=plt.subplots(2,1,figsize=(11,6),height_ratios=[2.2,1],layout='constrained')
    colors=[GREEN if i==q['named_indices']['A'] else ORANGE if i==q['named_indices']['B'] else RED if i==q['named_indices']['C'] else BLUE for i in range(16)]
    axs[0].bar(range(16),pi,color=colors);axs[0].set(xticks=range(16),xlabel='State index in (-1,+1) lexicographic order',ylabel='Exact P(y | x)',title='All sixteen states: a = 0.1, b = 0.5')
    for i,v in enumerate(pi):axs[0].text(i,v+.004,f'{v:.4f}',ha='center',fontsize=8,rotation=60)
    axs[0].set_ylim(0,max(pi)*1.3)
    grid=np.array(G['12_four_pixel_distribution']['inputs']['physical_grid_top_to_bottom']);mosaic=np.concatenate([np.pad(S[i][grid].astype(float),((0,0),(0,1)),constant_values=np.nan) for i in range(16)],axis=1)
    axs[1].imshow(mosaic,cmap='gray',vmin=-1,vmax=1,aspect='equal');axs[1].set(xticks=np.arange(16)*3+.5,xticklabels=range(16),yticks=[],title='Physical pixel layout: top y3,y4; bottom y1,y2')
    for i in range(16):
        left=3*i-.5
        axs[1].add_patch(Rectangle((left,-.5),2,2,fill=False,edgecolor=GRAY,lw=.8))
        axs[1].plot([left+1,left+1],[-.5,1.5],color=GRAY,lw=.45)
        axs[1].plot([left,left+2],[.5,.5],color=GRAY,lw=.45)
    save(fig,'07-four-pixel-distribution.png','原課四像素的全部十六種狀態與機率',['12_four_pixel_distribution'])
    q=g('14_first_gibbs_sweep');rows=q['trace'];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    xx=np.arange(len(rows));axs[0].bar(xx,[r['probabilities'][1] for r in rows],color=BLUE,label='P(+1)');axs[0].scatter(xx,[r['uniform'] for r in rows],color=RED,s=65,zorder=3,label='Explicit U')
    axs[0].set(xticks=xx,xticklabels=[f"y{r['coordinate']+1}" for r in rows],ylim=(0,1),ylabel='Probability / uniform draw',title='Choose +1 exactly when U < P(+1)');axs[0].legend()
    arr=np.array([q['initial']]+[r['after'] for r in rows]);axs[1].imshow(arr,cmap='gray',vmin=-1,vmax=1,aspect='auto');axs[1].set(xticks=range(4),xticklabels=['y1','y2','y3','y4'],yticks=range(5),yticklabels=['Initial']+[f"After y{r['coordinate']+1}" for r in rows],title='Each update uses the latest state')
    for i,j in itertools.product(range(5),range(4)):axs[1].text(j,i,str(arr[i,j]),ha='center',va='center',color='white' if arr[i,j]<0 else '#172B4D')
    save(fig,'08-first-gibbs-sweep.png','第一輪逐點更新：機率、抽樣數與最新狀態',['14_first_gibbs_sweep'])

    q=g('16_classroom_frequencies');N=G['16_classroom_frequencies']['inputs']['N'];fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,(key,title) in zip(axs,[('initial_observation','Start: observed x'),('initial_negative','Start: all -1'),('initial_positive','Start: all +1')]):
        table=np.array(q['tables'][key]['frequencies'])
        for j,(name,color) in enumerate(zip(['A','B','C'],[GREEN,ORANGE,RED])):
            ax.plot(N,table[:,j],marker='o',color=color,label=name);ax.axhline(q['exact_named_probabilities'][j],color=color,ls='--',lw=1)
        ax.set(xscale='log',xlabel='Recorded number of sweeps',ylabel='Recorded frequency',title=title,ylim=(-.015,.47));ax.legend()
    save(fig,'09-classroom-frequencies.png','原課三種起點的抽樣表與精確機率',['16_classroom_frequencies'])
    q=g('17_exact_gibbs_kernels');fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    vmax=max(np.max(q[key]) for key in ['systematic','random_scan','reverse'])
    for ax,key,title in zip(axs,['systematic','random_scan','reverse'],['One full sweep: y1 to y4','One random-site update','One full sweep: y4 to y1']):
        im=ax.imshow(q[key],cmap='Blues',vmin=0,vmax=vmax);ax.set(xlabel='Next state index',ylabel='Current state index',title=title,xticks=[0,5,10,15],yticks=[0,5,10,15])
    fig.colorbar(im,ax=axs,shrink=.7,label='Transition probability')
    save(fig,'10-transition-kernels.png','依序更新、隨機挑點與反向更新的轉移機率',['17_exact_gibbs_kernels'])
    q=g('18_arbitrary_start_distributions');fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for label,color in [('observation',BLUE),('A',GREEN),('B',ORANGE)]:
        rows=[r for r in q['rows'] if r['initial_name']==label];axs[0].plot([r['sweeps'] for r in rows],[r['total_variation'] for r in rows],marker='o',color=color,label=label)
    axs[0].set(xscale='symlog',yscale='linear',ylim=(0,1),yticks=np.linspace(0,1,6),xlabel='Full sweeps',ylabel='Exact total variation distance',title='Propagating the complete 16-state distribution');axs[0].legend()
    qq=g('19_correlations_and_finite_mean_variance');axs[1].plot(range(len(qq['lag_correlations'])),qq['lag_correlations'],color=BLUE);axs[1].set(xlabel='Lag in full sweeps',ylabel='Correlation of indicator[y = A]',title='Stationary chain: neighbouring samples correlate');axs[1].axhline(0,color=GRAY,lw=.7)
    save(fig,'11-mixing-and-correlation.png','任意起點的分布如何靠近目標；樣本之間還有多少相關',['18_arbitrary_start_distributions','19_correlations_and_finite_mean_variance'])
    q=g('20_stale_parallel_counterexample');pi=np.array(g('12_four_pixel_distribution')['probabilities']);fig,ax=plt.subplots(figsize=(11,4),layout='constrained');xx=np.arange(16)
    ax.bar(xx-.2,pi,.4,color=GREEN,label='Intended target');ax.bar(xx+.2,q['stationary_parallel'],.4,color=RED,label='Stale-parallel stationary distribution');ax.set(xticks=xx,xlabel='State index',ylabel='Probability',title='Drawing every coordinate from the same old state changes the target');ax.legend()
    save(fig,'12-stale-parallel-distribution.png','同時沿用舊值更新，最後會抽到什麼分布',['20_stale_parallel_counterexample'])
    q=g('22_tempered_distributions');rows=q['rows'];fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for j,(name,color) in enumerate(zip(['A','B','C'],[GREEN,ORANGE,RED])):axs[0].plot([r['beta'] for r in rows],[r['named_probabilities'][j] for r in rows],marker='o',color=color,label=name)
    axs[0].set(xscale='log',xlabel='Inverse temperature beta = 1/T',ylabel='Tempered probability',title='P_beta(y) is proportional to exp(beta F(y))');axs[0].legend()
    axs[1].plot([r['beta'] for r in rows],[r['entropy'] for r in rows],marker='o',color=BLUE);axs[1].set(xscale='log',xlabel='Inverse temperature beta',ylabel='Entropy (natural-log units)',title='Increasing beta concentrates probability')
    save(fig,'13-tempered-targets.png','放大分數後，每個溫度各有自己的目標分布',['22_tempered_distributions'])
    q=g('23_mode_escape');fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained');betas=G['23_mode_escape']['inputs']['beta'];xx=np.arange(len(betas))
    for offset,label,color in [(-.18,'A',GREEN),(.18,'B',ORANGE)]:
        vals=[r['mean_sweeps_until_leaving'] for r in q['rows'] if r['initial_name']==label];axs[0].bar(xx+offset,vals,.36,label='Start '+label,color=color)
    axs[0].set(yscale='log',xticks=xx,xticklabels=betas,xlabel='Inverse temperature beta',ylabel='Mean sweeps to first different end state',title='A concentrated target can be slow to leave');axs[0].legend()
    b=g('40_block_gibbs_four_pixel');vals=[b['single_site_sweep_A_to_B'],b['A_to_B_probability']];axs[1].bar(['Single-site sweep','Two block updates'],vals,color=[BLUE,GREEN])
    for i,v in enumerate(vals):axs[1].text(i,v*1.06,f'{v:.6g}',ha='center')
    axs[1].set(ylabel='P(next state = B | current = A)',title='Grouping variables changes one-sweep movement',ylim=(0,max(vals)*1.3))
    save(fig,'14-escape-and-blocks.png','離開局部模式的等待時間，以及區塊更新的跳轉機率',['23_mode_escape','40_block_gibbs_four_pixel'])
    q=g('25_burn_in_means');fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for label,color in [('A',GREEN),('B',ORANGE)]:
        rows=[r for r in q['rows'] if r['initial']==label];axs[0].plot([r['burn'] for r in rows],[r['expected_A_fraction'] for r in rows],marker='o',color=color,label='Start '+label)
    aidx=g('12_four_pixel_distribution')['named_indices']['A'];truth=g('12_four_pixel_distribution')['probabilities'][aidx];axs[0].axhline(truth,color=GRAY,ls='--',label='Target P(A)');axs[0].set(xlabel='Discarded full sweeps',ylabel='Expected retained frequency of A',title=f"Mean of next {G['25_burn_in_means']['inputs']['retained']} sweeps");axs[0].legend()
    q=g('19_correlations_and_finite_mean_variance')
    for N,color in zip(G['19_correlations_and_finite_mean_variance']['inputs']['N'],[BLUE,GREEN,ORANGE,RED]):
        rows=[r for r in q['finite_means'] if r['N']==N];axs[1].plot([r['stride'] for r in rows],[r['equivalent_iid_count'] for r in rows],marker='o',label=f'N={N} retained',color=color)
    axs[1].set(xlabel='Sweeps between retained states',ylabel='Equivalent iid count for indicator A',title='Same retained count; more sweeps as stride grows');axs[1].legend()
    save(fig,'15-burn-in-and-finite-variance.png','保留樣本的期望偏差與有限樣本變異數',['25_burn_in_means','19_correlations_and_finite_mean_variance'])
    q=g('26_annealing_exact_evolution');fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for r,ax in zip(q['rows'],axs):
        steps=r['steps'];ax.plot([s['sweep'] for s in steps],[s['probability_A'] for s in steps],color=GREEN,label='Annealing P(A)')
        ax.axhline(r['fixed_beta1_at_same_steps'][aidx],color=BLUE,ls='--',label='Fixed beta=1 final')
        ax.axhline(r['fixed_beta10_at_same_steps'][aidx],color=ORANGE,ls=':',label='Fixed beta=10 final')
        ay=ax.twinx();ay.step([s['sweep'] for s in steps],[s['beta'] for s in steps],where='post',color=GRAY,alpha=.5);ay.set_ylabel('Scheduled beta',color=GRAY)
        ax.set(xlabel='Full sweep',ylabel='Exact probability of A',title='Initial state '+r['initial'],ylim=(0,1));ax.legend(loc='upper left',fontsize=8)
    save(fig,'16-annealing-evolution.png','整個分布沿著退火時程怎麼走',['26_annealing_exact_evolution'])
    q=g('29_nonlocal_ner_distribution');inp=G['29_nonlocal_ner_distribution']['inputs'];fig,axs=plt.subplots(1,2,figsize=(12,4.2),layout='constrained');xx=np.arange(len(inp['tokens']))
    axs[0].bar(xx-.18,q['local_marginal_entity'],.36,color=BLUE,label='Local factors');axs[0].bar(xx+.18,q['marginal_entity'],.36,color=GREEN,label='With repeated-name link')
    axs[0].set(xticks=xx,xticklabels=[f'{i}: {s}' for i,s in enumerate(inp['tokens'])],ylabel='P(label = PER)',ylim=(0,1),title='Evidence can travel to the second Jordan');axs[0].tick_params(axis='x',rotation=30);axs[0].legend()
    S=np.array(q['labels']);top=np.argsort(np.array(q['probabilities']))[::-1][:8]
    axs[1].barh(range(len(top)),[q['probabilities'][i] for i in top],color=GREEN);axs[1].set(yticks=range(len(top)),yticklabels=[''.join(map(str,S[i])) for i in top],xlabel='Exact probability',title='Eight most probable of 64 sequences');axs[1].invert_yaxis()
    save(fig,'17-nonlocal-ner.png','同名連結如何改變第二個 Jordan 的判斷',['29_nonlocal_ner_distribution'])
    q=g('32_gaussian_gibbs');fig,axs=plt.subplots(1,len(q['rows']),figsize=(10,4.8),squeeze=False,layout='constrained');grid=np.linspace(-3,3,180);xx,yy=np.meshgrid(grid,grid)
    for ax,r in zip(axs[0],q['rows']):
        rho=r['rho'];dens=np.exp(-(xx*xx-2*rho*xx*yy+yy*yy)/(2*(1-rho*rho)));ax.contour(xx,yy,dens,levels=[.1,.3,.6],colors=[GRAY],alpha=.6)
        pts=[r['trace'][0]['before']]
        for step in r['trace']:pts.extend([[step['after'][0],step['before'][1]],step['after']])
        pts=np.array(pts);ax.plot(pts[:,0],pts[:,1],'-o',ms=3,color=BLUE);ax.scatter(*pts[0],color=RED,s=60,zorder=3,label='Initial')
        ax.set(xlim=(-3,3),ylim=(-3,3),aspect='equal',xlabel='X',ylabel='Y',title=f"rho={rho:g}; conditional SD={r['conditional_sd'] if 'conditional_sd' in r else math.sqrt(r['conditional_variance']):.4g}");ax.legend()
    save(fig,'18-gaussian-gibbs.png','相關越強，逐座標移動越容易沿窄谷慢走',['32_gaussian_gibbs'])
    q=g('35_map_versus_marginal');inp=G['35_map_versus_marginal']['inputs'];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained');xx=np.arange(8)
    axs[0].bar(xx,inp['probabilities'],color=BLUE);axs[0].set(xticks=xx,xticklabels=[''.join(map(str,s)) for s in inp['states']],ylabel='Joint probability',title='One jointly most probable state')
    axs[1].bar(['Joint MAP','Marginal decisions'],[q['expected_hamming_joint_map'],q['expected_hamming_marginal']],color=[BLUE,GREEN]);axs[1].set(ylabel='Expected number of wrong coordinates',title='Per-coordinate decisions minimize Hamming loss')
    save(fig,'19-map-and-marginals.png','最可能整組答案與逐格最小錯誤數',['35_map_versus_marginal'])
    q=g('36_nine_pixel_exact');inp=G['36_nine_pixel_exact']['inputs'];fig,axs=plt.subplots(1,3,figsize=(9,3.4),layout='constrained')
    for ax,arr,title in zip(axs,[np.array(inp['x']).reshape(3,3),np.array(q['map_state']).reshape(3,3),(np.array(q['mean_spins']).reshape(3,3)+1)/2],['Observed x','Exact joint MAP','Exact P(y_i = +1)']):
        prob=title.startswith('Exact P');ax.imshow(arr,cmap='gray' if not prob else 'Blues',vmin=0 if prob else -1,vmax=1);ax.set(xticks=[],yticks=[],title=title)
        for i,j in itertools.product(range(3),repeat=2):ax.text(j,i,f'{arr[i,j]:.3f}' if prob else str(int(arr[i,j])),ha='center',va='center',color=('white' if arr[i,j]>.55 else '#172B4D') if prob else ('white' if arr[i,j]<0 else '#172B4D'))
    save(fig,'20-nine-pixel-exact.png','九像素全列舉：觀測、MAP 與逐像素邊際',['36_nine_pixel_exact'])
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return manifest
