"""Plots from actual HW12 results; every annotation reads the supplied result."""
from pathlib import Path
import json,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
font=Path('C:/Windows/Fonts/msjh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'white','axes.titlepad':12})
COLORS={'immediate':'#3476A9','return':'#D9822B','baseline':'#328878'}
NAMES={'immediate':'即時獎勵','return':'折扣回報','baseline':'MC baseline'}

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.png')
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white');plt.close(fig)
    return path.as_posix()

def network(result,folder):
    rows=result['architecture']['paths'];fig,ax=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    keys=['original','with_fc2'];labels=['原始 double tanh','接回 fc2']
    for i,k in enumerate(keys):
        row=rows[k];ax[0].barh(i,row['registered_parameters'],color='#DCE2E8',height=.55)
        ax[0].barh(i,row['active_parameters'],color=['#3476A9','#D9822B'][i],height=.55)
        ax[0].text(row['registered_parameters']+8,i,
                   f"{row['active_parameters']} / {row['registered_parameters']}",va='center')
    ax[0].set(yticks=[0,1],yticklabels=labels,xlabel='有梯度的參數 / 已登記的參數',xlim=(0,max(r['registered_parameters'] for r in rows.values())*1.3))
    ax[0].invert_yaxis();ax[0].set_title('forward 決定哪些參數收到梯度')
    pars=list(rows['original']['gradient_norms']);x=np.arange(len(pars));width=.34
    for i,k in enumerate(keys):
        values=[rows[k]['gradient_norms'][p] for p in pars]
        ax[1].bar(x+(i-.5)*width,[v or 0 for v in values],width,label=labels[i],color=['#3476A9','#D9822B'][i])
        for j,v in enumerate(values):
            if v is None:ax[1].text(x[j]+(i-.5)*width,.015,'None',rotation=90,ha='center',va='bottom',fontsize=9)
    ax[1].set(xticks=x,xticklabels=[p.replace('.weight',' W').replace('.bias',' b') for p in pars],ylabel='固定兩筆資料的一步梯度 L2 norm')
    ax[1].tick_params(axis='x',rotation=25);ax[1].legend(fontsize=9);ax[1].set_title('改變 fc2 後，梯度路徑也跟著改變')
    return save(fig,folder,'01-network-paths')

def source_record(result,folder):
    s=result['source_saved'];fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    ax[0].plot(np.arange(1,len(s['batch_steps'])+1),s['batch_steps'],color='#3476A9')
    ax[0].set(title=f"原 Notebook：{s['training_steps']:,} 個訓練步",xlabel='更新批次',ylabel='五局合計的 step 數')
    ax[1].bar(np.arange(1,6),s['action_lengths'],color='#328878')
    for i,n in enumerate(s['action_lengths'],1):ax[1].text(i,n+3,str(n),ha='center')
    ax[1].set(title=f"保存的五局：{sum(s['action_lengths'])} 個動作",xlabel='測試局',ylabel='動作數',xticks=np.arange(1,6))
    ax[1].set_ylim(0,max(s['action_lengths'])*1.18)
    ax[2].bar(np.arange(4),s['action_counts'],color='#D9822B')
    for i,n in enumerate(s['action_counts']):ax[2].text(i,n+4,str(n),ha='center')
    ax[2].set(title='原始 action list 的動作分布',xlabel='動作編號',ylabel='次數',xticks=np.arange(4))
    ax[2].set_ylim(0,max(s['action_counts'])*1.18)
    return save(fig,folder,'02-source-record')

def training_curves(result,folder):
    modes=list(result['training']);fig,axes=plt.subplots(len(modes),1,figsize=(10,8.2),sharex=True,sharey=True,layout='constrained')
    for ax,mode in zip(np.atleast_1d(axes),modes):
        row=result['training'][mode];t=row['trace'];x=np.arange(1,len(t)+1);y=np.array([r['mean_return'] for r in t])
        window=min(5,len(t));smooth=np.convolve(y,np.ones(window)/window,mode='valid')
        ax.plot(x,y,color=COLORS[mode],alpha=.33,lw=1,label=f"每批 {row['configuration']['episodes_per_batch']} 局平均")
        ax.plot(x[window-1:],smooth,color=COLORS[mode],lw=2,label=f'{window} 批移動平均')
        ax.axhline(0,color='#66707A',lw=.7,ls='--')
        ax.set_title(f"{NAMES[mode]}｜{row['training_episodes']} 局、{row['training_steps']:,} 步",loc='left')
        ax.set_ylabel('整局 reward 總和');ax.legend(loc='lower right',ncol=2,fontsize=9)
    axes[-1].set_xlabel('參數更新次數')
    return save(fig,folder,'03-training-curves')

def weight_and_critic(result,folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained');width=.25
    modes=list(result['training']);n=min(len(result['training'][m]['first_batch']['normalized_weight_first10']) for m in modes)
    x=np.arange(1,n+1)
    for i,mode in enumerate(modes):
        values=result['training'][mode]['first_batch']['normalized_weight_first10'][:n]
        ax[0].bar(x+(i-1)*width,values,width,color=COLORS[mode],label=NAMES[mode])
    ax[0].axhline(0,color='#66707A',lw=.8);ax[0].set(xticks=x,xlabel='第一批的前幾個動作',ylabel='標準化後乘上 log π 的權重',title='同一批經驗，三種更新權重')
    ax[0].legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
    trace=result['training']['baseline']['trace']
    ax[1].plot([r['batch'] for r in trace],[r['critic_mse'] for r in trace],color=COLORS['baseline'])
    ax[1].set(title='每一批更新前的 critic MSE',xlabel='參數更新次數',ylabel='對當批折扣回報的平均平方誤差')
    return save(fig,folder,'04-weights-and-critic')

def evaluation(result,folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');width=.25
    modes=list(result['training']);x=np.arange(1,6)
    for i,mode in enumerate(modes):
        r=result['training'][mode];pos=x+(i-1)*width
        ax[0].bar(pos,r['test_returns'],width,color=COLORS[mode],
                  label=f"{NAMES[mode]}：均分 {r['test_mean']:.2f}")
        ax[1].bar(pos,r['test_lengths'],width,color=COLORS[mode],label=NAMES[mode])
        for j,tr in enumerate(r['test_trajectories']):
            if tr['truncated']:
                ax[0].annotate('T',(pos[j],r['test_returns'][j]),xytext=(0,5),textcoords='offset points',ha='center',fontweight='bold')
                ax[1].annotate('T',(pos[j],r['test_lengths'][j]),xytext=(0,5),textcoords='offset points',ha='center',fontweight='bold')
    ax[0].axhline(0,color='#66707A',lw=.8);ax[0].set(title='最後一份模型：五局逐局成績',xticks=x,xlabel='測試局',ylabel='整局 reward 總和')
    ax[0].legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=1)
    ax[1].set(title='每局走了幾步？T 是時間上限',xticks=x,xlabel='測試局',ylabel='step 數')
    ax[1].set_ylim(0,max(max(result['training'][m]['test_lengths']) for m in modes)*1.15)
    return save(fig,folder,'05-five-test-episodes')

def contracts(data,folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    rows=data['original_server'];labels=['完整第一局','第一局少一個','第一局多一個']
    pos=np.arange(len(rows));counts=[r['input_lengths'][0] for r in rows]
    steps=[r['recorded_episodes'][0]['steps'] for r in rows]
    ax[0].barh(pos-.16,counts,.30,label='檔案裡的動作數',color='#3476A9')
    ax[0].barh(pos+.16,steps,.30,label='原 cell 49 實際執行',color='#D9822B')
    left=min(steps)-2;right=max(counts)+2
    for i,r in enumerate(rows):
        done=r['recorded_episodes'][0]['done_at']
        label='沒有 done' if done is None else f'done 在第 {done} 步'
        ax[0].text(right+.3,i,label,va='center',fontsize=10)
    ax[0].set(yticks=pos,yticklabels=labels,xlim=(left,right+7),xlabel='第一局動作數（局部刻度）',title='原 Server 格三種檔案都會跑完')
    ax[0].invert_yaxis();ax[0].legend(loc='lower right',fontsize=9)
    diff=data['environment_history']['difference_by_episode']
    ax[1].bar(np.arange(1,6),diff,color='#328878')
    for i,v in enumerate(diff,1):ax[1].text(i,v+(max(diff) or 1)*.035,f'{v:.6f}',ha='center',fontsize=9)
    ax[1].set(xticks=np.arange(1,6),xlabel='測試局',ylabel='暖身一步後 reseed - 全新環境',title='同一 seed、同一動作：環境使用歷程的影響')
    ax[1].set_ylim(min(0,min(diff))-.05,max(diff)*1.25+.05)
    return save(fig,folder,'06-server-and-history')

def ptx(result,folder):
    rows=result['pretraining']['rows'];x=np.arange(len(rows));fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');width=.21
    for i,(key,label,color) in enumerate([('reward_gradient','reward 梯度','#3476A9'),('kl_penalty_gradient','KL 懲罰梯度','#9467A7'),('pretrain_gradient','預訓練梯度','#D9822B')]):
        ax[0].bar(x+(i-1)*width,[r[key] for r in rows],width,label=label,color=color)
    ax[0].scatter(x,[r['joint_gradient'] for r in rows],marker='D',s=28,color='#25323D',label='加總',zorder=4)
    ax[0].axhline(0,color='#66707A',lw=.8);ax[0].set(xticks=x,xticklabels=[f"λ={r['pretraining_weight']:g}" for r in rows],ylabel='對同一個 logit z 的導數',title='三條梯度進入同一個參數')
    ax[0].legend(fontsize=9)
    before=result['pretraining']['configuration']['answer_probability']
    values=[r['one_step_p_a'] for r in rows]
    ax[1].bar(x,values,color='#328878');ax[1].axhline(before,color='#66707A',ls='--',label=f'更新前 p(A)={before:g}')
    for i,v in enumerate(values):ax[1].text(i,v+.001,f'{v:.6f}',ha='center')
    ax[1].set(xticks=x,xticklabels=[f"λ={r['pretraining_weight']:g}" for r in rows],ylabel='p(A)',title='對完整期望目標做一次梯度上升，步長 0.1')
    ax[1].set_ylim(min(values+[before])-.02,max(values+[before])+.02);ax[1].legend(fontsize=9)
    return save(fig,folder,'07-ptx-gradients')

def benchmarks(result,folder):
    table=result['pretraining']['benchmarks_175B_source_table14_page56']
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(name,row) in zip(axes.flat,table.items()):
        factor=100 if 'accuracy' in name else 1
        values=[v*factor for v in row.values()]
        ax.bar(range(3),values,color=['#7D8D99','#3476A9','#328878'])
        for i,v in enumerate(values):ax.text(i,v+1,f'{v:.2f}',ha='center')
        ax.set(xticks=range(3),xticklabels=list(row),title=name.replace('accuracy','accuracy (%)'),
               ylabel='accuracy (%)' if factor==100 else 'F1',ylim=(0,max(values)*1.2))
    fig.suptitle('InstructGPT v1 Table 14｜175B 模型、各列原始評估條件',fontsize=14)
    return save(fig,folder,'08-instructgpt-table14')

def run(result,contract_data,folder):
    paths=[network(result,folder),source_record(result,folder),training_curves(result,folder),
           weight_and_critic(result,folder),evaluation(result,folder),contracts(contract_data,folder),
           ptx(result,folder),benchmarks(result,folder)]
    Path(folder,'figures.json').write_text(json.dumps(paths,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return paths

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='experiments/output/ml2023-hw12/default/results.json')
    p.add_argument('--contracts',default='experiments/output/ml2023-hw12/contracts/results.json')
    p.add_argument('--figures',default='assets/experiments/ml2023-hw12')
    a=p.parse_args();print(json.dumps(run(json.loads(Path(a.results).read_text()),json.loads(Path(a.contracts).read_text()),a.figures),ensure_ascii=False))
