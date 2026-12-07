"""從當次 DeepRL results 畫圖；圖中不硬寫預設計算結果。"""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

C=['#2563a6','#e07b28','#258669','#a34a80','#7065b5','#b89b36','#5d747f']
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'legend.fontsize':9,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white',
                     'savefig.facecolor':'white','font.family':'DejaVu Sans'})

def arr(v):return np.asarray(v,dtype=float)
def heat(ax,a,title,rows=None,cols=None,vmin=None,vmax=None,cmap='Blues',digits='.4g'):
    a=arr(a);im=ax.imshow(a,aspect='auto',vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_title(title)
    ax.set_yticks(range(a.shape[0]), rows if rows is not None else [str(i) for i in range(a.shape[0])])
    ax.set_xticks(range(a.shape[1]), cols if cols is not None else [str(i) for i in range(a.shape[1])],rotation=25,ha='right')
    for (i,j),v in np.ndenumerate(a):
        if not np.isfinite(v):continue
        rgba=im.cmap(im.norm(v));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
        ax.text(j,i,format(v,digits),ha='center',va='center',color='white' if lum<.5 else '#152531',fontsize=8)
    return im

def symmetric(a):
    bound=max(float(np.nanmax(np.abs(a))),1e-12);return -bound,bound

def bars(ax,values,labels,title,ylabel=None,color=None):
    values=arr(values);x=np.arange(len(values));ax.bar(x,values,color=color or C[0])
    ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_title(title)
    if ylabel:ax.set_ylabel(ylabel)
    ax.axhline(0,color='#c5cbd0',lw=.7)
    pad=max(float(np.ptp(values)),float(np.max(np.abs(values))),1e-5)*.035
    for i,v in enumerate(values):
        ax.text(i,v+pad if v>=0 else v-pad,format(v,'.6g'),ha='center',va='bottom' if v>=0 else 'top',fontsize=8)
    lo=min(0,float(values.min()));hi=max(0,float(values.max()))
    ax.set_ylim(lo-.16*max(hi-lo,1e-5),hi+.23*max(hi-lo,1e-5))

def flatten_weights(w):
    return np.concatenate([arr(w[k]).ravel() for k in w]),[k+str(ix) for k,v in w.items() for ix in np.ndindex(arr(v).shape)]

def finish_axes(fig):
    discrete={'Value-iteration sweep','Queue pops','Decisions while waiting','Transitions','Bellman sweeps','Actual updates','MC updates','TD updates','Parameter updates','Parameter update','Action','Applied worker gradients','Flattened coordinate','OU step','Step','Student logit coordinate','Observed signals','BA iteration','Original evaluate/improve sweep','Environment transitions','Environment transition index','Batch row','Parameter coordinate','Time','State'}
    for ax in fig.axes:
        if ax.get_xlabel() in discrete:ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ax.get_ylabel()=='Next state':ax.yaxis.set_major_locator(MaxNLocator(integer=True))

def build_fixed(result,output_dir,lesson):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);manifest=[];groups=result['groups']
    numbers=list(range(1,12))+[24,25] if lesson=='foundations' else list(range(12,24))
    def save(fig,n,suffix,title,caption):
        key=next(k for k in groups if k.startswith(f'{n:02d}_'))
        filename=f'fixed-{n:02d}'+('-'+suffix if suffix else '')+'.png'
        finish_axes(fig);fig.savefig(out/filename,dpi=150,bbox_inches='tight');plt.close(fig)
        manifest.append(dict(filename=filename,group=key,lesson=lesson,title=title,caption=caption,section_suggestion=key[3:].replace('_','-')))
    for n in numbers:
        g=next(v for k,v in groups.items() if k.startswith(f'{n:02d}_'))
        if n==1:
            fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');states=g['inputs']['states']
            im=heat(axs[0],g['inputs']['P'],'One-step transition P',states,states,0,1);fig.colorbar(im,ax=axs[0],shrink=.8)
            probs=arr([r['distribution'] for r in g['distributions']])
            for i,name in enumerate(states):axs[1].plot(range(len(probs)),probs[:,i],'-o',ms=3,label=name,color=C[i])
            axs[1].set(xlabel='Transitions',ylabel='State probability',ylim=(0,1),title='From the declared initial distribution')
            axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3);axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
            save(fig,n,'','學生 Markov chain','左圖逐列表示下一步機率；右圖把設定中的初始分布反覆右乘 P。Sleep 是吸收狀態，從右側曲線可讀出每一步已到達 Sleep 的機率。')
        elif n==2:
            fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');states=groups['01_student_markov_chain']['inputs']['states']
            x=np.arange(len(states));a=arr(g['V']);b=arr(g['V_gamma1'])
            axs[0].bar(x-.18,a,.36,label=f"gamma={g['gamma']:g}",color=C[0]);axs[0].bar(x+.18,b,.36,label='gamma=1',color=C[1])
            axs[0].set_xticks(x,states,rotation=30,ha='right');axs[0].set_title('Reward process values');axs[0].set_ylabel('Expected return');axs[0].legend()
            it=arr(g['iterates'])
            for i,name in enumerate(states):axs[1].plot(it[:,i],label=name,color=C[i])
            axs[1].set(xlabel='Bellman sweeps',ylabel='Value',title='V <- r + gamma P V');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
            save(fig,n,'','回饋如何累積成價值','左圖將當次折扣率與 gamma=1 的線性方程解並列；右圖從全零開始逐輪更新。Sleep 的回饋與價值都設為零。')
        elif n in (3,4):
            names=g['inputs']['states'];q=np.full((len(names),2),np.nan)
            for i,row in enumerate(g['optimal']['Q']):q[i,:len(row)]=row
            fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
            im=heat(axs[0],q,'Exact Q under the optimal policy',names,['action 0','action 1'],*symmetric(q),'RdBu_r');fig.colorbar(im,ax=axs[0],shrink=.8)
            trace=arr([r['V'] for r in g['value_iteration']])
            for i,name in enumerate(names):axs[1].plot(trace[:,i],label=name,color=C[i])
            axs[1].set(xlabel='Value-iteration sweep',ylabel='V',title=f"gamma={g['gamma']:g}");axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3)
            save(fig,n,'','逐狀態選動作','每一格 Q 都是各條支線的 p×(r+gamma V) 加總；動作名稱、全部確定性策略與支線貢獻在相鄰表中。右圖顯示從零出發的完整收斂過程。')
        elif n==5:
            fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
            states=groups['01_student_markov_chain']['inputs']['states']
            for ax,key,title in zip(axs,['first_visit_mc','td0'],['First-visit Monte Carlo','TD(0), every visit']):
                snapshots=[np.zeros(len(states))]
                for ep in g['episodes']:snapshots.extend(r['V'] for r in ep[key])
                a=arr(snapshots)
                for i,name in enumerate(states):ax.plot(a[:,i],'-o',ms=2.5,label=name,color=C[i])
                ax.set(xlabel='Actual updates',ylabel='V',title=title)
            lim=[min(ax.get_ylim()[0] for ax in axs),max(ax.get_ylim()[1] for ax in axs)]
            for ax in axs:ax.set_ylim(lim)
            axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3)
            save(fig,n,'','同一批 episodes 的兩種更新','MC 每回合只更新某狀態的第一次出現；TD 每次到訪都立刻使用當下的下一狀態估值。兩圖共享價值範圍，橫軸各自計算真正執行的更新次數。')
        elif n==6:
            e=g['events'];fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
            a=arr([r['queue_before'] for r in e]);im=heat(axs[0],a,'Priority before pop',cols=g['inputs']['states']);fig.colorbar(im,ax=axs[0],shrink=.8)
            v=arr([np.zeros(len(g['inputs']['states']))]+[r['V'] for r in e])
            for i,name in enumerate(g['inputs']['states']):axs[1].step(range(len(v)),v[:,i],where='post',label=name,color=C[i])
            axs[1].set(xlabel='Queue pops',ylabel='V',title='Update only the popped state');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
            save(fig,n,'','優先佇列怎麼把改變往前傳','每次取出最大 priority 的狀態，再以 p×|Delta V| 提升 predecessor 的優先度。這個原典 queue 規則不含 gamma；實際 Bellman backup 裡含 gamma。')
        elif n==7:
            fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            bars(axs[0],[g['sarsa_target'],g['q_target']],['SARSA','Q-learning'],'Two targets','Target')
            bars(axs[1],[g['inputs']['current_q'],g['sarsa_after'],g['q_after']],['before','SARSA after','Q after'],'One coordinate update','Q')
            save(fig,n,'','選到的下一個動作會改變 target','SARSA 使用設定中的 next_behavior_action；Q-learning 使用下一狀態最大的 Q。兩者從相同的 current_q、reward 和 alpha 出發。')
        elif n==8:
            fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained');x=arr(g['errors_y_minus_q'])
            axs[0].plot(x,g['half_squared_loss'],'o-',label='half squared');axs[0].plot(x,g['huber_loss'],'s-',label='Huber');axs[0].set(xlabel='y - Q',ylabel='Loss',title='Declared residuals');axs[0].legend()
            axs[1].plot(x,g['gradient_wrt_q'],'o-');axs[1].set(xlabel='y - Q',ylabel='dL/dQ',title='Huber gradient')
            events=g['hard_target_events'];online=arr([r['online'] for r in events]);target=arr([r['target'] for r in events])
            for j in range(online.shape[1]):
                axs[2].plot(online[:,j],'-o',color=C[j],label=f'online[{j}]');axs[2].step(range(len(target)),target[:,j],where='post',ls='--',color=C[j],label=f'target[{j}]')
            axs[2].set(xlabel='Parameter update',ylabel='Weight',title='Hard-copy target');axs[2].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
            save(fig,n,'','Replay、Huber 與固定一段時間的 target','左側顯示同一批殘差的損失與梯度；右側只有 hard_copy_period 的複製點會改 target。Buffer 每次插入、移出與抽樣的順序完整列在表中。')
        elif n==9:
            fig,axs=plt.subplots(2,5,figsize=(12,5),layout='constrained');raw=np.asarray(g['raw_frames'],dtype=np.uint8)
            for i in range(5):axs[0,i].imshow(raw[i],interpolation='nearest');axs[0,i].set_title(f'RGB frame {i}');axs[0,i].axis('off')
            for i in range(4):axs[1,i].imshow(arr(g['luma_frames'])[i],cmap='gray',vmin=0,vmax=255,interpolation='nearest');axs[1,i].set_title(f'max({i},{i+1}) -> Y');axs[1,i].axis('off')
            axs[1,4].axis('off')
            save(fig,n,'pixels','從兩幀最大值到四通道','這組新增的 4×4 RGB 輸入先逐色彩通道取相鄰兩幀最大值，再用明列係數算亮度 Y；下排四張共用 0–255 色階，除以 255 後成為四通道輸入。正式 DQN 的 84×84 空間尺寸另列於架構表。')
            names=['dqn2013_18','nature_18','distill_net1','distill_net2','distill_net3']
            fig,ax=plt.subplots(figsize=(9,4),layout='constrained');bars(ax,[g[k]['total'] for k in names],['DQN 2013','Nature DQN','student 1','student 2','student 3'],'Architecture counts with 18 outputs','Parameters')
            save(fig,n,'architecture','每一層的參數算到最後','柱狀圖使用此處明列的 18 動作輸出；卷積、dense 與 bias 的逐層計算完整保留。原論文各遊戲合法動作數造成的原表參數差異另在第 23 組。')
        elif n==10:
            fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
            a=np.vstack([g['selected_q'],g['targets'],[g['after_forward']['y'][i][action] for i,action in enumerate(g['inputs']['actions'])]])
            im=heat(axs[0],a,'Selected Q and frozen targets',['Q before','target y','Q after'],[f'transition {i}' for i in range(a.shape[1])],*symmetric(a),'RdBu_r');fig.colorbar(im,ax=axs[0],shrink=.8)
            grad,names=flatten_weights(g['gradients']);axs[1].bar(range(len(grad)),grad,color=C[0]);axs[1].set_xticks(range(len(grad)),names,rotation=90,fontsize=7);axs[1].set(title='Every parameter gradient',ylabel='dL/dtheta')
            bars(axs[2],[g['loss'],g['after_loss']],['before','after'],'Same frozen-target loss','Mean half SSE')
            save(fig,n,'','17 個參數完整反傳','target network 的前傳先決定 y；本次反傳只沿 online network。中圖包含全部 W1、b1、W2、b2 梯度，右圖以同一組 frozen targets 評估更新前後。')
        elif n==11:
            fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            bars(axs[0],g['inputs']['probabilities'],[str(v) for v in g['inputs']['targets']],'Random target Y','Probability');axs[0].set_xlabel('Y');axs[0].set_ylim(0,1)
            bars(axs[1],[g['sample_mse'],g['mean_target_mse'],g['variance']],['E[(Y-Q)^2]','(E[Y]-Q)^2','Var(Y)'],'The first bar equals the next two summed','Squared units')
            save(fig,n,'','Target 有變動，梯度仍看條件平均','把期望平方誤差拆成平均 target 的平方誤差與 target variance。表格同時列全平方損失和半平方損失的梯度，避免漏掉係數 2。')
        elif n==12:
            fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained');x=np.arange(len(g['inputs']['online_next_q']))
            axs[0].bar(x-.18,g['inputs']['online_next_q'],.36,label='online',color=C[0]);axs[0].bar(x+.18,g['inputs']['target_next_q'],.36,label='target',color=C[1]);axs[0].set(xlabel='Action',ylabel='Q',title='Select with online; evaluate with target');axs[0].legend()
            bars(axs[1],[g['dqn_target'],g['double_target']],['DQN','Double DQN'],'One transition target','y')
            bars(axs[2],[g['expected_single_error'],g['expected_double_error']],['same estimator','independent estimators'],'All declared error combinations','Mean selected error')
            save(fig,n,'','把選動作與評價拆開','左圖先由 online 的最大值選動作，再到 target 的同一欄取值。右圖完整枚舉明列的估值誤差，呈現選最大值本身帶來的偏差。')
        elif n==13:
            fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained');e=g['asynchronous_stale_events']
            x=np.arange(len(e));axs[0].bar(x-.18,[r['stale_gradient'] for r in e],.36,label='read earlier',color=C[0]);axs[0].bar(x+.18,[r['fresh_gradient_at_apply'] for r in e],.36,label='if read on apply',color=C[1]);axs[0].set_xticks(x,[r['worker'] for r in e]);axs[0].set_title('Worker gradients');axs[0].legend()
            vals=[g['inputs']['theta_initial']]+[r['after'] for r in e];axs[1].plot(range(len(vals)),vals,'o-',label='apply each stale gradient');axs[1].axhline(g['synchronous_average_update'],ls='--',color=C[1],label='one averaged update');axs[1].set(xlabel='Applied worker gradients',ylabel='theta',title='Different update schedules');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.2))
            save(fig,n,'','梯度讀取與套用之間發生了什麼','每個 worker 用讀到的舊 theta 算梯度。比較線中的同步做法是一次平均梯度更新，非同步做法依序套用兩次；表格另外列出套用當下重新計算會得到的梯度。')
        elif n==14:
            fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
            cg,cn=flatten_weights(g['critic_gradients']);ag,an=flatten_weights(g['actor_gradient_of_J'])
            for ax,grad,names,title in [(axs[0],cg,cn,'Critic: gradient of loss'),(axs[1],ag,an,'Actor: gradient of J')]:
                ax.bar(range(len(grad)),grad,color=C[0] if ax is axs[0] else C[2]);ax.set_xticks(range(len(grad)),names,rotation=90,fontsize=7);ax.set_title(title);ax.axhline(0,color='gray',lw=.6)
            bars(axs[2],[g['actor_J_before'],g['actor_J_after']],['before','after'],'J under the updated critic','Mean Q')
            save(fig,n,'gradients','Critic 下降、Actor 上升','Critic 對平均半平方誤差做下降；Actor 接著沿剛更新的 Critic 計算 dQ/da，對 J 做上升。兩個網路的所有 11／9 個梯度與輸入反傳都在表內。')
            fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            for ax,kind in zip(axs,['actor','critic']):
                old,_=flatten_weights(g['inputs']['target_'+kind]);online,_=flatten_weights(g[kind+'_after']);new,_=flatten_weights(g['soft_target_'+kind])
                ax.plot(old,'o-',label='old target',ms=3);ax.plot(online,'s-',label='updated online',ms=3);ax.plot(new,'^-',label='new target',ms=3);ax.set(xlabel='Flattened coordinate',ylabel='Weight',title=kind+f" / tau={g['target_tau']:g}");ax.legend()
            save(fig,n,'targets','Soft target 如何跟上','全部 target 座標都按 (1−tau)×舊 target＋tau×更新後 online 計算。Actor 與 Critic 各自使用同一個設定中的 tau。')
        elif n==15:
            e=g['steps'];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            axs[0].plot([g['inputs']['initial']]+[r['after'] for r in e],'o-');axs[0].axhline(g['inputs']['mu'],color='gray',ls='--');axs[0].set(xlabel='OU step',ylabel='Noise state',title='Correlated exploration')
            x=np.arange(len(e));axs[1].bar(x-.18,[r['drift'] for r in e],.36,label='drift');axs[1].bar(x+.18,[r['noise'] for r in e],.36,label='new noise');axs[1].set(xlabel='Step',ylabel='Increment',title='Drift + sigma sqrt(dt) z');axs[1].legend()
            save(fig,n,'','OU 的記憶留在上一個 noise state','每步先往 mu 拉回，再加設定中明列的常態抽樣。右圖把 drift 與新噪音分開，重新執行使用同一串 z。')
        elif n==16:
            fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained');x=np.arange(len(g['Q']))
            axs[0].bar(x-.25,g['inputs']['A'],.25,label='raw A');axs[0].bar(x,g['centered_advantage'],.25,label='A - mean(A)');axs[0].bar(x+.25,g['Q'],.25,label='Q');axs[0].set(xlabel='Action',ylabel='Value',title='Mean-centered advantage');axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
            im=heat(axs[1],g['jacobian_Q_wrt_V_A'],'Full Jacobian dQ/d(V,A)',[f'Q{i}' for i in x],['V']+[f'A{i}' for i in x],-1,1,'RdBu_r');fig.colorbar(im,ax=axs[1],shrink=.8)
            save(fig,n,'','同一個 A 平移不會改 Q','先減去所有 raw A 的平均，再加 V。Jacobian 顯示一個 action 的損失會同時影響其他 advantage 座標；全部 advantage 梯度的和為零。')
        elif n==17:
            fig,axs=plt.subplots(1,3,figsize=(14,4.3),layout='constrained');x=np.arange(len(g['teacher_probabilities']))
            axs[0].bar(x-.18,g['teacher_probabilities'],.36,label='teacher softmax(Q/tau)');axs[0].bar(x+.18,g['student_probabilities'],.36,label='student softmax(logits)');axs[0].set(xlabel='Action',ylabel='Probability',ylim=(0,1),title=f"Teacher tau={g['tau']:g}");axs[0].legend()
            for i,key in enumerate(['KL','NLL','MSE']):axs[1].plot(x,g['gradients'][key],'o-',label=key,color=C[i])
            axs[1].set(xlabel='Student logit coordinate',ylabel='Gradient',title='Three different losses');axs[1].legend()
            for i,row in enumerate(g['teacher_temperature_comparison']):axs[2].plot(x,row['probabilities'],'o-',label=f"tau={row['tau']:g}",color=C[i])
            axs[2].set(xlabel='Action',ylabel='Teacher probability',ylim=(0,1),title='Only teacher is temperature-scaled');axs[2].legend()
            save(fig,n,'','蒸餾的是老師分配給各動作的機率','沿原版 Policy Distillation，只有 teacher Q 除以 tau，student logits 不縮放。三種損失的梯度逐座標比較；各自更新後的全部損失保留在表中。')
        elif n==18:
            fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
            for j,ax in enumerate(axs):
                a=arr([g['probabilities'][j],g['after_probabilities'][j]])
                im=heat(ax,a,f"Game {j}"+(' / selected' if j==g['inputs']['selected_game'] else ''),['before','after'],[f'action {k}' for k in range(a.shape[1])],0,1)
            fig.colorbar(im,ax=list(axs),shrink=.8)
            save(fig,n,'','只更新選中的 head，共用骨幹仍會改其他輸出','本次選中的遊戲決定 loss；其他 head 的參數梯度為零。共用 hidden representation 會更新，因此未選 head 的輸出機率仍可能改變，兩圖使用共同 0–1 色階。')
        elif n==19:
            fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained');rows=g['rewards']
            axs[0].plot([r['rho'] for r in rows],[r['reward_sum'] for r in rows],'o-');axs[0].set(xlabel='rho',ylabel='Sum of rewards',title='rho - 1 for one scored point')
            t=g['waiting_tail'];nwait=np.arange(1+max(r['decisions'] for r in t));tail=(1-g['fire_probability_per_decision'])**nwait
            axs[1].semilogy(nwait,tail,label='(1 - p_FIRE)^n')
            axs[1].scatter([r['decisions'] for r in t],[r['probability_still_waiting'] for r in t],s=24,color=C[1],label='Declared table points',zorder=3)
            axs[1].set(xlabel='Decisions while waiting',ylabel='P(no FIRE yet), logarithmic scale',title=f"E[wait]={g['expected_wait_decisions']:.6g} decisions");axs[1].legend()
            save(fig,n,'','合作誘因與等待 FIRE 的機率','一方得分時兩方回饋加總為 rho−1。右側按 epsilon／動作數計算 FIRE 機率 p，逐個決策畫出 (1−p)^n；縱軸採對數刻度，橘點對應完整表的宣告取樣位置。決策、原始影格與秒數的換算完整列出。')
        elif n==20:
            fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
            pathnames=[''.join(v) for v in g['inputs']['path_actions']]
            im=heat(axs[0],g['channel'],'Action-sequence endpoints',pathnames,g['inputs']['endpoint_names'],0,1);fig.colorbar(im,ax=axs[0],shrink=.8)
            x=np.arange(len(pathnames));axs[1].bar(x-.18,g['before']['omega'],.36,label='uniform paths');axs[1].bar(x+.18,g['after']['omega'],.36,label='after BA');axs[1].set_xticks(x,pathnames,rotation=45);axs[1].set(ylabel='Probability',title=f"Capacity = log(3) = {g['capacity']:.6g} nats");axs[1].legend()
            save(fig,n,'','八條路徑只有三個可區分的終點','左圖完整保留原 VIM 圖的八條 U／D 路徑。均勻選路徑會偏向可由四條路抵達的終點；BA 更新讓三個終點的總機率相同。')
        elif n==21:
            fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained');t=g['BA_trace'];w=arr([r['omega'] for r in t])
            for i in range(w.shape[1]):axs[0].plot(w[:,i],label=f'action {i}')
            axs[0].set(xlabel='BA iteration',ylabel='Source probability',ylim=(0,1),title=f"Channel noise={g['noise']:g}");axs[0].legend()
            axs[1].plot([r['mutual_information'] for r in t],label='BA');axs[1].axhline(g['analytic_capacity'],ls='--',color=C[1],label='analytic capacity');axs[1].set(xlabel='BA iteration',ylabel='Mutual information / nats',title='Approaching the channel capacity');axs[1].legend()
            save(fig,n,'','帶噪音的動作要看可辨識資訊','中間 action 對兩個終點都給一半機率。圖把 61 個 BA 狀態完整畫出，再與 log(2)−H(noise,1−noise) 的解析容量對照。')
        elif n==22:
            fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout='constrained');post=arr(g['channel_info']['posterior_action_given_endpoint'])
            heat(axs[0],post,'True p(action | endpoint)',cols=[f'a{i}' for i in range(post.shape[1])],vmin=0,vmax=1)
            im=heat(axs[1],g['decoder'],'Declared decoder q',cols=[f'a{i}' for i in range(post.shape[1])],vmin=0,vmax=1);fig.colorbar(im,ax=list(axs[:2]),shrink=.8)
            bars(axs[2],[g['true_mutual_information'],g['variational_lower_bound'],g['expected_posterior_KL']],['true MI','lower bound','KL gap'],'MI = lower bound + weighted KL','Nats')
            save(fig,n,'','變分下界差了多少，可以直接算出來','前兩圖以同一個 0–1 色階比較真實 posterior 與宣告的 decoder。右圖的差距恰等於按終點機率加權的 KL；所有 action×endpoint 項均保留在表內。')
        elif n==23:
            fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained');r=g['table1_ratios_from_printed_scores'];x=np.arange(len(r))
            for j,key in enumerate(['MSE_percent','NLL_percent','KL_percent']):axs[0].bar(x+(j-1)*.23,[v[key] for v in r],.23,label=key.split('_')[0])
            axs[0].axhline(100,ls='--',color='gray');axs[0].set_xticks(x,[v['game'] for v in r],rotation=30);axs[0].set(ylabel='Percent of teacher raw score',title='Distillation Table 1');axs[0].legend()
            cp=g['compression'];bars(axs[1],[v['fraction_of_teacher'] for v in cp],[v['model'] for v in cp],'Original architecture sizes','Fraction of teacher')
            ten=g['inputs']['distillation']['ten_game_table2'];rat=[100*r[2]/r[1] for r in ten];axs[2].barh([r[0] for r in ten],rat,color=C[2]);axs[2].axvline(100,color='gray',ls='--');axs[2].set(xlabel='Percent from printed raw scores',title='Ten-game student')
            save(fig,n,'','原表分數、參數量和計算比值','左圖以原蒸餾表的 raw scores 計算 student／teacher 百分比；中圖是原表模型參數量相對 teacher 的比例，右圖是十遊戲的分數百分比。保留原表報告的幾何平均及從四捨五入分數重算的值；兩者在表格中各有自己的欄位。')
        elif n==24:
            fig,axs=plt.subplots(1,len(g['histories']),figsize=(11,4.2),layout='constrained')
            for ax,h in zip(np.atleast_1d(axs),g['histories']):
                beliefs=arr([g['inputs']['prior']]+[r['posterior'] for r in h['steps']])
                for i,name in enumerate(g['inputs']['states']):ax.plot(range(len(beliefs)),beliefs[:,i],'o-',label=name)
                ax.set(xlabel='Observed signals',ylabel='Belief',ylim=(0,1),title='History '+str(h['observations']));ax.legend()
            save(fig,n,'','最後一個訊號相同，完整歷史給出不同 belief','隱藏狀態在整段 episode 固定；每個新訊號依 Bayes 更新 belief。最後一個訊號相同的兩段歷史，可能導向不同的最佳動作。')
        elif n==25:
            fig,axs=plt.subplots(1,2,figsize=(12,6),layout='constrained')
            vals=np.full((10,10),np.nan)
            for cell in g['cells']:
                if not cell['wall']:vals[cell['y'],cell['x']]=cell['value']
            lo,hi=symmetric(vals);cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#343b43')
            im=axs[0].imshow(vals,cmap=cm,vmin=lo,vmax=hi);fig.colorbar(im,ax=axs[0],shrink=.7)
            for cell in g['cells']:
                if not cell['wall']:
                    rgba=im.cmap(im.norm(cell['value']));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                    axs[0].text(cell['x'],cell['y'],format(cell['value'],'.2f'),ha='center',va='center',fontsize=7,color='white' if lum<.5 else '#152531')
            layout=np.zeros((10,10))
            for cell in g['cells']:
                layout[cell['y'],cell['x']]=np.nan if cell['wall'] else cell['reward']
            im2=axs[1].imshow(layout,cmap=cm,vmin=-1,vmax=1)
            fig.colorbar(im2,ax=axs[1],shrink=.7,ticks=[-1,0,1],label='Reward')
            for row in g['route']:
                if row['state']==g['inputs']['goal']:continue
                x,y=divmod(row['state'],10);nx,ny=divmod(row['next_state'],10)
                axs[1].arrow(x,y,(nx-x)*.65,(ny-y)*.65,width=.025,head_width=.19,color='#262c36',length_includes_head=True)
            gx,gy=divmod(g['inputs']['goal'],10);axs[1].text(0,0,'S',ha='center',va='center',fontweight='bold');axs[1].text(gx,gy,'G',ha='center',va='center',fontweight='bold',color='white')
            for ax in axs:ax.set(xticks=range(10),yticks=range(10),xlabel='x',ylabel='y')
            axs[0].set_title(f"Original grid V / gamma={g['gamma']:g}");axs[1].set_title('Reward cells and selected route')
            save(fig,n,'grid','原始 GridWorld 的 88 個可走格','左圖逐格顯示最後的 value；右圖用原站 reward 格與依第一個最大動作選出的路徑。回饋取自離開前的格子，Goal 之後回到起點，因此是持續型折扣任務。')
            fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained');tr=g['max_changes'];ax.semilogy([r['sweep'] for r in tr],np.maximum([r['max_change'] for r in tr],1e-18));ax.set(xlabel='Original evaluate/improve sweep',ylabel='Maximum value change',title='Synchronous value evaluation, then policy improvement')
            save(fig,n,'convergence','每一輪都先讀舊 V','原站流程先用舊 V 做一輪同步策略評估，再依新 V 改善策略。全部 saved_sweeps 的 100 格值與四動作機率保留於表格，牆格使用 null。對數圖將精確為 0 的變化放在 1e−18 的顯示下限；CSV 保留原本的 0。')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest

def build_training(records,output_dir,label='saved',compact=False):
    import deeprl_examples as E
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);manifest=[]
    students=[r for r in records if r['summary']['method']!='ddpg']
    continuous=[r for r in records if r['summary']['method']=='ddpg']
    methods=['tabular','online','dqn','double'];color={m:C[i] for i,m in enumerate(methods)}
    seeds=sorted({r['summary']['seed'] for r in records});styles=['-','--',':','-.']
    def save(fig,key,title,caption,lesson='both',section=''):
        filename=f'{label}-{key}.png';finish_axes(fig);fig.savefig(out/filename,dpi=150,bbox_inches='tight');plt.close(fig)
        manifest.append(dict(filename=filename,group=key,lesson=lesson,title=title,caption=caption,section_suggestion=section))
    if students:
        fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
        for r in students:
            m=r['summary']['method'];seed=r['summary']['seed'];t=r['metrics'];style=styles[seeds.index(seed)%len(styles)]
            axs[0].plot([v['step'] for v in t],[v['policy_start_value'] for v in t],style,label=f'{m} / {seed}',color=color[m],lw=1.2)
            axs[1].plot([v['step'] for v in t],[v['q_rmse'] for v in t],style,color=color[m],lw=1.2)
        axs[0].axhline(students[0]['metrics'][-1]['optimal_start_value'],color='#303030',ls=':',lw=1.3)
        axs[0].set(title='Exact value of the learned greedy policy',xlabel='Environment transitions',ylabel='Class1 discounted return')
        axs[1].set(title='Q calibration over 4 nonterminal states',xlabel='Environment transitions',ylabel='Q RMSE')
        axs[0].legend(loc='upper center',bbox_to_anchor=(1.05,-.18),ncol=4)
        save(fig,'01-student-curves','策略價值與 Q 校準一起看','每條線保留一個方法與 seed。左圖用已知 MDP 精確評估學得 greedy policy；右圖比較四個非 terminal 狀態、兩動作的 Q。策略選對後，Q 的數值校準還可能繼續變動。','foundations','student-value-before-q-calibration')
    if students and not compact:
        groups=sorted({r['summary']['seed'] for r in students});fig,axs=plt.subplots(len(groups),5,figsize=(16,3*len(groups)),layout='constrained',squeeze=False)
        allq=[arr(r['metrics'][-1]['Q'])[:4] for r in students];m=json.loads((Path(__file__).parent/'data.json').read_text(encoding='utf-8'))['student_mdp']
        oracle=arr(E.solve_mdp(m,students[0]['model']['config']['gamma'])['optimal']['Q'][:4]);bound=max(np.max(np.abs(q)) for q in allq+[oracle])
        for i,seed in enumerate(groups):
            for j,method in enumerate(methods):
                r=next(x for x in students if x['summary']['seed']==seed and x['summary']['method']==method)
                heat(axs[i,j],arr(r['metrics'][-1]['Q'])[:4],f'{method} / {seed}',m['states'][:4],['a0','a1'],-bound,bound,'RdBu_r')
            im=heat(axs[i,4],oracle,'Exact optimal Q',m['states'][:4],['a0','a1'],-bound,bound,'RdBu_r')
        fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.65)
        save(fig,'02-final-q','每個 seed 的最後 Q 表','所有方法與 seed 使用同一個 Q 色階，最右欄為目前 gamma 的精確最優 Q。Sleep 已用 terminal mask 處理；圖中只比較四個可選動作的狀態。','foundations','student-twelve-final-runs')
        rec=next(r for r in students if r['summary']['method']=='dqn');f=rec['first_updates'][0]
        fig,axs=plt.subplots(1,3,figsize=(15,4.5),layout='constrained');batch=f['batch'];idx=np.arange(len(batch))
        for action in [0,1]:
            selected=[b for b in batch if b['action']==action]
            axs[0].scatter([b['state'] for b in selected],[b['next_state'] for b in selected],color=C[action],s=45,alpha=.7,label=f'action {action}')
        axs[0].legend()
        axs[0].set(xlabel='State',ylabel='Next state',title=f"First replay batch / {rec['name']}")
        pred=[f['forward']['y'][i][b['action']] for i,b in enumerate(batch)]
        axs[1].plot(idx,f['targets'],'o-',label='frozen target',ms=3);axs[1].plot(idx,pred,'s-',label='Q before',ms=3);axs[1].set(xlabel='Batch row',ylabel='Q / target',title='Every sampled transition');axs[1].legend()
        raw,_=flatten_weights(f['gradients']);clipped,_=flatten_weights(f['clipped_gradients'])
        axs[2].plot(raw,label='raw');axs[2].plot(clipped,'--',label='after global clipping');axs[2].set(xlabel='Parameter coordinate',ylabel='Gradient',title='All gradient coordinates');axs[2].legend()
        save(fig,'03-first-replay','第一批 replay 的 target 與梯度','左圖每點是一筆實際抽到的 transition，圖例標明 action 0／1；相同起訖狀態的點會重疊，全部抽樣列可在表中逐筆讀取。中圖依 batch 原順序列 target 和 Q；右圖把完整 raw gradient 與整體 L2 clipping 後的向量重疊比較。','foundations','student-first-replay-update')
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for method in ['dqn','double']:
            r=next(x for x in students if x['summary']['method']==method);u=r['updates']
            axs[0].plot(u['environment_step'],u['loss'],label=method,alpha=.8,lw=.7,color=color[method])
            copied=u[u['target_copied'].astype(bool)]
            axs[1].scatter(copied['environment_step'],np.full(len(copied),['dqn','double'].index(method)),s=10,label=method,color=color[method])
        axs[0].set(xlabel='Environment transition index',ylabel='Batch Huber loss',title=f"First stored seed {seeds[0]}");axs[0].legend()
        axs[1].set(xlabel='Environment transition index',yticks=[0,1],yticklabels=['DQN','Double'],title='Every actual hard target copy');axs[1].set_ylim(-.5,1.5)
        save(fig,'04-target-copies','Target 複製跟著參數更新計數','左圖保留每次 batch loss；右圖只在 saved target_copied 為真的位置畫點。起始 replay 等待期與 target_period 都由本次保存設定決定。','foundations','student-target-copy-schedule')
    if continuous:
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for i,r in enumerate(continuous):
            e=r['metrics'];steps=[v['environment_steps'] for v in e]
            axs[0].plot(steps,[v['mean_returns']['actor'] for v in e],label=f"actor / {r['summary']['seed']}",color=C[i])
            for kind,sty in [('zero',':'),('lqr','--')]:
                if i==0:axs[0].plot(steps,[v['mean_returns'][kind] for v in e],sty,color='#303030',label=kind)
            vals=[v['mean_returns']['lqr']-v['mean_returns']['actor'] for v in e]
            axs[1].plot(steps,vals,label=str(r['summary']['seed']),color=C[i])
        axs[0].set(xlabel='Environment transitions',ylabel='Mean discounted return',title='Four fixed initial states, no exploration')
        axs[1].set(xlabel='Environment transitions',ylabel='Riccati return - actor return',title='Gap under the same evaluation');axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3);axs[1].legend()
        save(fig,'05-continuous-return','連續控制使用同一組無探索評估','每個 checkpoint 都從 −0.8、−0.4、0.4、0.8 出發，評估 zero action、Actor 與有限時域 Riccati。右圖直接顯示 Actor 與該參考策略的回報差距。','research','continuous-learning-curves')
    if continuous and not compact:
        fig,axs=plt.subplots(1,len(continuous),figsize=(5*len(continuous),4.5),layout='constrained',squeeze=False)
        from train_experiments import lqr_reference
        for ax,r in zip(axs[0],continuous):
            c=r['model']['config'];H=c['horizon'];w=E.arrdict(r['model']['actor']);x=np.linspace(-.8,.8,161);reference=lqr_reference(H,c['gamma'])
            steps=sorted(set([0,H//2,H-1]))
            for j,t in enumerate(steps):
                X=np.column_stack([x,np.full(len(x),(H-t)/H)])
                action=E.mlp_forward(X,w,'tanh','tanh')['y'][:,0]
                ax.plot(x,action,color=C[j],label=f'actor t={t}')
                ax.plot(x,np.clip(-reference['K'][t]*x,-1,1),'--',color=C[j],label=f'Riccati t={t}')
            ax.set(xlabel='x',ylabel='Action',ylim=(-1,1),title=r['name']);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=8)
        save(fig,'06-actor-field','同一個 x，剩餘時間也進 Actor','每個 panel 使用該 seed 的最後 Actor，並畫起點、中點與最後一步的動作。實線為 Actor，虛線為同 horizon、gamma 的 Riccati；全部 panel 共用 −1 到 1 的動作範圍。','research','continuous-time-aware-policy')
        rec=continuous[0];e=rec['metrics'][-1];policies=e['policies'];count=len(policies['actor'])
        fig,axs=plt.subplots(1,count,figsize=(4*count,4),layout='constrained',squeeze=False)
        for j,ax in enumerate(axs[0]):
            for i,kind in enumerate(['zero','actor','lqr']):
                p=policies[kind][j];values=[row['x'] for row in p['steps']]+[p['steps'][-1]['next_x']]
                ax.plot(range(len(values)),values,label=kind,color=C[i])
            ax.set(xlabel='Time',ylabel='x',title=f"x0={policies['actor'][j]['initial_state']:g}");ax.legend()
        lim=[min(ax.get_ylim()[0] for ax in axs[0]),max(ax.get_ylim()[1] for ax in axs[0])]
        for ax in axs[0]:ax.set_ylim(lim)
        save(fig,'07-evaluation-paths','四個起點的完整控制軌跡',f"使用 {rec['name']} 最後 checkpoint。每個 panel 同時畫 zero、Actor 與 Riccati 的完整 x 軌跡，共用同一個 x 範圍；每步 action、reward、折扣貢獻另列在完整表中。",'research','continuous-evaluation-trajectories')
        fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');x=np.arange(count)
        for i,kind in enumerate(['zero','actor','lqr']):
            values=[p['return_value'] for p in policies[kind]]
            ax.bar(x+(i-1)*.24,values,.24,label=kind,color=C[i])
            for j,v in enumerate(values):ax.text(x[j]+(i-1)*.24,v-.015,format(v,'.5g'),ha='center',va='top',fontsize=8,rotation=90)
        ax.set_xticks(x,[str(p['initial_state']) for p in policies['actor']]);ax.set(xlabel='Initial x',ylabel='Discounted return',title=rec['name']);ax.legend();ax.margins(y=.25)
        save(fig,'08-evaluation-returns','每個起點的折扣回報','柱狀圖用每步 gamma^t×reward 的總和。所有回報都保留符號；越靠近零表示這個負成本任務的表現越好。','research','continuous-return-components')
        f=rec['first_updates'][0]
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,raw_key,applied_key,title in [(axs[0],'critic_gradients','critic_clipped_gradients','Critic loss descent'),(axs[1],'actor_gradient_of_J','actor_descent_gradient','Actor: J ascent implemented as -grad descent')]:
            raw,_=flatten_weights(f[raw_key]);applied,_=flatten_weights(f[applied_key])
            ax.plot(raw,label='raw objective gradient');ax.plot(applied,'--',label='applied descent gradient');ax.set(xlabel='Parameter coordinate',ylabel='Gradient',title=title);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18))
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
        save(fig,'09-first-adam','Adam 前先看真正送進去的向量','Critic 送入 loss 梯度；Actor 先把 J 梯度反號，再做全向量 clipping 並交給下降式 Adam。下方完整表保留所有 m、v、bias correction、before 與 after 權重。','research','continuous-first-adam-update')
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,kind in zip(axs,['actor','critic']):
            old,_=flatten_weights(f['target_'+kind+'_before']);online,_=flatten_weights(f[kind+'_after']);new,_=flatten_weights(f['target_'+kind+'_after'])
            ax.plot(online-old,label='online after - old target');ax.plot(new-old,'--',label='new target - old target');ax.set(xlabel='Parameter coordinate',ylabel='Weight difference',title=kind+f" / tau={rec['model']['config']['tau']:g}");ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18))
        save(fig,'10-soft-transfer','把很小的 target 移動放大成差值看','兩條線都減去同一個舊 target。新 target 的差值正好是 updated online 差值乘上 tau；圖中的每個座標都來自第一筆保存更新。','research','continuous-soft-target-transfer')
        tr=rec['transitions'];limit=min(300,len(tr));q=tr.iloc[:limit]
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        axs[0].plot(q['id'],q['actor_action'],label='actor');axs[0].plot(q['id'],q['action'],label='executed',alpha=.7);axs[0].set(xlabel='Environment transition index',ylabel='Action',ylim=(-1.05,1.05),title=f'First {limit} saved transitions');axs[0].legend()
        axs[1].plot(q['id'],q['ou_state'],label='OU state');axs[1].scatter(q.loc[q['warmup'].astype(bool),'id'],q.loc[q['warmup'].astype(bool),'warmup_action'],s=7,label='warmup action',alpha=.6)
        axs[1].set(xlabel='Environment transition index',ylabel='Noise / warmup action',title='Warmup then clipped actor + OU');axs[1].legend()
        save(fig,'11-exploration','執行動作和乾淨策略分開看','圖展示前 min(300,步數) 筆保存經驗：warmup 使用均勻隨機動作，之後使用裁到 [−1,1] 的 Actor＋OU。完整過程與所有抽樣值可從 transitions.csv 下載。','research','continuous-exploration')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
