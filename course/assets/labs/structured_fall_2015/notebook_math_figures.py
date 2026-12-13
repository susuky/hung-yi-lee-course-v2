"""Figures derived only from the supplied 48-group run."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize

BLUE='#2364aa';ORANGE='#d76a16';GREEN='#16857b';RED='#b53b3b';GRAY='#6b7280'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})

def arr(x):return np.asarray(x,dtype=float)
def heat(ax,x,title,*,vmin=None,vmax=None,cmap='viridis',digits=3,numbers=True):
    x=arr(x)
    im=ax.imshow(x,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title);ax.set_xticks(range(x.shape[1]));ax.set_yticks(range(x.shape[0]))
    if numbers:
        norm=im.norm
        for (i,j),v in np.ndenumerate(x):
            # Choose text against the actual colormap brightness.
            rgba=im.cmap(norm(v));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,format(v,f'.{digits}g'),ha='center',va='center',color='black' if lum>.48 else 'white',fontsize=9)
    return im

def bars(ax,values,labels,title,ylabel='',color=BLUE):
    x=np.arange(len(values));ax.bar(x,values,color=color)
    ax.set_xticks(x,labels);ax.set_title(title);ax.set_ylabel(ylabel)
    lo=min(0,min(values,default=0));hi=max(0,max(values,default=0));span=max(hi-lo,.01)
    rotate=len(values)>12 or (len(values)>6 and max(len(format(v,'.5g')) for v in values)>5)
    ax.set_ylim(lo-(.25 if rotate else .16)*span,hi+(.3 if rotate else .2)*span)
    for i,v in enumerate(values):ax.text(i,v+(.025*span if v>=0 else -.025*span),format(v,'.5g'),ha='center',va='bottom' if v>=0 else 'top',fontsize=8 if rotate else 9,rotation=90 if rotate else 0)
    ax.axhline(0,color='#c8ccd3',lw=.7)

def build(result,output_dir,data=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    def group(n):return next(v for v in result['groups'].values() if v['id']==n)
    def o(n):return group(n)['outputs']
    def i(n):return group(n)['inputs']
    manifest=[]
    def save(n,fig,title,caption,groups,lesson):
        filename=f'math-{n:02d}.png'
        fig.savefig(out/filename,dpi=145,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)
        from PIL import Image
        with Image.open(out/filename) as im:w,h=im.size
        manifest.append({'number':n,'filename':filename,'title':title,'caption':caption,'groups':groups,'lesson':lesson,'width':w,'height':h})

    # 01: exact candidate counts.
    q=o(1)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    labels=['Small-grid boxes','Lecture-grid boxes','Nonempty summaries','Label sequences','Rankings']
    vals=[q[k] for k in ['small_box_count','lecture_box_count','nonempty_summaries','label_sequences','rankings']]
    ax.bar(range(5),vals,color=[BLUE,BLUE,GREEN,ORANGE,GRAY]);ax.set_yscale('log')
    ax.set_xticks(range(5),labels,rotation=10);ax.set_ylabel('Count (log scale)');ax.set_title('Enumerating the output space')
    for j,v in enumerate(vals):ax.text(j,v*1.12,str(v),ha='center')
    ax.set_ylim(.7,max(vals)*2)
    save(1,fig,'輸出空間的大小由組合規則決定','每根柱由第 1 組當次維度計算。縱軸採對數刻度；數字是候選總數，摘要排除空集合。',[1],'introduction')

    # 02: coordinate boxes and common [0,1] overlap.
    q=o(2);a=i(2);fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    colors=plt.cm.tab10(np.linspace(0,1,len(a['boxes'])))
    for j,b in enumerate(a['boxes']):
        x0,y0,x1,y1=b
        axes[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=colors[j],lw=2,label=f'box {j}: score {a["scores"][j]:g}'))
    bs=arr(a['boxes']);axes[0].set_xlim(bs[:,0].min()-.15,bs[:,2].max()+.15);axes[0].set_ylim(bs[:,3].max()+.15,bs[:,1].min()-.15)
    axes[0].set_aspect('equal');axes[0].set_title('Six candidate boxes');axes[0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.16),ncol=2)
    im=heat(axes[1],q['IoU_matrix'],'Pairwise IoU',vmin=0,vmax=1)
    fig.colorbar(im,ax=axes[1],label='IoU')
    save(2,fig,'候選框的位置與交聯比','框以 [x0,y0,x1,y1) 表示連續面積；右圖同時列出全部兩兩 IoU，色階固定 0–1。NMS 的選取、移除順序與每次比較值保留於第 2 組表格。',[2],'introduction')

    # 03: every summary and every ranking.
    q=o(3);r=o(4);fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    rows=q['candidates']
    for ok,color,label in [(False,GRAY,'Infeasible'),(True,BLUE,'Feasible')]:
        sub=[x for x in rows if x['feasible']==ok]
        axes[0].scatter([x['length'] for x in sub],[x['score'] for x in sub],color=color,label=label,alpha=.7)
    b=q['best'];axes[0].scatter([b['length']],[b['score']],marker='*',s=180,color=ORANGE,label='Selected')
    axes[0].axvline(i(3)['budget'],ls='--',color=RED,label='Length budget');axes[0].set(xlabel='Total length',ylabel='Summary score',title='All summary subsets')
    axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.18),ncol=2)
    labels=[' > '.join(x['document_ids']) for x in r['candidates']]
    bars(axes[1],[x['score'] for x in r['candidates']],list(range(len(labels))),'All document rankings','Score')
    axes[1].set_xticks(range(len(labels)),labels,rotation=40,ha='right',fontsize=8)
    save(3,fig,'摘要預算與排名分數都要對完整候選計算','左圖包含空集合和超預算集合並標為不可行；星號是可行集合中的最高分。右圖列出文件的全部排列，文件編號本身不參與加權得分。',[3,4],'introduction')

    # 04: temperature and negative distance.
    q=o(5);r=o(6);fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for row in q['temperatures']:axes[0].plot(range(len(row['probabilities'])),row['probabilities'],'o-',label='T='+format(row['temperature'],'g'))
    axes[0].set(ylim=(0,1),xlabel='Candidate',ylabel='Probability',title='Softmax temperatures');axes[0].set_xticks(range(len(q['conditional'])));axes[0].legend()
    xs=np.arange(len(r['scores']))
    axes[1].bar(xs-.18,r['scores'],.36,label='Negative squared distance',color=BLUE)
    axes[1].bar(xs+.18,r['equivalent_scores'],.36,label='Expanded expression',color=ORANGE)
    axes[1].set(title='One-hot target score',xlabel='Class',ylabel='Score');axes[1].set_xticks(xs);axes[1].legend(loc='upper left',bbox_to_anchor=(0,-.18),fontsize=9)
    save(4,fig,'機率溫度與負平方距離的分類排序','左圖各溫度共用 0–1 機率軸。右圖逐類並列直接距離與 −1+2N_k−||N||² 展開式；兩根柱相同，排序與 N_k 相同。',[5,6],'introduction')

    # 05: candidate network.
    q=o(7);fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
    heat(axes[0],q['input_matrix'],'[x0, x1, y feature]',digits=4)
    heat(axes[1],q['hidden'],'tanh hidden states',vmin=-1,vmax=1,cmap='coolwarm',digits=4)
    bars(axes[2],q['scores'],range(len(q['scores'])),'Candidate scores','F(x,y)')
    save(5,fig,'把候選輸出也送進分數網路','每一列對應一個候選；網路共用同一份 W、b、v、c。完整 11 座標的分數梯度與輸入梯度列在第 7 組。',[7],'introduction')

    # 06: HMM posterior plus EM parameters, all probabilities share 0..1.
    q=o(8);r=o(9);fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    bars(axes[0,0],q['path_posterior'],[''.join(map(str,x['states'])) for x in q['paths']],'All path posteriors','Probability')
    axes[0,0].set_ylim(0,1)
    heat(axes[1,0],q['gamma'],'State marginal at each frame',vmin=0,vmax=1)
    for col,key in [(1,'A'),(2,'B')]:
        heat(axes[0,col],i(8)[key],key+' before EM',vmin=0,vmax=1,digits=4)
        im=heat(axes[1,col],r['after_model'][key],key+' after EM',vmin=0,vmax=1,digits=4)
    fig.colorbar(im,ax=list(axes[:,1:].flat),label='Probability',shrink=.8)
    fig.suptitle('Observed-sequence likelihood: '+format(r['before_likelihood'],'.8g')+' -> '+format(r['after_likelihood'],'.8g'))
    save(6,fig,'HMM 對全部路徑加總，再以責任值更新參數','柱圖與所有機率矩陣均採 0–1 範圍。EM 的轉移分母只累加有下一格的時刻；發射分母包含全部觀察時刻。標題使用當次輸入重算的觀察序列 likelihood。',[8,9],'introduction')

    # 07: explicit region merge states.
    q=o(10);grid=np.array(i(10)['primary']['label_grid']);states=[grid.copy()];titles=['Initial regions']
    for row in q['primary']['trace']:
        new=grid.copy()
        for y,x in row['merged']['pixels']:new[y,x]=row['merged']['id']
        grid=new;states.append(grid.copy())
        selected=row['all_adjacent_pairs'][row['selected_index']]
        titles.append('Merge '+str(selected['pair'])+'\nsimilarity='+format(selected['similarity'],'.6g'))
    fig,axes=plt.subplots(1,len(states),figsize=(12,3.5),layout='constrained')
    for ax,state,title in zip(np.ravel(axes),states,titles):
        ax.imshow(state,cmap='tab10',vmin=0,vmax=max(x['id'] for x in q['primary']['regions']))
        for region in np.unique(state):
            yy,xx=np.where(state==region);pick=int(np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2));ax.text(xx[pick],yy[pick],str(region),ha='center',va='center',weight='bold',fontsize=13,color='white',bbox=dict(fc='black',alpha=.5,ec='none',pad=1))
        ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    save(7,fig,'四個初始區域的逐次合併','每輪只比較相鄰區域；選中後重算新區域的面積、外接框與加權直方圖。保留初始及所有中間區域，因此這個小例子共有七個區域候選。',[10],'introduction')

    # 08: proposal coverage definitions.
    q=o(11);rows=q['prefix_evaluations'];fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    im=heat(axes[0],q['IoU_matrix'],'Ground-truth objects x proposals',vmin=0,vmax=1);fig.colorbar(im,ax=axes[0],label='IoU')
    for key,label in [('MABO','Mean over classes'),('pooled_object_ABO','Mean over objects'),('recall_strictly_above_threshold','Recall above IoU threshold')]:
        axes[1].plot([r['proposals'] for r in rows],[r[key] for r in rows],'o-',label=label)
    axes[1].set(xlabel='Proposal prefix size',ylabel='Overlap / recall',ylim=(0,1.03),title='Coverage as proposals are added')
    axes[1].legend(loc='upper left',bbox_to_anchor=(0,-.18),fontsize=9)
    save(8,fig,'逐類平均與逐物件平均採不同權重','左圖使用全部 IoU；右圖逐次擴大 proposal 前綴。MABO 先在各類別內平均，再對類別平均；recall 依輸入的嚴格大於 IoU 門檻判斷。',[11],'introduction')

    # 09: normalized negative phase.
    q=o(12);fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    bars(axes[0],i(12)['E'],range(len(i(12)['E'])),'Candidate energies','Energy')
    axes[1].bar(np.arange(len(q['probabilities']))-.18,q['probabilities'],.36,label='Current',color=BLUE)
    axes[1].bar(np.arange(len(q['probabilities']))+.18,q['collapsed_probabilities'],.36,label='All energies zero',color=ORANGE)
    axes[1].set(ylim=(0,1),title='Normalized probabilities',xlabel='Candidate');axes[1].legend()
    x=np.arange(len(q['nll_gradient_by_energy']))
    axes[2].bar(x-.18,q['nll_gradient_by_energy'],.36,label='NLL',color=BLUE)
    axes[2].bar(x+.18,q['positive_squared_gradient'],.36,label='Positive energy squared',color=ORANGE)
    axes[2].axhline(0,color=GRAY,lw=.7);axes[2].set(title='Derivative with respect to energy',xlabel='Candidate');axes[2].legend(loc='upper left',bbox_to_anchor=(0,-.18))
    save(9,fig,'負相期望讓錯誤候選參與學習','NLL 對各能量的梯度包含 gold 項與全部候選的機率期望。把所有能量設成零會讓正例能量平方歸零，正規化後各候選則成為均勻分布。',[12],'introduction')

    # 10: full chain score and Viterbi recurrence.
    q=o(14);r=o(13);fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    labels=[''.join(map(str,x['labels'])) for x in r['candidates']]
    bars(axes[0],q['scores'],labels,'All complete paths','Score')
    lim=(min(np.min(q['unary']),np.min(q['dp'])),max(np.max(q['unary']),np.max(q['dp'])))
    heat(axes[1],q['unary'],'Unary contributions',vmin=lim[0],vmax=lim[1],digits=4)
    im=heat(axes[2],q['dp'],'Viterbi prefix maxima',vmin=lim[0],vmax=lim[1],digits=4)
    fig.colorbar(im,ax=list(axes[1:]),label='Score')
    save(10,fig,'完整路徑分數與 Viterbi 的每格最佳前綴','左圖列出全部八條路徑，右圖的每格仍保留對應前驅於表格。最後比較時加上 end 分數，沿前驅重建整條路徑。',[13,14],'linear')

    # 11: exact node and edge marginals.
    q=o(15);edges=q['edge_marginal'];fig,axes=plt.subplots(1,1+len(edges),figsize=(11,3.8),layout='constrained')
    heat(axes[0],q['node_marginal'],'Node marginals',vmin=0,vmax=1,digits=4)
    for t,edge in enumerate(edges):
        im=heat(axes[t+1],edge,f'Edge {t} -> {t+1}',vmin=0,vmax=1,digits=4)
        axes[t+1].set(xlabel='Current label',ylabel='Previous label')
    fig.colorbar(im,ax=list(axes),label='Probability');axes[0].set(xlabel='Label',ylabel='Time')
    save(11,fig,'對路徑求和得到節點與邊的邊際','全部矩陣共用 0–1 色階。節點每個時刻的列和為 1；每條邊的整個二維矩陣和為 1。預期特徵由相同路徑機率加權而得。',[15,42],'linear')

    # 12: mistake versus actual movement.
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,n,title in zip(axes,[17,18,19],['Separable examples','Conflicting examples','Identical features']):
        q=o(n);tr=q['trace'];xs=np.arange(1,len(tr)+1)
        ax.step(xs,np.cumsum([r['mistake'] for r in tr]),where='post',label='Mistakes',color=BLUE)
        ax.step(xs,np.cumsum([r['nonzero_change'] for r in tr]),where='post',label='Nonzero changes',color=ORANGE,ls='--',marker='o',ms=3)
        ax.set(xlabel='Presentation',ylabel='Cumulative count',title=title,ylim=(-.3,max(len(o(t)['trace']) for t in [17,18,19])+.5));ax.legend(fontsize=8)
    save(12,fig,'錯誤預測與非零參數變動分開計數','可分、矛盾標籤與特徵碰撞三種資料各自完整呈現。預測錯誤但 gold 與錯誤候選特徵相同時，差向量為零，參數留在原位置。',[16,17,18,19],'linear')

    # 13: finite-sample bound is not monotonic cosine.
    q=o(20);r=o(21);fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    xs=[x['update'] for x in q['updates']]
    axes[0].plot(xs,[x['cosine'] for x in q['updates']],'o-',label='Actual cosine',color=BLUE)
    axes[0].plot(xs,[x['lower_bound'] for x in q['updates']],'s--',label='Proved lower bound',color=ORANGE)
    axes[0].set(ylim=(0,1),xlabel='Update',ylabel='Cosine',title='The cosine can decrease');axes[0].set_xticks(xs);axes[0].legend()
    tr=r['proof_updates'];xs=np.arange(1,len(tr)+1)
    axes[1].plot(xs,[x['after_norm_squared'] for x in tr],'o-',label='Squared norm',color=BLUE)
    axes[1].plot(xs,xs*r['R_squared'],'s--',label='k R^2',color=ORANGE)
    axes[1].set(xlabel='Mistake update',ylabel='Squared norm',title='Squared norm and its bound');axes[1].legend()
    save(13,fig,'收斂證明使用累積下界，夾角可在某一步變差','左圖完整保存兩個實際更新與證明下界；右圖用第 21 組每次非零更新重建平方範數。把特徵整體縮放，R 與 margin 同比例改變，R²/δ² 保持相同。',[20,21],'linear')

    # 14: beam search versus exact DP.
    q=o(22);fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    heat(axes[0],q['exact']['unary'],'Unary scores',digits=4)
    vals=[q['exact']['best_score']]+[x['best']['score'] for x in q['beams']]
    labs=['Viterbi\n'+''.join(map(str,q['exact']['best_path']))]+['Beam '+str(x['width'])+'\n'+''.join(map(str,x['best']['labels'])) for x in q['beams']]
    bars(axes[1],vals,labs,'Complete score of retained path','Score')
    save(14,fig,'候選前綴太早刪除會錯過最後的高分路徑','同一份 unary、transition、start 和 end 分數交給 Viterbi 與指定 beam width；圖中比較各演算法最後保留的完整路徑，全部展開與保留紀錄列於第 22 組。',[22],'linear')

    # 15: admissible branch-and-bound.
    q=o(23);pix=i(23)['pixel_scores'];fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    mx=float(np.max(np.abs(pix)));im=heat(axes[0],pix,'Pixel scores and best rectangle',vmin=-mx,vmax=mx,cmap='coolwarm',digits=3)
    x0,y0,x1,y1=q['best_box'];axes[0].add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,ec='black',lw=3))
    nodes=q['nodes'];xs=[x['node'] for x in nodes]
    axes[1].plot(xs,[x['upper_bound'] for x in nodes],'o-',label='Admissible upper bound',color=BLUE,ms=3)
    axes[1].plot(xs,[x['audit_exact_max'] for x in nodes],'s--',label='Subtree exact max (post-hoc audit)',color=ORANGE,ms=3)
    axes[1].set(xlabel='Search node',ylabel='Rectangle score',title='Leaf evaluations: '+str(q['evaluated_count'])+' / '+str(len(q['boxes'])))
    axes[1].legend(loc='upper left',bbox_to_anchor=(0,-.18),fontsize=8)
    save(15,fig,'分枝限界先用上界排除整群矩形','正像素取候選聯集，負像素只取所有候選必含的交集，合成可容許上界。橘線是搜尋完成後才算的精確子樹最大值，用於對照上界；搜尋決策使用藍線與 incumbent。',[23],'linear')

    # 16: original boxes and both rescalings.
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    a=i(26);q=o(26);xs=np.arange(len(a['candidate_losses']))
    axes[0].bar(xs-.18,q['derived_raw_scores'],.36,label='Raw score',color=BLUE)
    axes[0].bar(xs+.18,a['candidate_augmented_scores'],.36,label='Score + task loss',color=ORANGE)
    axes[0].set(title='Lecture boxes',xlabel='Box index',ylabel='Score');axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.18),fontsize=8)
    for ax,n,title in [(axes[1],27,'Margin rescaling'),(axes[2],28,'Slack rescaling')]:
        q=o(n);bars(ax,q['candidate_values'],range(len(q['candidate_values'])),title,'Candidate objective')
        ax.set_xlabel('Selected: '+str(q['oracle']))
    comp=arr(o(27)['candidate_values']+o(28)['candidate_values']);low=min(0,float(comp.min()));high=max(0,float(comp.max()));span=max(high-low,.01)
    for ax in axes[1:]:ax.set_ylim(low-.16*span,high+.2*span)
    save(16,fig,'加入任務損失後，最高分候選可能改變','左圖保留原課六個框的 loss 與加損失分數，由兩者相減得到原分數；原頁沒有 gold 分數。右兩圖採同一組新增教學輸入，分別計算 margin 與 slack rescaling。',[25,26,27,28],'svm')

    # 17: distinguish surrogate and task error, and stochastic coefficients.
    q=o(29);r=o(31);fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    rows=q['cases']
    x=np.arange(len(rows));axes[0].bar(x-.18,[a['hinge']['hinge'] for a in rows],.36,label='Hinge',color=BLUE)
    axes[0].bar(x+.18,[a['task_loss'] for a in rows],.36,label='Task loss',color=ORANGE)
    axes[0].set(title='Two parameter settings',xlabel='Setting',ylabel='Loss');axes[0].set_xticks(x);axes[0].legend()
    gs=arr(r['sum_objective_single_sample_estimators'])
    seen=[]
    for j,g in enumerate(gs):
        if j in seen:continue
        equal=[k for k,v in enumerate(gs) if np.array_equal(g,v)];seen.extend(equal)
        axes[1].quiver(0,0,*g,angles='xy',scale_units='xy',scale=1,color=plt.cm.tab10(j),label='sample '+', '.join(map(str,equal)),width=.008)
    full=arr(r['full_sum_gradient']);axes[1].plot(full[0],full[1],'k*',ms=13,label='Mean = full gradient')
    bound=max(1,np.max(np.abs(gs))*1.2);axes[1].set(xlim=(-bound,bound),ylim=(-bound,bound),aspect='equal',xlabel='Gradient coordinate 0',ylabel='Gradient coordinate 1',title='Unbiased sum-objective estimators')
    axes[1].axhline(0,color=GRAY,lw=.5);axes[1].axvline(0,color=GRAY,lw=.5);axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
    save(17,fig,'同一參數下的上界與抽樣梯度係數','左圖是 hinge 下降而任務損失上升的明列反例。右圖每支箭頭是總和目標的一筆抽樣估計 w+NCg_i；星號是等機率平均，與完整目標梯度相同。',[29,30,31],'svm')

    # 18: CP objective trace, weights, full constraint dual.
    q=o(33);r=o(32);tr=q['trace'];fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    axes[0].plot([x['round'] for x in tr],[x['solution']['primal'] for x in tr],'o-',label='Restricted QP',color=BLUE)
    axes[0].plot([x['round'] for x in tr],[x['full_objective'] for x in tr],'s--',label='Full objective at current w',color=ORANGE)
    axes[0].set(title='Constraint generation',xlabel='Round',ylabel='Objective');axes[0].legend(fontsize=8)
    ws=arr([x['solution']['w'] for x in tr]);axes[1].plot(ws[:,0],ws[:,1],'o-',color=BLUE)
    for j,v in enumerate(ws):axes[1].annotate(str(j),v,xytext=(4,5),textcoords='offset points')
    axes[1].set(title='Weight trajectory',xlabel='w0',ylabel='w1')
    bars(axes[2],r['solution']['alpha'],range(len(r['solution']['alpha'])),'Full-constraint dual multipliers','alpha')
    save(18,fig,'限制平面法逐輪接近全部限制的解','藍線是當輪 working set 的受限 QP 最小值，橘線將當輪 w 放回完整目標後重算。所有加入的 constraint、oracle、slack、乘數與 KKT 殘差都逐輪保留。',[32,33],'svm')

    # 19: tolerance bounds and one-slack factorization.
    rows=o(35)['runs'];q=o(46);fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    x=np.arange(len(rows));actual=[a['full_minus_optimal'] for a in rows];bound=[a['bound_C_N_epsilon'] for a in rows]
    axes[0].bar(x-.18,actual,.36,color=BLUE,label='Full objective - optimum')
    axes[0].bar(x+.18,bound,.36,color=ORANGE,label='C N epsilon')
    axes[0].set_xticks(x,[format(a['epsilon'],'.3g') for a in rows]);axes[0].set(title='Approximate stopping guarantee',xlabel='epsilon',ylabel='Objective difference');axes[0].legend(fontsize=8)
    rows2=q['all_tuples'];scores=[a['violation_without_slack'] for a in rows2]
    bars(axes[1],scores,range(len(scores)),'All one-slack tuples','Separation value')
    axes[1].set_xlabel('Tuple index');axes[1].tick_params(axis='x',labelsize=7)
    save(19,fig,'容差界與 one-slack 的整批候選','左圖直接比較停止點的完整目標差與 C·N·ε；浮點殘差保留於表格。右圖枚舉全部 tuple，逐筆 oracle 所組成的 tuple 達到同一最大值。one-slack 使用平均特徵與平均 loss，C_one=N·C。',[34,35,46],'svm')

    # 20: diverse candidates and kink.
    q=o(36);r=o(39);fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    labels=[''.join(map(str,v)) for v in q['sequences']]
    bars(axes[0],q['loss_augmented_scores'],labels,'Diversity-constrained additional cuts','Loss-augmented score',color=[ORANGE if j in q['selected'] else BLUE for j in range(len(labels))])
    axes[0].set_xlabel('Selected indices: '+', '.join(map(str,q['selected'])))
    rows=r['evaluations'];xs=[v['w'] for v in rows]
    terms=arr([v['candidate_values'] for v in rows])
    for j in range(terms.shape[1]):axes[1].plot(xs,terms[:,j],'--',label='Candidate '+str(j),alpha=.7)
    axes[1].plot(xs,[v['hinge'] for v in rows],'k-o',label='Maximum',lw=2);axes[1].axvline(r['tie_weight'],color=GRAY,lw=.8)
    axes[1].set(title='Two active affine pieces at a kink',xlabel='w',ylabel='Value');axes[1].legend(fontsize=8)
    save(20,fig,'保留最違反解，再觀察多樣候選與折角','左圖是明列 Hamming 距離條件的新增教學例；第一次選取完整空間最高分，後續才限制與已選路徑的距離。右圖折角的次梯度是活躍梯度的凸組合。',[36,38,39],'svm')

    # 21: complete neural gradient aggregation.
    a=o(40);b=o(43);c=o(41);fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    x=np.arange(len(a['gradient']))
    axes[0].bar(x-.18,a['gradient'],.36,label='Maximum hinge',color=BLUE)
    axes[0].bar(x+.18,b['gradient'],.36,label='Sum of hinges',color=ORANGE)
    axes[0].set(title='11-parameter gradient',xlabel='Parameter coordinate',ylabel='Derivative');axes[0].set_xticks(x);axes[0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.18))
    bars(axes[1],c['candidate_hinge'],[''.join(map(str,v['labels'])) for v in c['chain']['candidates']],'Neural chain candidates','Hinge value')
    bars(axes[2],c['gradient'],range(len(c['gradient'])),'18-parameter regularized gradient','Derivative');axes[2].tick_params(axis='x',labelsize=7)
    save(21,fig,'最大 hinge、逐候選總和與整條鏈的反傳','左圖在同一份候選網路上比較兩種聚合。中、右圖把線性鏈分數接回 tanh 特徵網路，完整傳回 18 個參數；這個可重算例子的訓練範圍在題面明列。',[40,41,43],'svm')

    # 22: CRF Hessian covariance.
    q=o(42);fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    H=arr(q['nll_hessian']);m=np.max(np.abs(H));im=heat(axes[0],H,'CRF feature covariance / Hessian',vmin=-m,vmax=m,cmap='coolwarm',numbers=False)
    fig.colorbar(im,ax=axes[0],label='Covariance')
    x=np.arange(len(q['nll_gradient']))
    axes[1].bar(x-.18,q['nll_gradient'],.36,label='Expected feature - gold feature',color=BLUE)
    axes[1].bar(x+.18,q['five_point_gradient'],.36,label='Five-point finite difference',color=ORANGE)
    axes[1].set(title='All 12 gradient coordinates',xlabel='Parameter',ylabel='Derivative');axes[1].set_xticks(x);axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.15))
    save(22,fig,'CRF 的曲率是同一分布下的特徵共變異','左圖保留 12×12 Hessian 的正負關係，全部精確數值與五點差分在表格。右圖逐座標比較解析梯度與差分；特徵、gold 與配分函數都使用當次鏈模型。',[42],'svm')

    # 23: latent alignment selection.
    q=o(44);fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    rows=q['before']['candidates'];lab=[''.join(map(str,v['words']))+'|'+str(v['boundary']) for v in rows]
    x=np.arange(len(rows))
    axes[0].plot(x,[v['score'] for v in rows],'o-',label='Original weights',color=BLUE)
    axes[0].plot(x,[v['score'] for v in q['alternative']['candidates']],'s--',label='Alternative weights',color=ORANGE)
    axes[0].set_xticks(x,lab,rotation=45,ha='right');axes[0].set(title='Words and latent boundary',ylabel='Score');axes[0].legend(fontsize=8)
    rows=q['before']['per_word_sequence'];x=np.arange(len(rows))
    axes[1].bar(x-.18,[r['max_score'] for r in rows],.36,label='Max over boundary',color=BLUE)
    axes[1].bar(x+.18,[r['logsumexp_score'] for r in rows],.36,label='Log-sum-exp over boundary',color=ORANGE)
    axes[1].set_xticks(x,[''.join(map(str,r['words'])) for r in rows]);axes[1].set(title='Two different aggregation rules',ylabel='Score');axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.18))
    save(23,fig,'固定生成模型後，判別權重仍會改變潛在切點','橫軸依 words|boundary 列出所有候選；兩組判別權重共用同一份生成式機率與觀察。右圖分別取最大值與 log-sum-exp，保留兩種推論目標的數值。',[44,45],'svm')

    # 24: source arithmetic without merging experimental protocols.
    q=o(47);r=o(48);fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    rows=q['divmcuts_changes']
    vals=[x['relative_decrease_percent'] for x in rows]
    bars(axes[0],vals,[x['name'].replace('_','\n') for x in rows],'DivMCuts: stated comparison pairs','Relative decrease (%)')
    axes[0].tick_params(axis='x',labelsize=8)
    rows=r['comparisons'];names=[x['name'] for x in rows];values=[x['improvement_percentage_points'] for x in rows]
    axes[1].barh(np.arange(len(rows)),values,color=[BLUE if x['metric_kind']=='error' else ORANGE for x in rows])
    axes[1].set_yticks(range(len(rows)),names,fontsize=7);axes[1].invert_yaxis();axes[1].set(xlabel='Improvement (percentage points)',title='ASR: source-specific comparison pairs')
    for j,v in enumerate(values):axes[1].text(v+.025,j,format(v,'.4g'),va='center',fontsize=8)
    axes[1].set_xlim(0,max(values)*1.2)
    save(24,fig,'每個改善值都保留自己的原表分母與條件','左圖逐對計算 DivMCuts 原表的相對減幅；右圖逐對列出 ASR 的百分點改善，橘色是 accuracy 提升，藍色是 error 降低。每列資料集、特徵與更新範圍在第 47、48 組完整來源表中分別列出，圖中不跨列加總。',[47,48],'svm')

    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return manifest
