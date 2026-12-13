"""Figures from the saved DST training run and the accompanying arithmetic."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from dialogue_state_tracking2020 import DEFAULT_OUT,LABELS,SLOTS
from dialogue_state_tracking2020_mechanisms import run as mechanisms_run

FIG=Path('assets/experiments/dialogue-state-tracking-2020')
font=Path('C:/Windows/Fonts/msjh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':12,'axes.titlesize':16,'axes.labelsize':12,'figure.facecolor':'#fbfaf6','axes.facecolor':'#fbfaf6','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'#fbfaf6','axes.unicode_minus':False})
BLUE='#245b79';RED='#c75642';GREEN='#3a8071';GOLD='#bc8c30'

def save(fig,name,caption,manifest):
    fig.savefig(FIG/(name+'.png'),dpi=100,bbox_inches='tight')
    plt.close(fig)
    from PIL import Image
    with Image.open(FIG/(name+'.png')) as im:w,h=im.size
    manifest.append(dict(path=(FIG/(name+'.png')).as_posix(),width=w,height=h,caption=caption))

def run(output=DEFAULT_OUT):
    output=Path(output);FIG.mkdir(parents=True,exist_ok=True)
    r=json.loads((output/'results.json').read_text(encoding='utf-8'))
    m=json.loads((output/'mechanisms.json').read_text(encoding='utf-8')) if (output/'mechanisms.json').exists() else mechanisms_run(output)
    manifest=[]
    fig,ax=plt.subplots(figsize=(12.2,5.8),layout='constrained')
    for mode,label,color in [('turn_only','只讀當輪',RED),('state_context','當輪＋舊狀態',BLUE)]:
        tr=json.loads((output/(mode+'-training.json')).read_text(encoding='utf-8'))['trace']
        ax.plot([a['step'] for a in tr],[a['loss'] for a in tr],label=label,color=color)
    ax.set(yscale='log',xlabel='參數更新次數',ylabel='訓練 loss（對數軸）',title='兩條訓練曲線都很低，能讀到的資訊仍不同')
    ax.set_yticks([.0001,.001,.01,.1,1,10],labels=['0.0001','0.001','0.01','0.1','1','10']);ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend();ax.grid(alpha=.2)
    save(fig,'01-training','相同初始化、600 次更新；複製不到的答案不計 span loss。',manifest)

    fig,ax=plt.subplots(figsize=(12.2,5.8),layout='constrained')
    lines=[('turn_only-test-teacher','當輪／提供正確前態',RED,'--'),('turn_only-test-rollout','當輪／沿用模型前態',RED,'-'),
           ('state_context-test-rollout','舊狀態／沿用模型前態',BLUE,'-'),('state_context-test-rollout-reverse','倒序舊狀態／沿用模型前態',GOLD,'-')]
    for k,l,c,ls in lines:ax.plot(range(1,7),np.array(r['metrics'][k]['joint_by_turn'])*100,'o',color=c,linestyle=ls,label=l,linewidth=2)
    ax.set(xticks=range(1,7),xticklabels=['訂旅館','改日期','訂餐廳','車到餐廳','改去旅館','改晚數價位'],ylim=(-5,108),ylabel='整輪六個欄位全對（%）',title='錯誤出現在哪一輪，又留了多久？')
    ax.legend(loc='center left',bbox_to_anchor=(.04,.48),fontsize=11);ax.grid(axis='y',alpha=.2)
    save(fig,'02-turn-results','每點24段測試對話；當輪模型的錯誤目的地在第六輪被KEEP留下。',manifest)

    fig,axes=plt.subplots(1,2,figsize=(12.2,5.6),layout='constrained')
    for ax,k,title in zip(axes,['state_context-test-rollout','state_context-test-rollout-reverse'],['正常欄位順序','舊狀態欄位倒序']):
        cm=np.array(r['metrics'][k]['gate_confusion'])
        ax.imshow(cm,cmap='Blues',vmin=0,vmax=624)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>300 else '#24333e',fontsize=17)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['KEEP','DONTCARE','COPY'],yticklabels=['KEEP','DONTCARE','COPY'],xlabel='模型輸出',ylabel='以正確前態定義的目標',title=title)
    fig.suptitle('倒序影響了「要不要更新」這一步')
    save(fig,'03-gates','混淆矩陣的目標依資料中的正確前態定義；rollout輸入則用模型前態。',manifest)

    a=m['actual_forward'];context=a['context'];n=len(context);chunk=32;count=math.ceil(n/chunk)
    fig,axes=plt.subplots(count,1,figsize=(15.4,2.2*count+1.2),layout='constrained')
    axes=np.atleast_1d(axes)
    matrix=np.array([a['attention'],a['start_probabilities'],a['end_probabilities']])
    vmax=1.0
    for block,ax in enumerate(axes):
        lo=block*chunk;hi=min(n,lo+chunk);part=matrix[:,lo:hi]
        heat=ax.imshow(part,aspect='auto',cmap='YlGnBu',vmin=0,vmax=vmax)
        ax.set(yticks=range(3),yticklabels=['gate注意力','span起點','span終點'],xticks=range(hi-lo),
               xticklabels=[('換行' if context[i]=='\n' else context[i])+'\n'+str(i) for i in range(lo,hi)])
        ax.tick_params(axis='x',labelsize=10);ax.set_xlim(-.5,hi-lo-.5)
        for row,pos in [(1,a['span'][0]),(2,a['span'][1])]:
            if lo<=pos<hi:ax.add_patch(Rectangle((pos-lo-.5,row-.5),1,1,fill=False,edgecolor=RED,linewidth=2))
    colorbar=fig.colorbar(heat,ax=list(axes),fraction=.018,pad=.02,aspect=24)
    colorbar.set_label('機率')
    colorbar.set_ticks([0,.2,.4,.6,.8,1])
    fig.suptitle('實際 test-000，第4輪：目的地 = '+a['prediction']+'；索引由0開始')
    save(fig,'04-copy-positions','同一段文字的gate注意力、起點、終點是三組分布。框線標出真正採用的span。',manifest)

    fig,ax=plt.subplots(figsize=(15,6.5),layout='constrained');ax.axis('off')
    keys=['turn_only-test-rollout','state_context-test-rollout','state_context-test-rollout-reverse']
    examples=m['examples']
    def val(v):
        return '未定' if v is None else str(v).replace('\n','換行')
    rows=[]
    for t in range(6):
        normal=examples[keys[1]][t]
        rows.append([str(t+1),val(normal['gold_state']['restaurant.name']),val(normal['gold_state']['taxi.destination'])]+
            [val(examples[k][t]['predicted_state']['taxi.destination'])[:25] for k in keys])
    table=ax.table(cellText=rows,colLabels=['輪','正確餐廳','正確目的地','只讀當輪','舊狀態','倒序舊狀態'],loc='center',cellLoc='center',
        colWidths=[.045,.14,.14,.235,.16,.235])
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.8)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#d4d9d7')
        if i==0:cell.set_facecolor(BLUE);cell.set_text_props(color='white')
        elif j>=3:
            correct=examples[keys[j-3]][i-1]['predicted_state']['taxi.destination']==examples[keys[j-3]][i-1]['gold_state']['taxi.destination']
            cell.set_facecolor('#e4efeb' if correct else '#f8e4dc')
    ax.set_title('test-000：原始預測裡的目的地，逐輪列出',pad=18)
    save(fig,'05-state-trace','三條都是保存的真實預測；長字串在圖中保留前25字，完整值存 predictions.json。',manifest)

    fig,axes=plt.subplots(1,2,figsize=(12.2,5.5),layout='constrained')
    for ax,name,title,joint in zip(axes,['scattered','concentrated'],['每輪各錯一格','五個錯誤集中同一輪'],m['metrics']['joint_correct']):
        arr=np.array(m['metrics'][name]);ax.imshow(arr,cmap=matplotlib.colors.ListedColormap(['#f3d8ce','#e2eee8']),vmin=0,vmax=1)
        for i in range(5):
            for j in range(6):ax.text(j,i,'對' if arr[i,j] else '錯',ha='center',va='center')
        ax.set(xticks=range(6),xticklabels=LABELS,yticks=range(5),yticklabels=range(1,6),ylabel='對話輪次',title=title+'\nslot = 25/30，joint = '+str(joint)+'/5')
    save(fig,'06-slot-versus-joint','人工設計的30格例子，展示錯誤分布對JGA的影響。',manifest)

    p=m['pointer'];words=list(p['mixture']);x=np.arange(len(words));fig,ax=plt.subplots(figsize=(12.8,5.8),layout='constrained')
    for dx,key,label,c in [(-.25,'vocabulary','詞表分布',GOLD),(0,'history','歷史複製分布',BLUE),(.25,'mixture','0.25詞表＋0.75複製',GREEN)]:
        values=[p[key].get(w,0) for w in words];ax.bar(x+dx,values,.24,label=label,color=c)
    ax.set(xticks=x,xticklabels=words,ylabel='機率',ylim=(0,.8),title='手算：重複出現的「松湖旅店」先合併複製機率')
    ax.legend();ax.grid(axis='y',alpha=.2)
    save(fig,'07-pointer-mixture','兩次松湖旅店attention各0.2，先加成0.4，再與詞表0.2混合成0.35。',manifest)

    fig,axes=plt.subplots(1,2,figsize=(13,5.9),layout='constrained')
    for ax,mode,title in zip(axes,['turn_only','state_context'],['只讀當輪','當輪＋舊狀態']):
        x=np.arange(3)
        for offset,protocol,label,c in [(-.18,'teacher','提供正確前態',BLUE),(.18,'rollout','沿用模型前態',RED)]:
            vals=[100*r['metrics'][mode+'-test-'+protocol+s]['joint_accuracy'] for s in ['','-wording','-reverse']]
            bars=ax.bar(x+offset,vals,.35,label=label,color=c)
            ax.bar_label(bars,labels=[f'{v:.1f}%' for v in vals],padding=4,fontsize=11)
        ax.set(xticks=x,xticklabels=['原句／原順序','換指代句','舊狀態倒序'],ylim=(0,119),ylabel='整輪正確率（%）',title=title);ax.legend(fontsize=10,loc='upper center')
    fig.suptitle('固定權重：語句換法與欄位換序，得到不同結果')
    save(fig,'08-input-changes','所有條件都是相同24段測試對話；新指代句和倒序都沒有未見字元。',manifest)

    sp=m['span'];pr=np.array(sp['products']);legal=np.array(sp['legal']);fig,ax=plt.subplots(figsize=(8.5,6.5),layout='constrained')
    ax.imshow(np.where(legal,pr,np.nan),cmap='Blues',vmin=0,vmax=.33)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f'{pr[i,j]:.3f}'+('' if legal[i,j] else '\n終點在前'),ha='center',va='center',fontsize=16,color='#23333c')
            if not legal[i,j]:ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor='#dededb',alpha=.5))
    ax.add_patch(Rectangle((sp['legal_end']-.5,sp['legal_start']-.5),1,1,fill=False,edgecolor=RED,linewidth=3))
    ax.set(xticks=range(3),yticks=range(3),xticklabels=['1','2','3'],yticklabels=['1','2','3'],xlabel='終點位置（此圖由1起算）',ylabel='起點位置',title='手算：各自最大的起終點，可能湊不成合法片段')
    save(fig,'09-legal-span','獨立最大值是起點2、終點1；限制起點≤終點後選2→3，乘積0.21。',manifest)

    g=m['graph'];fig,axes=plt.subplots(1,2,figsize=(12.2,5.5),layout='constrained')
    bars=axes[0].bar(g['node_names'],g['attention'],color=[GOLD,BLUE,GREEN]);axes[0].bar_label(bars,fmt='%.3f',padding=4)
    axes[0].set(ylim=(0,.8),ylabel='注意力',title='手算：問題較接近餐廳節點')
    x=np.arange(2)
    for dx,key,label,c in [(-.25,'context','對話向量',GOLD),(0,'graph_vector','圖讀出向量',BLUE),(.25,'blended','0.75對話＋0.25圖',GREEN)]:
        bars=axes[1].bar(x+dx,g[key],.24,color=c,label=label);axes[1].bar_label(bars,fmt='%.3f',padding=4,fontsize=10)
    axes[1].set(xticks=x,xticklabels=['維度1','維度2'],ylim=(0,1),title='圖訊息經gate混入對話');axes[1].legend(fontsize=10)
    fig.suptitle('自訂二維例子：看懂動態圖怎麼把舊值送進這一輪')
    save(fig,'10-graph-readout','這張圖使用明列的三個節點與固定gate=0.25，沒有代入DSTQA的訓練權重。',manifest)
    (output/'figure-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest
if __name__=='__main__':run()
