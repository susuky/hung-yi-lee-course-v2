"""Render the fixed self-supervised TA results; no model updates."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors,patches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter, NullFormatter
from PIL import Image

FONT=font_manager.FontProperties(fname=r'C:\Windows\Fonts\msjh.ttc').get_name()
plt.rcParams.update({'font.family':[FONT,'DejaVu Sans'],'font.size':13,'axes.titlesize':17,
 'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,
 'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,
 'axes.spines.right':False,'axes.unicode_minus':False,'mathtext.fontset':'dejavusans','savefig.facecolor':'white'})
BLUE='#2E6FB5';ORANGE='#D06C2A';TEAL='#23867B';PURPLE='#7D5BA6';RED='#BD4353';GRAY='#64748B'
PAIRCOLORS=[BLUE,ORANGE,TEAL]
NAMES=[
'01-mlm-selected-vs-changed','02-mlm-output-gradient','03-attention-visibility',
'04-bart-corruptions','05-decoder-shift','06-electra-targets',
'07-masked-reconstruction','08-reconstruction-gradient','09-color-temperature',
'10-color-rebalancing','11-conditional-mean','12-jigsaw-offsets','13-permutation-hamming',
'14-rotation-symmetry','15-cpc-scores','16-cpc-gradient','17-finite-infonce',
'18-simclr-pairs','19-simclr-temperature','20-tiny-views','21-tiny-training','22-tiny-final-geometry']
TITLES=[
'選來預測的位置，與實際改字的位置','MLM 的直接輸出梯度',
'GPT、MLM 與排列順序中的可見位置','BART 的五種輸入擾動',
'解碼器向右移一格','ELECTRA 逐位置判斷是否仍是原字',
'只重建遮住的四個像素','重建梯度落在哪些像素','降低溫度後的顏色分布',
'稀有顏色得到較大的權重','平方誤差偏好的條件平均',
'裁圖偏移與十二條實際間距','Hamming 總和與最小距離',
'旋轉角度與圖案的對稱性','CPC 的四個候選分數','CPC 的十七個梯度座標',
'用有限分布逐項計算 InfoNCE 下界','六個 view 的相似度與配對',
'溫度同時改變 loss 與梯度','兩個網路共用的六張輸入',
'兩條實際 SGD 路徑','最後的正規化表示']

def matrix(ax,a,title='',cmap='Blues',vmin=None,vmax=None,fmt='.2f',annotate=True,labels=None):
    a=np.asarray(a)
    im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect='equal')
    ax.set_title(title,pad=12)
    ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
    ax.set_xticklabels(range(1,a.shape[1]+1) if labels is None else labels)
    ax.set_yticklabels(range(1,a.shape[0]+1))
    if annotate:
        for i,j in np.ndindex(a.shape):
            if not np.isfinite(a[i,j]):text='×';color='#333333'
            else:
                rgba=im.cmap(im.norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                color='black' if lum>.58 else 'white'
                text=format(float(a[i,j]),fmt)
            ax.text(j,i,text,ha='center',va='center',color=color,fontsize=13)
    return im

def fignew(rows=1,cols=1,size=(12,5),**kw):
    return plt.subplots(rows,cols,figsize=size,layout='constrained',**kw)

def save(fig,out,index,alt,groups):
    fig.suptitle(TITLES[index-1],fontsize=21,fontweight='bold')
    path=out/(NAMES[index-1]+'.png')
    for ax in fig.axes:
        if ax.get_xscale()=='log':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale()=='log':
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(path,dpi=155,bbox_inches='tight')
    plt.close(fig)
    with Image.open(path) as im:w,h=im.size
    return {'index':index,'path':path.as_posix(),'filename':path.name,'title':TITLES[index-1],
            'alt':alt,'width':w,'height':h,'source_groups':groups}

def token_row(ax,y,ids,words,label,colors_by_id=None):
    ax.text(-.55,y+.32,label,ha='right',va='center',fontsize=14)
    for j,i in enumerate(ids):
        token={-1:'[MASK]',-2:'BOS',-3:'EOS'}.get(int(i),words[int(i)] if i>=0 else '?')
        c='#E9EEF5' if i>=0 else '#FFE2BC'
        if colors_by_id is not None:c=colors_by_id.get(int(i),c)
        ax.add_patch(patches.FancyBboxPatch((j,y),.91,.64,boxstyle='round,pad=.03',
            facecolor=c,edgecolor='white',linewidth=1.5))
        ax.text(j+.455,y+.32,token,ha='center',va='center',fontsize=12 if len(token)>4 else 14)

def make(data_dir,out):
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result=json.loads((data_dir/'results.json').read_text(encoding='utf8'))
    D={n:dict(np.load(data_dir/(n+'.npz'))) for n in result['groups']}
    S={n:g['summary'] for n,g in result['groups'].items()}
    manifest=[];derived={}

    a=D['mlm'];cat=np.zeros(200,dtype=int);cat[a['mask_positions']]=1;cat[a['random_positions']]=2;cat[a['unchanged_positions']]=3
    fig,axs=fignew(1,3,(15,5))
    cm=colors.ListedColormap(['#EEF1F5',BLUE,ORANGE,TEAL])
    axs[0].imshow(cat.reshape(10,20),cmap=cm,vmin=0,vmax=3)
    axs[0].set_title('30 個預測位置：24 / 3 / 3')
    changed=(a['corrupted']!=a['original']).reshape(10,20)
    axs[1].imshow(changed,cmap=colors.ListedColormap(['#EEF1F5',RED]),vmin=0,vmax=1)
    axs[1].set_title('實際改字 26 個：24 MASK + 2')
    same=np.zeros(200);same[a['selected']]=1;same[a['corrupted']!=a['original']]=0
    axs[2].imshow(same.reshape(10,20),cmap=colors.ListedColormap(['#EEF1F5',TEAL]),vmin=0,vmax=1)
    axs[2].set_title('保留原字但仍預測：4 個')
    for ax in axs:
        ax.set_xticks([0,9,19],['第1欄','第10欄','第20欄']);ax.set_yticks([0,4,9],['1–20','81–100','181–200'])
    handles=[patches.Patch(color=c,label=l) for c,l in [(BLUE,'MASK'),(ORANGE,'隨機分支'),(TEAL,'原字保留分支')]]
    axs[0].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    manifest.append(save(fig,out,1,'三張10乘20位置圖依序標出30個預測位置、26個實際改字位置，以及4個保留原字但仍須預測的位置。',['mlm']))

    fig,axs=fignew(1,2,(14,5),gridspec_kw={'width_ratios':[2.7,1]})
    g=a['gradient'];mx=np.max(np.abs(g))
    im=axs[0].imshow(g.T,aspect='auto',cmap='RdBu_r',vmin=-mx,vmax=mx)
    axs[0].set_yticks(range(6),range(1,7));axs[0].set_xticks([0,49,99,149,199],[1,50,100,150,200])
    axs[0].set_xlabel('原句位置');axs[0].set_ylabel('詞彙輸出');axs[0].set_title('對 logits 的直接偏導數')
    fig.colorbar(im,ax=axs[0],label='平均 CE 梯度')
    norms=np.linalg.norm(g,axis=1)
    axs[1].bar(['選中30個','其餘170個'],[norms[a['selected']].mean(),np.delete(norms,a['selected']).mean()],color=[BLUE,GRAY])
    axs[1].set_ylabel('每位置梯度 L2 norm 的平均');axs[1].set_title('直接 loss 只落在選中位置')
    manifest.append(save(fig,out,2,'左圖是200個位置對6個詞彙logit的梯度；右圖比較選中與未選中位置的平均梯度範數，未選中位置的直接輸出梯度為零。',['mlm']))

    a=D['xlnet'];fig,axs=fignew(2,2,(10,9))
    mats=[np.tril(np.ones((4,4))),np.ones((4,4)),a['query_mask'],a['content_mask']]
    labels=['GPT：讀到當前輸入，預測下一字','MLM：讀取整句受擾動輸入',
            'XLNet query：rank 嚴格小於','XLNet content：rank 小於等於']
    for ax,m,t in zip(axs.ravel(),mats,labels):
        matrix(ax,m,t,vmin=0,vmax=1,fmt='.0f');ax.set_xlabel('來源原位置');ax.set_ylabel('讀取者原位置')
    fig.text(.5,-.08,'XLNet 排列：2 → 4 → 3 → 1；1 為允許讀取。位置標號始終沿原句。',ha='center',fontsize=14)
    derived['GPT_visibility']=mats[0];derived['MLM_visibility']=mats[1]
    manifest.append(save(fig,out,3,'四張4乘4可見性圖；GPT讀取當前與先前輸入，MLM讀取整句，XLNet按2、4、3、1的排列分成query與content兩種遮罩。',['xlnet','derived']))

    a=D['bart'];words=S['bart']['source_tokens'];fig,ax=fignew(size=(15,7))
    rows=[('原句','original'),('Mask','masked'),('刪除','deleted'),('Span infill','infilled'),('句序交換','sentence_permuted'),('旋轉','rotated')]
    for k,(lab,key) in enumerate(rows):token_row(ax,5-k,a[key],words,lab)
    ax.set_xlim(-2.2,10.3);ax.set_ylim(-.3,6);ax.axis('off')
    manifest.append(save(fig,out,4,'原句與五種BART擾動逐列排列；遮字保留10個位置，刪除與一段三詞換成一個MASK後各剩8個，句序交換與旋轉仍有10個。',['bart']))

    fig,ax=fignew(size=(15,4))
    token_row(ax,1.25,a['decoder_input'],words,'輸入')
    token_row(ax,0,a['decoder_target'],words,'預測目標')
    for j in range(11):
        ax.annotate('',xy=(j+.455,.75),xytext=(j+.455,1.16),arrowprops={'arrowstyle':'->','color':GRAY})
    ax.set_xlim(-1.6,11.2);ax.set_ylim(-.6,2.25);ax.axis('off')
    manifest.append(save(fig,out,5,'解碼器輸入是BOS加原來十個token；下排目標是十個token加EOS，每一欄對齊一個預測。',['bart']))

    a=D['electra'];vocab=S['electra']['vocabulary'];fig,axs=fignew(2,1,(12,6.6),gridspec_kw={'height_ratios':[1.2,1]})
    ax=axs[0];labels=['原句','生成後輸入','real 目標','D 的機率','平均 BCE 梯度']
    celltext=[[vocab[int(t)] for t in a['original']],[vocab[int(t)] for t in a['corrupted']],
              [str(int(t)) for t in a['real_targets']],[f'{t:.4f}' for t in a['discriminator_probabilities']],
              [f'{t:+.4f}' for t in a['discriminator_mean_gradient']]]
    table=ax.table(cellText=celltext,rowLabels=labels,colLabels=[f'位置{i}' for i in range(1,6)],
                   loc='center',cellLoc='center',bbox=[.12,.03,.86,.92])
    table.auto_set_font_size(False);table.set_fontsize(14)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#DCE2EA')
        if i in [1,2] and j==4:cell.set_facecolor('#FFE2BC')
    ax.axis('off')
    axs[1].bar(range(1,6),a['discriminator_probabilities'],color=[BLUE]*4+[ORANGE])
    axs[1].scatter(range(1,6),a['real_targets'],s=75,facecolors='white',edgecolors=RED,linewidths=2,label='real 目標',zorder=3)
    axs[1].set_xticks(range(1,6),[vocab[int(t)] for t in a['corrupted']])
    axs[1].set_ylim(-.05,1.12);axs[1].set_ylabel('D 預測仍為原字的機率')
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.14))
    manifest.append(save(fig,out,6,'the與mat兩位置被選中；the被抽回原字，其real目標仍為1，mat換成car後目標為0。下圖比較五個位置的判別機率和目標。',['electra']))

    a=D['reconstruction'];fig,axs=fignew(1,3,(13,5))
    for ax,key,title in zip(axs,['target','masked_input','prediction'],['原圖','中央四格遮住','保存的預測']):
        matrix(ax,a[key],title,cmap='gray',vmin=0,vmax=1.25,fmt='.2f')
        ax.add_patch(patches.Rectangle((.5,.5),2,2,fill=False,edgecolor=ORANGE,linewidth=3))
    fig.text(.5,-.08,'loss 只平均中央四格：(.1² + .2² + .3² + .4²) / 4 = .075',ha='center',fontsize=14)
    manifest.append(save(fig,out,7,'三個4乘4矩陣顯示原圖、遮住中央四格的輸入與預測；橘框內四個誤差決定MSE .075。',['reconstruction']))

    fig,axs=fignew(1,3,(13,5))
    matrix(axs[0],a['prediction']-a['target'],'預測減原圖',cmap='RdBu_r',vmin=-.4,vmax=.4)
    matrix(axs[1],a['missing_mask'],'計分遮罩',vmin=0,vmax=1,fmt='.0f')
    matrix(axs[2],a['gradient'],'對預測的偏導數',cmap='RdBu_r',vmin=-.2,vmax=.2,fmt='.2f')
    manifest.append(save(fig,out,8,'左圖保留外區.25的預測誤差；中圖只圈入中央四格，右圖因此只有中央四格出現梯度，外區均為0。',['reconstruction']))

    a=D['colorization'];fig,axs=fignew(1,3,(13,5))
    cs=[BLUE,'#B5B5B5',ORANGE]
    for i,(ax,temp) in enumerate(zip(axs,a['temperatures'])):
        probs=a['annealed_probabilities'][i];ax.bar(range(3),probs,color=cs)
        for j,p in enumerate(probs):ax.text(j,p+.025,f'{p:.3f}',ha='center')
        ax.set_xticks(range(3),['(-40,20)','(0,0)','(40,20)']);ax.set_ylim(0,1.12)
        mean=a['annealed_ab'][i];ax.set_title(f'T = {temp:g}\n平均 (a,b) = ({mean[0]:.2f}, {mean[1]:.2f})')
        ax.set_xlabel('量化顏色中心')
    axs[0].set_ylabel('退火後機率')
    manifest.append(save(fig,out,9,'三個面板並列T為1、.38、.1時的顏色機率與平均ab座標；溫度下降時質量集中到第三個中心。',['colorization']))

    fig,axs=fignew(1,2,(12,5.5))
    x=np.arange(3)
    axs[0].bar(x-.18,a['prior'],.36,label='觀察先驗',color=BLUE)
    axs[0].bar(x+.18,a['mixed_prior'],.36,label='與均勻分布各半',color=ORANGE)
    axs[0].set_xticks(x,['顏色1','顏色2','顏色3']);axs[0].set_ylabel('機率');axs[0].set_ylim(0,.95)
    axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2)
    axs[1].bar(x,a['class_weights'],color=cs)
    for j,w in enumerate(a['class_weights']):axs[1].text(j,w+.07,f'{w:.4f}',ha='center')
    axs[1].set_xticks(x,['顏色1','顏色2','顏色3']);axs[1].set_ylim(0,float(a['class_weights'].max())+.5)
    axs[1].set_ylabel('正規化後的類別權重');axs[1].set_title('先驗加權平均恰為 1')
    manifest.append(save(fig,out,10,'左圖是原先驗及與均勻分布各半的混合；右圖是混合機率反比再正規化的權重，稀有的第三個顏色權重約2.275。',['colorization']))

    ans=np.zeros((2,8,8));ans[0,2:6,1:3]=1;ans[1,2:6,5:7]=1;avg=ans.mean(axis=0)
    risks=np.array([np.mean((pred-ans)**2) for pred in [ans[0],ans[1],avg]])
    derived['conditional_answers']=ans;derived['conditional_mean']=avg;derived['conditional_MSE_risks']=risks
    fig,axs=fignew(1,3,(12,4.7))
    for ax,img,title,risk in zip(axs,[ans[0],ans[1],avg],['可能答案 A','可能答案 B','條件平均'],risks):
        ax.imshow(img,cmap='gray',vmin=0,vmax=1);ax.set_title(f'{title}\n期望 MSE = {risk:.4f}');ax.axis('off')
    fig.text(.5,-.08,'同一個輸入的兩個答案各有 1/2 機率；逐像素平方誤差由它們的平均取得最小值。',ha='center',fontsize=13)
    manifest.append(save(fig,out,11,'兩個等機率答案各有一條亮方塊；平方誤差的條件平均同時留下兩條半亮方塊，其期望MSE為.0625，低於直接選任一答案的.125。',['derived']))

    a=D['jigsaw'];fig,axs=fignew(1,2,(13,6),gridspec_kw={'width_ratios':[1,1.15]})
    ax=axs[0]
    for i,j in np.ndindex((3,3)):
        ax.add_patch(patches.Rectangle((j*75,i*75),75,75,fill=False,edgecolor='#BFC7D2',linewidth=1))
        oy,ox=a['offsets_yx'][i,j]
        ax.add_patch(patches.Rectangle((j*75+ox,i*75+oy),64,64,facecolor='#D6E9F6',edgecolor=BLUE,linewidth=2))
        ax.text(j*75+37.5,i*75+37.5,f'{i*3+j+1}\n({int(oy)},{int(ox)})',ha='center',va='center')
    ax.set_xlim(0,225);ax.set_ylim(225,0);ax.set_aspect('equal');ax.set_title('225×225：九個75格中的64裁圖')
    ax.set_xticks([0,75,150,225]);ax.set_yticks([0,75,150,225]);ax.set_xlabel('括號是 (y偏移, x偏移)')
    y=np.arange(12);g=a['gaps']
    axs[1].barh(y,g,color=[BLUE]*6+[ORANGE]*6)
    for yy,gg in zip(y,g):axs[1].text(gg+.25,yy,str(int(gg)),va='center')
    axs[1].set_yticks(y,[f'H{i}' for i in range(1,7)]+[f'V{i}' for i in range(1,7)])
    axs[1].invert_yaxis();axs[1].axvline(11,color=RED,ls='--',label='均勻偏移的期望11')
    axs[1].set_xlim(0,23);axs[1].set_xlabel('間距（像素）');axs[1].set_title(f'這次12條間距平均 {g.mean():.4f}')
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.1))
    manifest.append(save(fig,out,12,'左圖列出九塊裁圖的實際偏移，右圖顯示六條水平與六條垂直間距；虛線11是偏移分布的期望，柱子來自這次保存的十二條間距。',['jigsaw']))

    fig=plt.figure(figsize=(13,9),layout='constrained');gs=GridSpec(2,2,figure=fig,height_ratios=[1,1.2])
    ax=fig.add_subplot(gs[0,:]);matrix(ax,a['toy_permutations']+1,'四個實際排列（格子1到9）',cmap='Blues',vmin=1,vmax=9,fmt='.0f')
    ax.set_aspect('auto');ax.set_ylabel('排列');ax.set_xlabel('擺放位置')
    for col,key,label in [(0,'A','A：三對距離 4、4、2'),(1,'B','B：三對距離 3、3、3')]:
        ax=fig.add_subplot(gs[1,col]);m=a[f'comparison_{key}_hamming']
        matrix(ax,m,label,vmin=0,vmax=4,fmt='.0f')
        v=m[np.triu_indices(3,1)];ax.set_xlabel(f'總和 {v.sum()}；最小值 {v.min()}')
    manifest.append(save(fig,out,13,'上方列出四個九格排列。下方兩組三排列集合分別有距離4、4、2及3、3、3：A總和較大，B最小距離較大。',['jigsaw']))

    L=np.zeros((7,7));L[1:6,1:3]=1;L[4:6,1:6]=1
    plus=np.zeros((7,7));plus[3,:]=1;plus[:,3]=1
    rots=np.stack([np.rot90(L,k) for k in range(4)]);sym=np.stack([np.rot90(plus,k) for k in range(4)])
    derived['asymmetric_rotations']=rots;derived['symmetric_rotations']=sym
    fig,axs=fignew(2,4,(12,6))
    for i in range(4):
        for row,arr in [(0,rots),(1,sym)]:
            axs[row,i].imshow(arr[i],cmap='gray',vmin=0,vmax=1);axs[row,i].axis('off')
            axs[row,i].set_title(f'{i*90}°'+('：L形' if row==0 else '：對稱十字'))
    manifest.append(save(fig,out,14,'上排L形旋轉成四個不同方向；下排十字圖案在四個角度外觀相同，顯示旋轉標籤取決於圖案是否具有對稱性。',['derived']))

    a=D['cpc'];fig,axs=fignew(1,2,(12,5))
    for ax,key,label in [(axs[0],'scores','雙線性分數'),(axs[1],'probabilities','四候選 softmax 機率')]:
        vals=a[key];ax.bar(range(1,5),vals,color=[BLUE,ORANGE,BLUE,BLUE])
        for j,v in enumerate(vals):ax.text(j+1,v+(.015 if v>=0 else -.02),f'{v:.4f}',ha='center',va='bottom' if v>=0 else 'top')
        ax.axhline(0,color=GRAY,lw=.7);ax.set_xticks(range(1,5),['候選1','正樣本2','候選3','候選4']);ax.set_title(label)
        ax.margins(y=.2)
    axs[0].set_ylabel(r'$z^{\mathsf{T}}Wc$');axs[1].set_ylabel('機率')
    fig.text(.5,-.08,f'q = ({a["prediction"][0]:.2f}, {a["prediction"][1]:.2f})；正樣本 loss = {S["cpc"]["loss"]:.6f}',ha='center',fontsize=14)
    manifest.append(save(fig,out,15,'左圖是四候選對q=(.48,.15)的分數；右圖是softmax機率，橘色的第2候選為正樣本。',['cpc']))

    grads=np.r_[a['context_gradient'],a['predictor_gradient'].ravel(),a['candidate_gradient'].ravel()]
    glabels=['c1','c2','c3']+[f'W{i}{j}' for i in range(1,3) for j in range(1,4)]+[f'z{i}.{j}' for i in range(1,5) for j in range(1,3)]
    fig,axs=fignew(2,1,(14,7),gridspec_kw={'height_ratios':[2,1]})
    axs[0].bar(range(17),grads,color=[TEAL]*3+[BLUE]*6+[ORANGE]*8);axs[0].axhline(0,color=GRAY,lw=.8)
    axs[0].set_xticks(range(17),glabels,rotation=45,ha='right');axs[0].set_ylabel('偏導數')
    axs[0].set_title('context 3個 + W 6個 + candidate 8個')
    diff=a['predictor_finite_difference']-a['predictor_gradient']
    axs[1].bar(range(6),diff.ravel()*1e10,color=BLUE);axs[1].axhline(0,color=GRAY,lw=.8)
    axs[1].set_xticks(range(6),glabels[3:9]);axs[1].set_ylabel(r'差分減解析 $\times 10^{10}$')
    axs[1].set_title('下方另核 W 的六個中央差分座標')
    manifest.append(save(fig,out,16,'上圖列出context、W及四個candidate共17個解析梯度座標；下圖單獨比較W六個座標的中央差分與解析梯度誤差。',['cpc']))

    b=S['cpc']['exact_expectations'];n=np.array([v['N'] for v in b]);bound=np.array([v['log_N_minus_loss'] for v in b]);mi=S['cpc']['exact_MI']
    fig,ax=fignew(size=(9,5.5));ax.plot(n,bound,'o-',color=BLUE,lw=2.3,label='log N - 精確期望 InfoNCE')
    ax.axhline(mi,color=ORANGE,ls='--',label=f'精確互資訊 {mi:.6f}')
    for nn,bb in zip(n,bound):ax.annotate(f'{bb:.6f}',(nn,bb),xytext=(0,10),textcoords='offset points',ha='center')
    ax.set_xticks(n);ax.set_ylim(.08,.25);ax.set_xlabel('候選總數 N');ax.set_ylabel('nats')
    ax.legend(loc='lower right');ax.grid(alpha=.15)
    manifest.append(save(fig,out,17,'候選數2、3、4、6的有限分布逐項期望得到四個InfoNCE下界；橘色虛線為同一分布的精確互資訊.22405587。',['cpc']))

    a=D['simclr'];fig,axs=fignew(1,2,(13,6))
    im=matrix(axs[0],a['similarities'],'正規化後的餘弦相似度',cmap='RdBu_r',vmin=-1,vmax=1)
    fig.colorbar(im,ax=axs[0],shrink=.8)
    p=a['probabilities'].copy();np.fill_diagonal(p,np.nan)
    im=matrix(axs[1],p,'分母排除自身：一正樣本、四負樣本',vmin=0,vmax=1)
    fig.colorbar(im,ax=axs[1],shrink=.8)
    for ax in axs:
        for i,j in enumerate(a['pairs']):ax.add_patch(patches.Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor=ORANGE,lw=3))
        ax.set_xlabel('被比較的 view');ax.set_ylabel('anchor view')
    manifest.append(save(fig,out,18,'兩張6乘6矩陣分別顯示餘弦相似度及每個anchor的比較機率，橘框配對為1與2、3與4、5與6，對角線不加入分母。',['simclr']))

    fig,axs=fignew(1,2,(12,5))
    temps=a['temperatures']
    for ax,val,title,ylabel in [(axs[0],a['temperature_losses'],'六個anchor的平均loss','NT-Xent'),
                               (axs[1],a['temperature_gradient_norms'],'對raw表示的完整梯度','L2 norm')]:
        ax.plot(temps,val,'o-',color=BLUE,lw=2);ax.set_xscale('log')
        ax.set_xticks(temps,[f'{x:g}' for x in temps]);ax.set_xlabel('temperature');ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(alpha=.15)
    manifest.append(save(fig,out,19,'固定六個原始向量，分別在六個溫度重算NT-Xent及對raw表示的梯度範數；兩圖使用相同溫度位置。',['simclr']))

    a=D['toy-data'];fig,axs=fignew(2,3,(10,7))
    for original in range(3):
        for view in range(2):
            idx=2*original+view;ax=axs[view,original]
            ax.imshow(a['views'][idx],cmap='gray',vmin=0,vmax=1);ax.set_xticks([]);ax.set_yticks([])
            for s in ax.spines.values():s.set_visible(True);s.set_edgecolor(PAIRCOLORS[original]);s.set_linewidth(3)
            ax.set_title(f'view {idx+1}：'+['直條','橫條','斜線'][original])
    manifest.append(save(fig,out,20,'三欄依序是直條、橫條及斜線；每欄上下兩張為同一原圖的固定增強view，兩條訓練路徑共用這六張輸入。',['toy-data']))

    r=D['toy-random'];c=D['toy-collapsed'];fig,axs=fignew(1,2,(14,6))
    for ax,limit in [(axs[0],300),(axs[1],10)]:
        for dat,color,lab in [(r,BLUE,'隨機初值'),(c,ORANGE,'相同輸出初值')]:
            x=np.arange(limit+1);ax.plot(x,dat['losses'][:limit+1],color=color,label=lab,lw=2,marker='o' if limit==10 else None,ms=4)
        ax.set_xlabel('已完成 SGD 更新數');ax.set_ylabel('NT-Xent loss');ax.grid(alpha=.15)
    axs[0].set_yscale('log');axs[0].set_title(f'完整300步，seed {result["seed"]}（log y）')
    axs[0].axhline(np.log1p(4*np.exp(-3)),color=GRAY,ls=':',lw=1)
    axs[0].legend(loc='upper right',title=f'終點 {r["losses"][-1]:.6f} / {c["losses"][-1]:.6f}')
    axs[1].set_title('前10步：紅圈標示橘線的明顯上升');axs[1].set_xticks(range(11))
    rises=np.flatnonzero(np.diff(c['losses'][:11])>1e-8)+1
    axs[1].scatter(rises,c['losses'][rises],s=90,facecolors='none',edgecolors=RED,linewidths=2,label='明顯上升的步')
    manifest.append(save(fig,out,21,'左圖為兩條300步SGD的完整loss並使用對數縱軸；右圖放大前10步，紅圈標出相同輸出初始化路徑的實際loss回升。',['toy-random','toy-collapsed']))

    final=np.r_[r['unit'][-1],c['unit'][-1]];mean=final.mean(axis=0)
    _,_,vt=np.linalg.svd(final-mean,full_matrices=False);proj=vt[:2].T;coords=(final-mean)@proj
    derived['geometry_mean']=mean;derived['geometry_projection']=proj;derived['geometry_coordinates']=coords
    fig=plt.figure(figsize=(12,10),layout='constrained');gs=GridSpec(2,2,figure=fig,height_ratios=[1,1.05])
    for col,(dat,lab) in enumerate([(r,'隨機初值'),(c,'相同輸出初值')]):
        ax=fig.add_subplot(gs[0,col]);matrix(ax,dat['similarities'][-1],lab+'：最後的餘弦矩陣',cmap='RdBu_r',vmin=-1,vmax=1)
    ax=fig.add_subplot(gs[1,:])
    for mode,marker,offset in [(0,'o',12),(1,'^',-18)]:
        for group in range(3):
            xy=coords[mode*6+group*2:mode*6+group*2+2]
            ax.plot(xy[:,0],xy[:,1],color=PAIRCOLORS[group],alpha=.6)
            ax.scatter(xy[:,0],xy[:,1],s=95,c=PAIRCOLORS[group],marker=marker,edgecolors='white',linewidths=.8)
            center=xy.mean(axis=0);ax.annotate(f'{group*2+1}/{group*2+2}',center,xytext=((-12 if mode==0 else 12),offset),textcoords='offset points',ha=('right' if mode==0 else 'left'),color=PAIRCOLORS[group],bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':1})
    handles=[plt.Line2D([],[],marker='o',ls='',color=GRAY,label='隨機初值'),
             plt.Line2D([],[],marker='^',ls='',color=GRAY,label='相同輸出初值')]
    ax.legend(handles=handles,loc='upper right');ax.set_aspect('equal',adjustable='datalim');ax.margins(.25)
    ax.set_xlabel('共同 PCA 第1軸');ax.set_ylabel('共同 PCA 第2軸')
    ax.set_title('兩組4維單位向量共用同一個2維投影；標籤是view配對')
    manifest.append(save(fig,out,22,'上方兩張矩陣保留最後四維單位向量的完整餘弦關係；下方將兩路共十二個向量一起投影到共同PCA平面，顏色標示三組positive配對。',['toy-random','toy-collapsed','derived']))

    np.savez_compressed(out/'figure-values.npz',**derived)
    record={'data_dir':data_dir.as_posix(),'seed':result['seed'],'training_updates':0,
      'figures':manifest,'derived_values':{'path':(out/'figure-values.npz').as_posix(),
      'arrays':{k:list(v.shape) for k,v in derived.items()},'conditional_MSE_risks':risks.tolist()},
      'native_review':'pending'}
    (out/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('experiments/output/self-supervised-ta-2020'))
    p.add_argument('--out',type=Path,default=Path('assets/experiments/self-supervised-ta-2020'))
    a=p.parse_args();r=make(a.data_dir,a.out)
    print(json.dumps({'figures':len(r['figures']),'manifest':str(a.out/'manifest.json'),'training_updates':0},ensure_ascii=False))
