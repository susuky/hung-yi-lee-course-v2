"""Figures are generated only from the supplied fixed-example results."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
BLUE='#245b90';ORANGE='#c75b24';GREEN='#267553';GRAY='#75818d';PURPLE='#7955a2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'figure.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def arr(x):return np.asarray(x,dtype=float)
def lab(x):return format(float(x),'.6g')
def heat(ax,values,title,row_names=None,col_names=None,vmin=None,vmax=None,cmap='Blues',digits='.5g'):
    a=arr(values);lo=float(a.min()) if vmin is None else vmin;hi=float(a.max()) if vmax is None else vmax
    if hi==lo:lo-=.5;hi+=.5
    im=ax.imshow(a,aspect='auto',vmin=lo,vmax=hi,cmap=cmap);ax.set_title(title)
    ax.set_xticks(range(a.shape[1]),col_names or [str(i) for i in range(a.shape[1])]);ax.set_yticks(range(a.shape[0]),row_names or [str(i) for i in range(a.shape[0])])
    for (i,j),v in np.ndenumerate(a):
        rgba=im.cmap(im.norm(v));brightness=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
        ax.text(j,i,format(v,digits),ha='center',va='center',fontsize=8.5,color='white' if brightness<.5 else '#17212b')
    return im
def numbers(ax,bars,fmt='.6g',offset=4):
    for b in bars:
        h=b.get_height();ax.annotate(format(float(h),fmt),(b.get_x()+b.get_width()/2,h),xytext=(0,offset if h>=0 else -offset),textcoords='offset points',ha='center',va='bottom' if h>=0 else 'top',fontsize=8)
def build(results,output):
    r=results;out=Path(output);out.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(fig,n,name,title,caption,groups,section=''):
        fig.savefig(out/(f'{n:02d}-'+name+'.png'),dpi=130,bbox_inches='tight')
        plt.close(fig)
        from PIL import Image
        file=f'{n:02d}-'+name+'.png'
        with Image.open(out/file) as image:width,height=image.size
        manifest.append(dict(number=n,filename=file,title=title,caption=caption,groups=groups,section_id=section,width=width,height=height))

    # 1
    q=r['model_selection'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    tr=arr(q['input']['train']);va=arr(q['input']['validation']);xx=np.linspace(min(tr[:,0].min(),va[:,0].min()),max(tr[:,0].max(),va[:,0].max()),200)
    for label,yy,color in [('constant 0.5',np.full_like(xx,.5),GRAY),('identity',xx,ORANGE),('square',xx**2,BLUE)]:ax[0].plot(xx,yy,label=label,color=color)
    ax[0].scatter(tr[:,0],tr[:,1],s=55,color='black',label='train target',zorder=4);ax[0].scatter(va[:,0],va[:,1],s=70,marker='D',facecolor='white',edgecolor='black',label='validation target',zorder=4)
    ax[0].set(xlabel='x',ylabel='output / target',title='Three candidate functions');ax[0].legend(fontsize=8,loc='upper left')
    idx=np.arange(3)
    for offset,key,color in [(-.19,'train',GRAY),(.19,'validation',BLUE)]:
        bs=ax[1].bar(idx+offset,[m[key+'_mse'] for m in q['models']],width=.36,label=key,color=color);numbers(ax[1],bs)
    ax[1].set_xticks(idx,['constant','identity','square']);ax[1].set(ylabel='Mean squared error',title='Selection: '+q['selected']);ax[1].margins(y=.22);ax[1].legend()
    save(fig,1,'function-selection','三個候選函數，先算誤差再選模','圓點是訓練答案、菱形是保留的驗證答案。右圖分別對各自資料平均；選定函數由本輪驗證 MSE 決定。',['model_selection'],'validation-selects-a-function')

    # 2
    n=r['neuron'];q=r['network'];b=q['before'];a=q['after'];fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    terms=list(n['contributions'])+[n['input']['b']];bs=ax[0,0].bar(['w0 x0','w1 x1','bias'],terms,color=[BLUE,BLUE,ORANGE]);numbers(ax[0,0],bs)
    ax[0,0].axhline(0,color='black',lw=.6);ax[0,0].set_title('Single neuron: z='+lab(n['logit'])+', p='+lab(n['p']));ax[0,0].margins(y=.3)
    heat(ax[0,1],[b['z'],b['h']], 'Two hidden units before update',['z','sigmoid(z)'],['h0','h1'])
    vals=np.array([[b['logit'],b['p'],b['loss']],[a['logit'],a['p'],a['loss']]])
    heat(ax[1,0],vals,'Output before / after',['before','after'],['logit','p','BCE'])
    grad=arr(b['gradient']);bars=ax[1,1].bar(range(9),grad,color=[BLUE if v>=0 else ORANGE for v in grad]);numbers(ax[1,1],bars,fmt='.4g',offset=3)
    ax[1,1].set_xticks(range(9),q['parameter_order'],rotation=50,ha='right');ax[1,1].axhline(0,color='black',lw=.6);ax[1,1].set_title('All 9 gradients; eta='+lab(q['input']['learning_rate']));ax[1,1].margins(y=.25)
    save(fig,2,'neuron-network','由單一神經元走到九個參數的反傳','左上把輸入貢獻與 bias 分開。其餘三格依序對照兩個隱藏單元、更新前後的輸出與九個參數的梯度；完整 input 梯度與各層 adjoint 在同節表中。',['neuron','network'])

    # 3
    q=r['affine_composition'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');x=np.arange(len(q['input']['points']))
    for name,style in [('two_layer_outputs','o-'),('collapsed_outputs','x--'),('nonlinear_outputs','s-')]:
        ax[0].plot(x,q[name],style,label=name.replace('_',' '))
    ax[0].set_xticks(x,[str(p) for p in q['input']['points']],rotation=20);ax[0].set(xlabel='Input point',ylabel='Linear output',title='Affine collapse and nonlinear hidden units');ax[0].legend(fontsize=8)
    vals=np.column_stack([q['hidden_linear'],q['nonlinear_hidden']])
    heat(ax[1],vals,'Hidden values',col_names=['linear h0','linear h1','sigmoid h0','sigmoid h1'])
    save(fig,3,'composition','全線性串接可以合併，sigmoid 會改變函數','前兩條線使用相同的有效權重與 bias，因此逐點重合。第三條僅把隱藏層改為 sigmoid，輸出仍是線性加權和。',['affine_composition'],'functions-built-from-functions')

    # 4
    hard=r['visual_quantization'];soft=r['soft_codebook'];fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    im=heat(ax[0],hard['squared_distances'],'Squared distances',vmin=0);fig.colorbar(im,ax=ax[0],shrink=.65)
    im=heat(ax[1],hard['one_hot'],'Hard assignment',vmin=0,vmax=1)
    im=heat(ax[2],soft['codes'],'Normalized soft assignment',vmin=0,vmax=1);fig.colorbar(im,ax=ax[1:],shrink=.65)
    for a in ax:a.set(xlabel='Codeword',ylabel='Descriptor')
    save(fig,4,'visual-encoding','距離、硬分配與軟分配逐列對照','每列對應同一個描述子。硬分配遇到相同最短距離時取第一個碼字；軟分配把同一列的核值除以其總和。兩個分配面板共同使用 0–1 色階。',['visual_quantization','soft_codebook'],'soft-codebook-assignment')

    # 5
    q=r['llc'];inp=q['input'];B=arr(q['B']);x=arr(inp['x']);a=arr(q['alpha']);rec=arr(q['reconstruction'])
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    ax[0].plot(B[0],B[1],'-',color=GRAY,label='basis span (sum alpha = 1)')
    ax[0].scatter(B[0],B[1],marker='s',s=65,color=BLUE,label='codewords')
    ax[0].scatter(*x,marker='*',s=150,color=ORANGE,label='input x');ax[0].scatter(*rec,s=60,color=GREEN,label='reconstruction')
    ax[0].plot([x[0],rec[0]],[x[1],rec[1]],'--',color=ORANGE)
    ax[0].set(xlabel='coordinate 0',ylabel='coordinate 1',title='LLC reconstruction',aspect='equal');ax[0].legend(fontsize=8)
    aa=np.linspace(min(-.2,a[0]-.25),max(1.2,a[0]+.25),250);coef=np.c_[aa,1-aa]
    residual=x[None,:]-coef@B.T;data=(residual**2).sum(1);reg=inp['beta']*(coef**2).sum(1)
    ax[1].plot(aa,data,label='reconstruction squared error',color=BLUE);ax[1].plot(aa,reg,label='coefficient penalty',color=GRAY);ax[1].plot(aa,data+reg,label='total',color=ORANGE)
    ax[1].scatter(a[0],q['objective'],s=55,color='black',zorder=5);ax[1].annotate('alpha0='+lab(a[0])+'\nJ='+lab(q['objective']),(a[0],q['objective']),xytext=(12,25),textcoords='offset points',fontsize=9,arrowprops={'arrowstyle':'-'})
    ax[1].set(xlabel='alpha0; alpha1 = 1 - alpha0',ylabel='Objective terms',title='The constrained minimum');ax[1].legend(fontsize=8)
    save(fig,5,'llc','讓兩個係數加起來等於 1，再找重建成本最低點','右圖沿 alpha1=1−alpha0 計算原始重建成本與係數懲罰。表中的 2C alpha 是改寫後二次式的梯度；在可行方向上，它與原始目標具有相同導數。',['llc'],'local-linear-coding')

    # 6
    q=r['spatial_pooling'];fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    im=heat(ax[0],q['region_counts'],'Region counts',q['region_names'],vmin=0);fig.colorbar(im,ax=ax[0],shrink=.65)
    im=heat(ax[1],q['region_l1'],'Within-region L1',q['region_names'],vmin=0,vmax=1);fig.colorbar(im,ax=ax[1],shrink=.65)
    vals=q['final_l2'];bs=ax[2].bar(range(len(vals)),vals,color=BLUE);numbers(ax[2],bs,fmt='.5g')
    ax[2].set_xticks(range(len(vals)));ax[2].set(xlabel='Stacked coordinate',title='sqrt, then global L2',ylim=(0,max(vals)*1.25))
    save(fig,6,'spatial-pooling','三個區域各自累計，再串接成一個向量','whole、left、right 的計數先各自做 L1 正規化，再逐座標開根號，最後對串接向量做 L2 正規化。這三個操作的先後順序保留在完整表格。',['spatial_pooling'],'spatial-pooling-and-normalization')

    # 7
    q=r['encoding_source_tables'];inp=q['input'];fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    names=list(inp['voc']);bs=ax[0].bar(names,list(inp['voc'].values()),color=BLUE);numbers(ax[0],bs,fmt='.4g');ax[0].set(title='VOC2007: stride 3',ylabel='mAP (%)',ylim=(0,75));ax[0].tick_params(axis='x',rotation=30)
    names=list(inp['caltech']);means=[inp['caltech'][k][0] for k in names];err=[inp['caltech'][k][1] for k in names]
    ax[1].errorbar(range(len(names)),means,yerr=err,fmt='o',capsize=4,color=ORANGE)
    for i,(m,e) in enumerate(zip(means,err)):ax[1].annotate(lab(m)+' +/- '+lab(e),(i,m),xytext=(0,10),textcoords='offset points',ha='center',fontsize=8)
    ax[1].set_xticks(range(len(names)),names,rotation=30);ax[1].set(title='Caltech101: 30 train / class',ylabel='Mean class accuracy (%)',ylim=(0,90));ax[1].margins(x=.15)
    dims=[q['vq_voc_full'],q['sv_voc_full'],q['fisher_voc_full']];bs=ax[2].bar(['VQ','SV','Fisher'],dims,color=GRAY);numbers(ax[2],bs,fmt='.7g');ax[2].set(title='VOC: 8 regions',ylabel='Feature dimensions');ax[2].ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax[2].margins(y=.2)
    save(fig,7,'source-encoding','原典的正確率、mAP 與向量維度','VOC2007 採 stride 3：VQ/KCB/LLC 25,000 碼字，SV 1,024、Fisher 256。Caltech 欄沿原表三次切分的平均與 ± 值；VQ/KCB/LLC 8,000 碼字、Fisher 256。兩個資料集使用不同評分量。',['encoding_source_tables'],'original-encoding-comparison')

    # 8
    q=r['parameter_counts'];s=r['seide_depth'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    names=['-'.join(map(str,v['dimensions'])) for v in q['architectures']];vals=[v['total'] for v in q['architectures']]
    bs=ax[0].bar(range(len(vals)),vals,color=[GRAY,GRAY,GRAY,BLUE]);numbers(ax[0],bs,fmt='.8g');ax[0].set_yscale('log');ax[0].set_xticks(range(len(vals)),names,rotation=25,ha='right');ax[0].set(ylabel='Parameters including biases (log axis)',title='Complete parameter counts');ax[0].set_ylim(min(vals)*.7,max(vals)*2)
    ax[1].plot([v['layers'] for v in s['rows']],[v['wer'] for v in s['rows']],'o-',color=BLUE,label='2048 units / hidden layer')
    for row in s['rows']:ax[1].annotate(lab(row['wer']),(row['layers'],row['wer']),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    paper=s['paper_shallow4634_vs_deep7']['shallow'];slide=s['slide_shallow4634_vs_deep7']['shallow']
    ax[1].axhline(paper,ls='--',color=GREEN,label='1 x 4634: original '+lab(paper));ax[1].axhline(slide,ls=':',color=ORANGE,label='1 x 4634: slide '+lab(slide))
    ax[1].set(xlabel='Hidden layers',ylabel="Hub5'00 SWB WER (%)",title='Seide2011: DBN + BP',ylim=(0,28));ax[1].legend(fontsize=8,loc='lower left')
    save(fig,8,'parameters-and-depth','完整參數量與語音深度表各自怎麼讀','左圖包含每一層的 bias，縱軸為對數刻度。右圖的 22.6 是課件數字，22.4 是 Seide 原表同一設定；深度列使用原表的 DBN+BP 結果。',['parameter_counts','seide_depth'])

    # 9
    q=r['parity'];rows=q['truth_table'];fig,ax=plt.subplots(1,2,figsize=(11,7),layout='constrained')
    vals=[v['bits']+[v['even'],v['xor_steps'][-1],v['xnor_steps'][-1]] for v in rows]
    heat(ax[0],vals,'All 16 inputs',col_names=['x0','x1','x2','x3','even','XOR','XNOR'],vmin=0,vmax=1,digits='.0f')
    gs=q['general'];x=[v['inputs'] for v in gs];ax[1].plot(x,[v['gates'] for v in gs],'o-',color=BLUE,label='chain: d - 1 gates');ax[1].plot(x,[v['dnf_terms'] for v in gs],'s-',color=ORANGE,label='two-level DNF terms')
    for v in gs:ax[1].annotate(str(v['xnor_even_correct'])+'/'+str(v['worlds']),(v['inputs'],v['dnf_terms']),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    ax[1].set(xlabel='Number of inputs d',ylabel='Count',title='Labels: XNOR-chain correct / all inputs',ylim=(0,max(v['dnf_terms'] for v in gs)*1.2));ax[1].legend(fontsize=8);ax[1].set_xticks(x)
    save(fig,9,'parity','四輸入真值表與一般輸入數的差異','原課圖的三個閘按其數字是 XNOR。四輸入時整串輸出等於 even parity；右圖逐一標出 d=2…6 時的正確列數。一般 even parity 可先串 XOR，再把最後輸出反相。',['parity'])

    # 10
    b=r['sigmoid_bump'];co=r['compact_approximation'];inter=r['finite_interpolation'];fig,ax=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
    for row in b['rows']:ax[0].plot(b['input']['points'],row['bump'],'o-',ms=3,label='slope '+lab(row['slope']))
    ax[0].plot(b['input']['points'],b['target_half_open'],'k:',label='half-open target');ax[0].set(xlabel='x',ylabel='Output',title='Difference of two sigmoids',ylim=(-.05,1.15));ax[0].legend(fontsize=8)
    cases=co['cases'];idx=np.arange(len(cases));bars=ax[1].bar(idx,[v['maximum_error'] for v in cases],color=BLUE)
    for i,v in enumerate(cases):ax[1].annotate('error='+lab(v['maximum_error']),(i,max(v['maximum_error'],v['epsilon'])),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8,color=BLUE)
    ax[1].scatter(idx,[v['epsilon'] for v in cases],marker='_',s=450,color=ORANGE,label='requested epsilon')
    ax[1].set_xticks(idx,['mass '+lab(v['mass']) for v in cases]);ax[1].set(ylabel='Uniform error on chosen compact set',title='Excluded interval and slope\nchange together');ax[1].set_ylim(0,max(max(v['epsilon'],v['maximum_error']) for v in cases)*1.3);ax[1].legend(fontsize=8)
    x=arr(inter['input']['x']);y=arr(inter['input']['y']);xx=np.linspace(x.min()-.25,x.max()+.25,400);slope=inter['input']['smooth_slope']
    hs=np.column_stack([np.ones_like(xx),1/(1+np.exp(-slope*(xx+.5))),1/(1+np.exp(-slope*(xx-1)))])
    ax[2].plot(xx,hs@arr(inter['smooth_coefficients']),color=BLUE,label='fitted smooth output');ax[2].scatter(x,y,s=65,color=ORANGE,label='prescribed values',zorder=5)
    for a,c in zip(x,y):ax[2].annotate('('+lab(a)+', '+lab(c)+')',(a,c),xytext=(5,8),textcoords='offset points',fontsize=8)
    ax[2].set(xlabel='x',ylabel='Output',title='Three distinct interpolation points');ax[2].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18))
    save(fig,10,'approximation','從兩個階梯的差，到指定點的插值','左圖保留跳點附近的半高值。中圖同時列出保留集合的機率質量與最大誤差。右圖的係數由三個給定點解出，曲線展示該次平滑網路在點與點之間的輸出。',['sigmoid_bump','compact_approximation','finite_interpolation'])

    # 11
    q=r['tent_composition'];fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout='constrained');x=q['input']['x']
    for a,row in zip(ax,q['layers']):
        a.plot(x,row['output'],'o-',color=BLUE,ms=4);a.set(xlabel='original x',ylabel='composed output',title='Tent composition '+str(row['layer']),ylim=(-.05,1.05));a.grid(alpha=.18)
    save(fig,11,'tent-composition','把同一個三角形函數接三次','每層用 ReLU(x)、ReLU(x−0.5)、ReLU(x−1) 配上係數 2、−4、2。橫軸保持最初的 x，三格依序顯示一層、兩層、三層的組合結果。',['tent_composition'])

    # 12
    q=r['diamond_target'];fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained');cc=q['centers']
    for x in cc:
        for y in cc:ax[0].add_patch(Polygon([[x,y+.25],[x+.25,y],[x,y-.25],[x-.25,y]],facecolor='#e5eef7',edgecolor=BLUE,lw=.7))
    gp=arr(q['grid_points']);gl=arr(q['grid_labels'])
    for label,color in [(0,GRAY),(1,BLUE)]:
        ids=gl==label;ax[0].scatter(gp[ids,0],gp[ids,1],s=18,color=color,label='grid class '+str(label))
    pt=arr(q['input']['points']);ax[0].scatter(pt[:,0],pt[:,1],marker='x',s=55,color=ORANGE,label='listed queries')
    ax[0].set(xlabel='x0',ylabel='x1',title='16 centers; L1 radius 0.25',aspect='equal',xlim=(-1.05,1.05),ylim=(-1.05,1.05));ax[0].legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2)
    bs=ax[1].bar(range(len(pt)),q['margin'],color=[BLUE if y else GRAY for y in q['labels']]);numbers(ax[1],bs,fmt='.4g');ax[1].axhline(0,color='black',lw=.8)
    ax[1].set_xticks(range(len(pt)),['('+', '.join(lab(v) for v in p)+')' for p in pt],rotation=40,ha='right');ax[1].set(ylabel='0.25 - nearest x distance - nearest y distance',title='Boundary rule: margin >= 0 gives class 1');ax[1].margins(y=.22)
    save(fig,12,'diamond-target','用完整公式重建十六個菱形','新增目標以四個橫座標與四個縱座標的組合為中心。距離採 L1，邊界 margin=0 歸為類別 1；左圖的格點與右圖的查詢值皆由當次輸入重算。',['diamond_target'])

    # 13
    q=r['gradient_depth'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for color,w in zip([BLUE,ORANGE],q['input']['weights']):
        rows=[v for v in q['rows'] if v['weight']==w];ax[0].plot([v['depth'] for v in rows],[v['derivative'] for v in rows],'o-',color=color,label='w='+lab(w))
    ax[0].set_yscale('log');ax[0].set(xlabel='Depth',ylabel='d final activation / d initial activation',title='At the fixed activation 0.5');ax[0].legend()
    ax[1].axis('off');rows=[[lab(v['weight']),str(v['depth']),lab(v['steps'][0]['local_derivative']),lab(v['derivative'])] for v in q['rows']]
    table=ax[1].table(cellText=rows,colLabels=['w','depth','local','product'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.45)
    save(fig,13,'gradient-depth','每層的局部導數相乘，會留下多大的訊號？','每層 bias 設為 −w/2，從 0.5 出發會留在 0.5。因此局部導數是 w/4，整串的導數是 (w/4)^L；左圖使用對數縱軸，右表保留完整深度組合。',['gradient_depth'])

    # 14
    rank=r['ranking'];seq=r['sequence'];fig,ax=plt.subplots(1,3,figsize=(13,5),layout='constrained')
    labels=[''.join(map(str,v['order'])) for v in rank['candidates']];vals=[v['score'] for v in rank['candidates']]
    bars=ax[0].bar(range(len(vals)),vals,color=[BLUE if v['order']==rank['best']['order'] else GRAY for v in rank['candidates']]);numbers(ax[0],bars,fmt='.3g')
    ax[0].set_xticks(range(len(vals)),labels,rotation=40);ax[0].set(xlabel='Complete ordering',ylabel='Quality score - redundancy',title='All six rankings');ax[0].margins(y=.2)
    rows=seq['candidates'];labels=[''.join(map(str,v['labels'])) for v in rows];vals=[v['probability'] for v in rows]
    bars=ax[1].bar(range(len(vals)),vals,color=[BLUE if v['labels']==seq['dp_path'] else GRAY for v in rows]);numbers(ax[1],bars,fmt='.3g')
    ax[1].set_xticks(range(len(vals)),labels,rotation=60);ax[1].set(xlabel='Complete label path',ylabel='Normalized probability',title='All eight sequences');ax[1].margins(y=.25)
    im=heat(ax[2],seq['dp_values'],'Best prefix score',col_names=['label 0','label 1'])
    for t,k in enumerate(seq['dp_path']):ax[2].add_patch(Rectangle((k-.47,t-.47),.94,.94,fill=False,edgecolor=ORANGE,lw=2.5))
    ax[2].set_ylabel('Time');fig.colorbar(im,ax=ax[2],shrink=.6)
    save(fig,14,'ranking-sequence','候選是整個排序或整條序列','排序分數包含首兩名的重複懲罰；序列分數包含相鄰標籤轉移。右格的橘框標出 DP 回溯路徑，與全部八條序列的最高分對照。',['ranking','sequence'])

    # 15
    q=r['summary'];d=r['detection'];fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    rows=q['candidates'];bs=ax[0].bar(range(8),[v['score'] for v in rows],color=[BLUE if v['feasible'] else '#c7cdd3' for v in rows]);numbers(ax[0],bs,fmt='.3g')
    ax[0].set_xticks(range(8),[''.join(map(str,v['bits']))+'\nlen '+str(v['length']) for v in rows],fontsize=8)
    ax[0].set(ylabel='Value - redundancy',title='Summary budget '+str(q['input']['budget'])+'; gray = over budget');ax[0].margins(y=.2)
    gold=d['input']['gold'];ax[1].add_patch(Rectangle(gold[:2],gold[2]-gold[0],gold[3]-gold[1],fill=False,edgecolor='black',lw=3,ls='--',label='gold'))
    colors=[BLUE,ORANGE,GREEN]
    for i,(box,score,comp) in enumerate(zip(d['input']['boxes'],d['input']['scores'],d['gold_comparisons'])):
        ax[1].add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor=colors[i%3],lw=1.8,label='box '+str(i)+(' kept' if i in d['kept'] else ' suppressed')))
        ax[1].text(box[0],box[3]+.13,'#'+str(i)+' score='+lab(score)+' gold IoU='+lab(comp['iou']),color=colors[i%3],fontsize=8)
    allp=arr(d['input']['boxes']+[gold]);ax[1].set(xlim=(allp[:,:2].min()-.6,allp[:,2:].max()+.8),ylim=(allp[:,:2].min()-.6,allp[:,2:].max()+1),aspect='equal',title='NMS uses pairwise IoU > '+lab(d['input']['nms_threshold']),xlabel='x',ylabel='y');ax[1].legend(fontsize=8,loc='lower right')
    save(fig,15,'summary-detection','摘要的長度限制與偵測框的重疊判斷','摘要先檢查總長度是否超過 budget，再從可行候選選最高分。偵測框按分數排序，與已保留框的 IoU 大於門檻才抑制；圖中標示的是每框對 gold 的 IoU，完整 pairwise 比較另有表格。',['summary','detection'])

    # 16
    q=r['pose'];fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    both=np.r_[arr(q['left_candidates']).ravel(),arr(q['right_candidates']).ravel()];lo=both.min();hi=both.max()
    heat(ax[0],q['left_candidates'],'Left child unary + root edge',row_names=['root 0','root 1'],col_names=['left 0','left 1'],vmin=lo,vmax=hi)
    im=heat(ax[1],q['right_candidates'],'Right child unary + root edge',row_names=['root 0','root 1'],col_names=['right 0','right 1'],vmin=lo,vmax=hi);fig.colorbar(im,ax=ax[:2],shrink=.65)
    rows=q['candidates'];bs=ax[2].bar(range(8),[v['score'] for v in rows],color=[BLUE if v['labels']==q['best'] else GRAY for v in rows]);numbers(ax[2],bs,fmt='.3g')
    ax[2].set_xticks(range(8),[''.join(map(str,v['labels'])) for v in rows],rotation=60);ax[2].set(xlabel='root, left, right labels',ylabel='Joint score',title='All eight pose assignments');ax[2].margins(y=.2)
    save(fig,16,'pose-tree','先送回子節點分數，再一起決定姿態','左右面板共用色階，每列固定同一個 root 候選。各列先選最佳子節點，再加 root unary；這個樹狀 DP 的結果與右側八個完整組合對照。',['pose'])
    section_ids=['validation-selects-a-function', 'nine-parameter-one-update', 'linear-layers-collapse', 'soft-codebook-assignment', 'local-linear-coding', 'spatial-pooling-and-normalization', 'original-encoding-comparison', 'speech-wide-layer-source-values', 'all-four-bit-traces', 'smooth-three-point-interpolation', 'repeated-tent-composition', 'diamond-boundary-inputs', 'gradient-product-through-depth', 'sequence-dynamic-programming', 'nonmaximum-suppression', 'pose-enumeration-and-messages']
    for item,section in zip(manifest,section_ids):item['section_id']=section
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return manifest
