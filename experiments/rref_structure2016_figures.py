"""Figures for RREF structure from saved exact computations."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':12,
 'axes.titlesize':15,'axes.labelsize':12,'axes.unicode_minus':False,
 'figure.facecolor':'white','savefig.facecolor':'white','legend.frameon':False,
 'axes.spines.top':False,'axes.spines.right':False})
BLUE='#2563eb';GREEN='#0f766e';ORANGE='#d97706';RED='#be123c';GRAY='#64748b'
def fmt(v):
    if isinstance(v,str):return v.replace('-','−')
    return (str(int(v)) if float(v).is_integer() else f'{float(v):.3g}').replace('-','−')
def grid(ax):ax.grid(alpha=.18);ax.set_axisbelow(True)
def table(ax,a,title,headers=None,highlight=(),font=15):
    ax.axis('off');ax.set_title(title,pad=17)
    tb=ax.table(cellText=[[fmt(v) for v in row] for row in a],colLabels=headers,cellLoc='center',loc='center')
    tb.auto_set_font_size(False);tb.set_fontsize(font);tb.scale(.95,1.85)
    for (rr,cc),cell in tb.get_celld().items():
        cell.set_edgecolor('#cbd5e1');cell.set_linewidth(.6)
        cell.set_facecolor('#dbeafe' if cc in highlight else '#f8fafc')
        if headers and rr==0:cell.set_facecolor('#e2e8f0')
    return tb
def draw(data=None,out=None):
    data=Path(data or ROOT/'experiments/output/rref-structure-2016').resolve()
    out=Path(out or ROOT/'assets/diagrams/rref-structure-2016').resolve();out.mkdir(parents=True,exist_ok=True)
    r=json.loads((data/'results.json').read_text(encoding='utf8'));d=np.load(data/'arrays.npz');manifest=[]
    def save(name,f):
        p=out/(name+'.png');f.savefig(p,dpi=145,bbox_inches='tight',pad_inches=.22);plt.close(f)
        with Image.open(p) as im:manifest.append({'path':p.relative_to(ROOT).as_posix(),'width':im.width,'height':im.height})
    f,axs=plt.subplots(1,2,figsize=(11.5,4.5))
    for ax,key,title in zip(axs,['main_A','main_R'],['原矩陣 A：保留第 1、3、4 欄','RREF：相同位置成為標準向量']):
        table(ax,d[key],title,[f'{j}' for j in range(1,7)],(0,2,3))
    f.tight_layout();save('01-main-and-rref',f)

    f,axs=plt.subplots(2,2,figsize=(10,7.5))
    for ax,name,title in zip(axs.flat,['identity','swap13','scale1','subtract1from3'],
       ['原矩陣','交換第 1、3 列','第 1 列乘 2','第 3 列減第 1 列']):
        table(ax,d['intuition_'+name+'_A'],title,['a₁','a₂','a₃'],font=17)
        ax.text(.5,.08,'每一列都滿足：第 1 項＋第 2 項＝第 3 項',transform=ax.transAxes,ha='center',fontsize=11,color=GREEN)
    f.tight_layout(h_pad=2);save('02-three-row-operations',f)

    f,axs=plt.subplots(1,3,figsize=(11.8,5.3))
    table(axs[0],d['main_N'],'三組零組合的係數 N',['z₁','z₂','z₃'],font=17)
    table(axs[1],d['main_A']@d['main_N'],'A N：全部歸零',font=18)
    table(axs[2],d['main_R']@d['main_N'],'R N：仍是同三組係數',font=18)
    f.tight_layout();save('03-null-relations',f)

    f,axs=plt.subplots(1,2,figsize=(10.5,5))
    for ax,key,title in zip(axs,['column_line_A','column_line_R'],['Col(A)：沿 (1,2) 的直線','Col(R)：沿 (1,0) 的直線']):
        p=d[key];ax.plot(p[0],p[1],color=BLUE,lw=3)
        ax.scatter([p[0,-1]],[p[1,-1]],color=BLUE)
        ax.axhline(0,color=GRAY,lw=.7);ax.axvline(0,color=GRAY,lw=.7)
        ax.set(title=title,xlabel='第 1 分量',ylabel='第 2 分量',xlim=(-4.5,4.5),ylim=(-4.5,4.5),aspect='equal');grid(ax)
    f.tight_layout();save('04-column-space-changes',f)

    f,axs=plt.subplots(1,2,figsize=(10.5,5))
    for j,ax in enumerate(axs):
        p=d['row_line_shared'];ax.plot(p[0],p[1],color=GRAY,lw=1.5,ls='--',label='共同的 row space')
        vectors=[([2,4],ORANGE,'第 2 列 (2,4)'),([1,2],BLUE,'第 1 列 (1,2)')] if j==0 else [([1,2],BLUE,'第 1 列 (1,2)')]
        for v,c,label in vectors:
            ax.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=c,lw=3))
            ax.scatter(*v,color=c,zorder=5,label=label)
        if j==1:ax.scatter([0],[0],facecolors='white',edgecolors=ORANGE,s=65,zorder=6,label='第 2 列 (0,0)')
        ax.set(title=['原矩陣的兩列','RREF 的兩列'][j],xlabel='第 1 分量',ylabel='第 2 分量',xlim=(-2.5,3),ylim=(-4.5,5),aspect='equal')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),fontsize=10);grid(ax)
    f.tight_layout();save('05-row-space-stays',f)

    f,axs=plt.subplots(1,3,figsize=(11.6,5))
    table(axs[0],d['original_rhs'],'原右邊 b',['b'],font=19)
    table(axs[1],d['transformed_rhs'],'一起操作後 E b',['b′'],font=19)
    table(axs[2],d['same_untransformed_rhs_R_aug'],'只換 A、仍用舊 b',['x₁','x₂','x₃','x₄','x₅','b'],font=14)
    axs[2].text(.5,.06,'最後一列變成 0＝1',transform=axs[2].transAxes,ha='center',color=RED,fontsize=13)
    f.tight_layout();save('06-transform-right-hand-side',f)

    f,axs=plt.subplots(1,3,figsize=(13.4,5),gridspec_kw={'width_ratios':[1,1.7,1.7]})
    table(axs[0],d['main_C'],'原主元欄 C：4×3',['a₁','a₃','a₄'],font=16)
    table(axs[1],d['main_H'],'RREF 非零列 H：3×6',[str(j) for j in range(1,7)],font=15)
    table(axs[2],d['main_reconstruction'],'相乘 C H：原矩陣全部回來',[str(j) for j in range(1,7)],font=15)
    f.tight_layout();save('07-rank-factorization',f)

    f,axs=plt.subplots(1,3,figsize=(11.4,4.5))
    for ax,j in zip(axs,[1,4,5]):
        co=d['main_H'][:,j];ax.bar(['a₁','a₃','a₄'],co,color=[BLUE,ORANGE,GREEN])
        ax.axhline(0,color=GRAY,lw=.8)
        for k,v in enumerate(co):ax.text(k,v+(.18 if v>=0 else -.18),fmt(v),ha='center',va='bottom' if v>=0 else 'top')
        ax.set(title=f'重建第 {j+1} 欄的係數',ylabel='係數',ylim=(-6,3));grid(ax)
    f.tight_layout();save('08-recover-three-columns',f)

    f,axs=plt.subplots(1,2,figsize=(11.2,4.8))
    axs[0].step(range(7),d['prefix_ranks'],where='post',color=BLUE,lw=2.5)
    axs[0].scatter(range(7),d['prefix_ranks'],color=BLUE)
    for j in [1,3,4]:axs[0].annotate(f'第 {j} 欄',(j,d['prefix_ranks'][j]),xytext=(8,13),textcoords='offset points',color=GREEN)
    axs[0].set(title='依序加入欄：何時多一個獨立方向？',xlabel='已加入的前 j 欄',ylabel='rank',xticks=range(7),yticks=range(4),ylim=(-.1,3.7));grid(axs[0])
    ks=np.arange(7);ind=np.array([sum(x['independent'] for x in r['column_subsets'] if len(x['columns'])==k) for k in ks]);tot=np.array([sum(len(x['columns'])==k for x in r['column_subsets']) for k in ks])
    axs[1].bar(ks,ind,color=GREEN,label='獨立');axs[1].bar(ks,tot-ind,bottom=ind,color='#cbd5e1',label='相依')
    axs[1].set(title='所有欄子集：三欄中有 14 組能當基底',xlabel='選幾欄',ylabel='子集數',xticks=ks)
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2);grid(axs[1])
    f.tight_layout();save('09-prefix-and-other-bases',f)

    f,axs=plt.subplots(2,2,figsize=(10.5,8))
    for ax,name,title in zip(axs.flat,['square','tall_full_column','wide_leading_zero','wide_rank_one'],
        ['方陣、rank 2：每欄每列皆有主元','高矩陣、rank 2：底下有零列','寬矩陣、rank 2：主元不必在最左兩欄','寬矩陣、rank 1：仍有零列']):
        table(ax,d[name+'_R'],title,font=18)
    f.tight_layout(h_pad=2.5);save('10-shapes-and-pivots',f)

    names=list(r['target_grids']);labels=['方陣 2×2','高矩陣 3×2','寬矩陣 2×3','首欄為零 2×4','高矩陣 rank1','寬矩陣 rank1','零矩陣 2×3']
    rk=np.array([r['target_grids'][n]['rank'] for n in names]);nu=np.array([r['target_grids'][n]['nullity'] for n in names]);zr=np.array([r['target_grids'][n]['zero_rows'] for n in names])
    f,axs=plt.subplots(1,2,figsize=(12,6))
    for ax,other,title,label in zip(axs,[nu,zr],['欄數 n＝rank＋nullity','列數 m＝rank＋零列數'],['nullity','零列數']):
        ax.barh(labels,rk,color=BLUE,label='rank');ax.barh(labels,other,left=rk,color=ORANGE,label=label)
        for i,(a,b) in enumerate(zip(rk,other)):
            if a:ax.text(a/2,i,str(a),color='white',ha='center',va='center')
            if b:ax.text(a+b/2,i,str(b),color='white',ha='center',va='center')
        ax.invert_yaxis();ax.set(title=title,xlabel='個數',xticks=range(6),xlim=(0,4.5))
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2);grid(ax)
    f.tight_layout();save('11-nullity-and-zero-rows',f)

    f,axs=plt.subplots(1,3,figsize=(12,4.4))
    for ax,name,title in zip(axs,['square','wide_full_row','wide_rank_one'],['方陣：25 個目標都有唯一解','寬且滿 row rank：25 個都有無限解','rank 1：只有 3 個格點有解']):
        bs=d[name+'_targets'];ok=d[name+'_consistent'].astype(bool)
        ax.scatter(bs[0,~ok],bs[1,~ok],marker='x',color='#b0b8c5',s=55,label='無解')
        ax.scatter(bs[0,ok],bs[1,ok],color=GREEN,s=55,label='有解')
        ax.set(title=title,xlabel='b₁',ylabel='b₂',xticks=range(-2,3),yticks=range(-2,3),xlim=(-2.5,2.5),ylim=(-2.5,2.5),aspect='equal')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=10);grid(ax)
    f.tight_layout();save('12-target-grids',f)

    f=plt.figure(figsize=(9,7));ax=f.add_subplot(111,projection='3d')
    bs=d['tall_full_column_targets'];ok=d['tall_full_column_consistent'].astype(bool)
    ax.scatter(*bs[:,~ok],color='#b9c2d0',alpha=.4,s=20,label='106 個無解格點')
    ax.scatter(*bs[:,ok],color=GREEN,s=38,depthshade=False,label='19 個有解格點')
    u,v=np.meshgrid(np.linspace(-2,2,9),np.linspace(-2,2,9));z=u+v
    ax.plot_surface(u,v,z,color=BLUE,alpha=.10,edgecolor='none')
    ax.set(title='高且滿 column rank：b₃＝b₁＋b₂ 時有唯一解',xlabel='b₁',ylabel='b₂',zlabel='b₃',xlim=(-2.5,2.5),ylim=(-2.5,2.5),zlim=(-4,4))
    ax.view_init(22,-58);ax.legend(loc='upper left',bbox_to_anchor=(0,-.03),ncol=2);f.tight_layout()
    save('13-tall-compatible-plane',f)

    f,axs=plt.subplots(1,2,figsize=(11,5));ts=np.arange(-3,4);fam=d['wide_family'];y=d['wide_full_row_A']@fam
    for j,c in enumerate([BLUE,ORANGE,GREEN]):axs[0].plot(ts,fam[j],marker='o',label=f'x{j+1}',color=c)
    for j,c in enumerate([BLUE,ORANGE]):axs[1].plot(ts,y[j],marker='o',label=f'輸出第 {j+1} 項',color=c)
    for ax,title,yl in zip(axs,['自由參數 t 改變，三個係數都跟著動','相同目標 b=(2,−1) 一直保持'],['係數','輸出值']):
        ax.set(title=title,xlabel='t',ylabel=yl);grid(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,fontsize=10)
    f.tight_layout();save('14-wide-solution-family',f)

    f,axs=plt.subplots(1,2,figsize=(11.7,5.4))
    for ax,key,title,note in zip(axs,['source_system_source_R_augmented','slide26_printed_R_augmented'],
        ['a₁₅＝1：前面反覆使用的矩陣','a₁₅＝5：第 26 頁印出的矩陣'],
        ['rank 3；x₂、x₅ 自由','rank 4；只剩 x₂ 自由，x₅＝0']):
        table(ax,d[key],title,['x₁','x₂','x₃','x₄','x₅','右邊'],highlight=(4,),font=16)
        ax.text(.5,.05,note,transform=ax.transAxes,ha='center',color=GREEN)
    f.tight_layout();save('15-one-entry-two-ranks',f)

    f,axs=plt.subplots(1,3,figsize=(12.2,5.6),gridspec_kw={'width_ratios':[1,2.4,3.2]})
    for ax,key,title in zip(axs,['sensor_C','sensor_H','sensor_A'],['C：24×3','H：3×32','A＝C H：24×32']):
        ar=d[key];im=ax.imshow(ar,aspect='auto',cmap='coolwarm',vmin=-np.max(abs(ar)),vmax=np.max(abs(ar)))
        ax.set(title=title,xlabel='欄（0 起算）',ylabel='列（0 起算）')
        if ar.shape[0]<=3:ax.set_yticks(range(ar.shape[0]))
        if ar.shape[1]<=3:ax.set_xticks(range(ar.shape[1]))
        f.colorbar(im,ax=ax,shrink=.8)
    f.tight_layout();save('16-sensor-factorization',f)

    f,axs=plt.subplots(1,2,figsize=(11.5,4.8));a=d['sensor_A'];pred=d['sensor_reconstruction']
    for ax,j in zip(axs,[3,17]):
        ax.plot(np.arange(1,25),a[:,j],color=BLUE,lw=2,label='原數值')
        ax.scatter(np.arange(1,25),pred[:,j],facecolors='white',edgecolors=ORANGE,s=35,zorder=4,label='由 3 欄重建')
        ax.set(title=f'第 {j+1} 個頻道：24 個位置逐點重合',xlabel='時間位置',ylabel='數值')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2);grid(ax)
    f.tight_layout();save('17-recovered-channels',f)

    f,axs=plt.subplots(1,2,figsize=(11.2,5.1))
    v=d['sensor_one_entry_residual'];im=axs[0].imshow(v,cmap='Reds',vmin=0,vmax=1,aspect='auto')
    axs[0].set(title='只改第 10 列、第 18 欄：殘差 1',xlabel='欄（0 起算）',ylabel='列（0 起算）');f.colorbar(im,ax=axs[0],shrink=.8)
    axs[1].bar(['原矩陣','改一個數'],[3,4],color=[BLUE,ORANGE])
    axs[1].set(title='精確 rank 從 3 升到 4',ylabel='rank',ylim=(0,4.8),yticks=range(5))
    for i,vv in enumerate([3,4]):axs[1].text(i,vv+.12,str(vv),ha='center')
    grid(axs[1]);f.tight_layout();save('18-changed-sensor-entry',f)

    f,axs=plt.subplots(1,2,figsize=(10.8,4.6))
    for ax,vals,title in zip(axs,[[24,30],[768,168]],['4×6 小例：保存的純量反而增加','24×32、rank3：保存原來的 21.875%']):
        ax.bar(['直接保存 A','保存 C 與 H'],vals,color=[GRAY,GREEN])
        for i,v in enumerate(vals):ax.text(i,v*1.02,str(v),ha='center')
        ax.set(title=title,ylabel='保存的純量數',ylim=(0,max(vals)*1.2));grid(ax)
    f.tight_layout();save('19-storage-counts',f)

    f,axs=plt.subplots(1,2,figsize=(11.5,5.3))
    left=d['wide_right_inverse'];right=d['tall_left_inverse']
    table(axs[0],left,'寬矩陣：右逆 B，A B＝I₂',font=19)
    table(axs[1],right,'高矩陣：左逆 L，L A＝I₂',font=19)
    f.tight_layout();save('20-one-sided-inverses',f)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'figures':len(manifest),'manifest':str(out/'manifest.json')},ensure_ascii=False))
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--out');a=p.parse_args();draw(a.data,a.out)
