"""Render figures from the executed HW7 examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'experiments/output/morning-merging2026'
OUT=ROOT/'assets/experiments/morning-merging2026';OUT.mkdir(parents=True,exist_ok=True)
D=json.loads((DATA/'examples.json').read_text(encoding='utf-8'))
font=FontProperties(fname='C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':12,'axes.titlesize':15,
                     'axes.labelsize':13,'axes.unicode_minus':False,'figure.dpi':130,
                     'savefig.facecolor':'white'})
teal='#167d8d';orange='#d27b34';navy='#234660';gray='#8b949e';purple='#8a5c98'
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight')
    with Image.open(OUT/(name+'.png')) as im:im.convert('RGB').save(OUT/(name+'.webp'),quality=94)
    plt.close(fig)
    print(name,flush=True)
# The official notebook's 32 layer positions.
s=D['layer_schedule'];x=[v['layer'] for v in s]
fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
for key,label,color in [('self_attn','self_attn',teal),('mlp','mlp',orange),
                        ('input_layernorm','其餘 tensor',gray)]:
    ax.plot(x,[v[key] for v in s],'-o' if key!='input_layernorm' else '--',
            color=color,label=label,markersize=3.8,lw=2)
for z in [0,7.75,15.5,23.25,31]:ax.axvline(z,color='#d5dce1',lw=.8,zorder=0)
ax.set(xlabel='層編號 l',ylabel='SLERP 的 t',xticks=[0,8,16,24,31],ylim=(-.04,1.04),
       title='五個控制點，展開成 32 層的合併比例')
ax.legend(ncol=3,loc='upper center');ax.grid(axis='y',alpha=.15)
save(fig,'layer-schedule')
# SLERP uses original endpoint norms after computing angular coefficients.
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,name,title in zip(axes,['unit','unequal'],['A、B 長度都為 1','A 長度 2，B 長度 1']):
    r=D['slerp'][name];p=np.array(r['path']);a=np.array(r['A']);b=np.array(r['B'])
    ax.plot(p[:,1],p[:,2],color=teal,lw=3,label='SLERP')
    ax.plot([a[0],b[0]],[a[1],b[1]],'--',color=gray,lw=2,label='linear')
    ax.scatter([a[0],b[0]],[a[1],b[1]],color=navy,s=40,zorder=4)
    ax.annotate('A',a,xytext=(8,-12),textcoords='offset points')
    ax.annotate('B',b,xytext=(-14,8),textcoords='offset points')
    mid=p[50,1:3];ax.scatter(*mid,color=orange,s=55,zorder=5)
    ax.annotate(f't = 0.5\n({mid[0]:.4f}, {mid[1]:.4f})',mid,
                xytext=(8,10),textcoords='offset points',fontsize=11,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
    ax.set(title=title,xlabel='權重座標 1',ylabel='權重座標 2',xlim=(-.1,2.25 if name=='unequal' else 1.25),ylim=(-.1,1.3))
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15);ax.legend(loc='lower left',fontsize=10)
fig.suptitle('從原算子算出的 SLERP 路徑',fontsize=17)
save(fig,'slerp-geometry')
# TIES intermediate arrays.
op=D['operators'];raw=np.array(op['deltas']);trim=np.array(op['trimmed'])
mask=np.array(op['ties_mask']);selected=trim*mask;final=np.array(op['ties_delta'])[None]
def heat(ax,arr,title,labels,vmin=-6,vmax=6,cmap='RdBu_r',fmt='.3g'):
    im=ax.imshow(arr,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title,loc='left',pad=8)
    ax.set_yticks(range(len(labels)),labels);ax.set_xticks(range(8),range(1,9))
    for (i,j),v in np.ndenumerate(arr):
        color='white' if ((abs(v)>3.7 and cmap=='RdBu_r') or (v>9 and cmap=='YlGnBu')) else '#192b3a'
        if abs(v)<1e-12:v=0.0
        ax.text(j,i,format(v,fmt),ha='center',va='center',color=color,fontsize=11)
    return im
fig,axes=plt.subplots(4,1,figsize=(11,10),height_ratios=[3,3,3,1.4],layout='constrained')
heat(axes[0],raw,'原始 task vectors',['A','B','C'])
heat(axes[1],trim,'Trim：每份保留幅度最大的 4 項',['A','B','C'])
heat(axes[2],selected,'Elect Sign：只留下和總和方向一致的項目',['A','B','C'])
im=heat(axes[3],final,'Disjoint Merge：每個座標平均留下的非零更新',['合併'])
axes[3].set_xlabel('座標 j')
fig.colorbar(im,ax=axes,shrink=.55,pad=.025,label='更新量（正／負）')
fig.suptitle('TIES，density = 0.5、weights = 1、normalize = true',fontsize=16)
save(fig,'ties-steps')
# SCE variance selection is shared by all expert vectors.
var=np.array(op['sce_variance'])[None];selected=np.array(op['sce_selected'])
fig,axes=plt.subplots(3,1,figsize=(11,8),height_ratios=[1.4,3,1.4],layout='constrained')
heat(axes[0],var,'Select：跨專家變異最大的 4 個座標',['變異'],vmin=0,vmax=16,cmap='YlGnBu',fmt='.3g')
heat(axes[1],selected,'共用選擇遮罩後的 task vectors',['A','B','C'])
im=heat(axes[2],np.array(op['sce_delta'])[None],'Erase + merge：只合併方向一致的值',['合併'],fmt='.4g')
axes[2].set_xlabel('座標 j')
fig.colorbar(im,ax=axes[1:],shrink=.7,pad=.025,label='更新量')
w=op['sce_weights']
fig.suptitle('SCE：選座標看變異，配權重看平方量\n'
             f'ηA = {w[0]:.4f}    ηB = {w[1]:.4f}    ηC = {w[2]:.4f}',fontsize=16)
save(fig,'sce-steps')
# Exact expectation over all eight masks.
r=D['dare'];x=np.arange(3);fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
for off,key,label,col in [(-.25,'tau','原始 τ',gray),(0,'paper_expectation','投影片 1/d 縮放：期望',teal),
                         (.25,'mergekit_l1_expectation','0.1.5 L1 縮放：期望',orange)]:
    vals=r[key];bars=ax.bar(x+off,vals,.23,label=label,color=col)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=4,fontsize=11)
ax.set(xticks=x,xticklabels=['座標 1','座標 2','座標 3'],ylabel='更新值的期望',
       ylim=(0,8.8),title='τ = (1, 2, 7)、d = 0.5：列舉全部 8 種遮罩')
ax.legend(loc='upper left',fontsize=10);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
save(fig,'dare-expectation')
# Observed loss over the common joint task.
z=np.load(DATA/'toy-data.npz');cs=z['coefficients'];surface=z['mse_surface']
fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
im=ax.imshow(surface,origin='lower',extent=[0,1.5,0,1.5],aspect='equal',cmap='YlGnBu',vmin=0,vmax=5.25)
cont=ax.contour(cs,cs,surface,levels=[.1,.5,1,2,4],colors='#53636e',linewidths=.7)
ax.clabel(cont,inline=True,fontsize=9)
ax.plot([0,1],[1,0],color='white',lw=2.2,label='α + β = 1')
ax.scatter([.5],[.5],color=navy,edgecolors='white',s=75,zorder=4)
ax.annotate('50/50 平均\nMSE = 1.3090',(.5,.5),xytext=(.08,.25),
            arrowprops={'arrowstyle':'-','color':navy},
            bbox={'facecolor':'white','edgecolor':'none','alpha':.9},fontsize=11)
ax.scatter([1],[1],marker='*',color=orange,s=230,zorder=4)
ax.annotate('兩份更新完整相加\nMSE 約 0',(1,1),xytext=(.78,1.25),
            arrowprops={'arrowstyle':'-','color':navy},
            bbox={'facecolor':'white','edgecolor':'none','alpha':.9},fontsize=11)
ax.set(xlabel='α：A 更新的倍率',ylabel='β：B 更新的倍率',
       title='已訓練專家的更新倍率，與 625 點共同測試誤差')
fig.colorbar(im,ax=ax,label='MSE')
save(fig,'trained-toy')
# Gaussian OT moment alignment on actual generated point clouds.
z=np.load(DATA/'ot-data.npz');src=z['source'];tgt=z['target'];mapped=z['mapped']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,points,title,color,label in [(axes[0],src,'對齊前',orange,'source'),
                                   (axes[1],mapped,'高斯 OT 對齊後',teal,'mapped source')]:
    ax.scatter(tgt[:,0],tgt[:,1],s=6,alpha=.22,color=navy,label='target')
    ax.scatter(points[:,0],points[:,1],s=6,alpha=.22,color=color,label=label)
    ax.scatter(*tgt.mean(0),marker='+',s=150,color=navy,lw=2)
    ax.scatter(*points.mean(0),marker='x',s=90,color=color,lw=2)
    ax.set(title=title,xlabel='latent 座標 1',ylabel='latent 座標 2',
           xlim=(-5,10),ylim=(-4,5))
    ax.set_aspect('equal',adjustable='box');ax.legend(loc='upper right',fontsize=10);ax.grid(alpha=.15)
fig.suptitle('各 1,000 點：把 source 的均值與協方差對齊 target',fontsize=16)
save(fig,'gaussian-ot')
print('COMPLETE 7 FIGURES',flush=True)
