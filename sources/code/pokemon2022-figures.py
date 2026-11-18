"""Render figures from the exact eight-example experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
ROOT=Path(__file__).resolve().parents[2]
d=json.loads((ROOT/'sources/notes/pokemon2022-experiment-20261112.json').read_text(encoding='utf-8'))
OUT=ROOT/'assets/experiments/pokemon2022';OUT.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':'Microsoft JhengHei','font.size':13,'axes.titlesize':17,'axes.labelsize':13,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
blue='#1769aa'; orange='#c85a17'; purple='#7650a0'; gray='#607080'
h=np.array(d['thresholds']); risk=np.array(d['threshold_population_errors'])
edges=np.array([v['edge_count'] for v in d['population']])
labels=np.array([v['label']=='Digimon' for v in d['population']])
fig,ax=plt.subplots(2,1,figsize=(12,7.8),gridspec_kw={'height_ratios':[1,1.3]})
for y,name,color in [(0,'寶可夢',blue),(1,'數碼寶貝',orange)]:
    chosen=labels==y
    ax[0].scatter(edges[chosen],np.full(chosen.sum(),y),c=color,s=130,label=name,zorder=3)
ax[0].axvline(3500,c=purple,ls='--',lw=2,label='門檻 h = 3500')
ax[0].scatter([5000],[0],s=290,facecolors='none',edgecolors='#b51d2c',lw=2,zorder=4)
ax[0].annotate('這張寶可夢被判成數碼寶貝',(5000,0),xytext=(5900,-.4),arrowprops={'arrowstyle':'->','color':'#b51d2c'},color='#b51d2c',fontsize=12)
ax[0].set(yticks=[0,1],yticklabels=['寶可夢','數碼寶貝'],ylim=(-.65,1.65),xlim=(0,10500),xlabel='邊緣像素數 e(x)',title='自訂的八筆母體：門檻右側判成數碼寶貝')
ax[0].legend(loc='upper right',ncol=3,fontsize=10)
ax[1].plot(h,risk,color=blue,marker='o',lw=2)
ax[1].scatter([3500,5500],[.125,.125],s=110,color=purple,zorder=4)
ax[1].annotate('最低錯誤率 1/8 = 12.5%',(3500,.125),xytext=(1400,.03),arrowprops={'arrowstyle':'->'},fontsize=12)
ax[1].set(xlabel='候選門檻 h',ylabel='八筆母體上的錯誤率',title='九個候選中，3500 與 5500 都錯一筆',xticks=h,xticklabels=[str(x) for x in h],ylim=(0,.55))
ax[1].yaxis.set_major_formatter(ticker.PercentFormatter(1))
fig.tight_layout(pad=2);fig.savefig(OUT/'threshold-errors.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
for ax,key,title in zip(axes,['mixed_A','all_digimon_B'],['抽樣 A：三張寶可夢、一張數碼寶貝','抽樣 B：四張數碼寶貝']):
    s=d['samples'][key]
    ax.plot(h,s['training_error_by_threshold'],c=blue,marker='o',lw=2,label='四筆訓練資料')
    ax.plot(h,risk,c=orange,marker='s',ls='--',lw=2,label='八筆母體')
    ax.axvline(s['selected_threshold'],c=purple,ls=':',lw=2)
    ax.scatter([s['selected_threshold']],[s['training_error']],s=150,c=blue,zorder=4)
    ax.scatter([s['selected_threshold']],[s['population_error']],s=150,c=orange,zorder=4)
    ax.set(title=title,xlabel='候選門檻 h',ylim=(-.04,1.04),xticks=[1,3500,5500,10000])
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.text(.04,.95,f"選中 h = {s['selected_threshold']}\n訓練：{s['training_error']:.1%}\n母體：{s['population_error']:.1%}",transform=ax.transAxes,va='top',bbox={'facecolor':'white','edgecolor':'#ddd','alpha':.95})
axes[0].set_ylabel('錯誤率');axes[1].legend(loc='upper right',fontsize=11)
fig.suptitle('訓練資料同樣四筆，選出的門檻卻差很多',fontsize=19)
fig.tight_layout(rect=(0,0,1,.94),pad=2);fig.savefig(OUT/'sample-comparison.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(12,6.3))
ns=[r['N'] for r in d['rows']]
for field,name,color in [('constant_expected_population_error','固定猜同一類（2 個候選）',gray),('threshold_expected_population_error','一道門檻（9 個候選）',blue),('lookup_expected_population_error','八個位置各自選標籤（256 個候選）',orange)]:
    vals=[r[field] for r in d['rows']]
    ax.plot(ns,vals,'o-',c=color,lw=2.5,ms=7,label=name)
    if field!='constant_expected_population_error':
        for n,v in zip(ns,vals):
            ax.annotate(f'{v:.1%}',(n,v),xytext=(0,10 if field.startswith('lookup') else -20),textcoords='offset points',ha='center',color=color,fontsize=11)
ax.axhline(.125,c=blue,ls=':',alpha=.65,label='門檻模型能達到的最低母體錯誤率')
ax.set(xlabel='獨立、有放回抽取的訓練筆數 N',ylabel='對所有可能訓練集取平均的母體錯誤率',title='資料少時，一道門檻的限制有幫助；資料變多後，較大的模型能超越它',xticks=ns,ylim=(0,.57))
ax.yaxis.set_major_formatter(ticker.PercentFormatter(1));ax.legend(loc='upper right',bbox_to_anchor=(1,.91),fontsize=11)
fig.text(.08,.015,'精確枚舉所有樣本計數並按多項分布加權；八個教學例子等機率。表格模型未見過的位置先猜寶可夢。',fontsize=10,color='#4a4a4a')
fig.tight_layout(rect=(0,.05,1,1),pad=2);fig.savefig(OUT/'complexity-samples.png',dpi=160);plt.close(fig)
print(json.dumps({'figures':[{'path':str(p.relative_to(ROOT)).replace('\\','/'),'bytes':p.stat().st_size} for p in OUT.glob('*.png')]}),flush=True)
