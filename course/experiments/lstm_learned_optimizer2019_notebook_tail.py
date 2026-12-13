from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B='20261115-twentyseventh-lstm-meta2019'
OUT=Path('experiments/output/lstm-learned-optimizer-2019/notebook-seed73')
z=dict(np.load(OUT/'eval-fewshot-gates-s73.npz'))
v=z['ordinary_query_losses'][10];idx=int(np.argmax(v))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'figure.dpi':120})
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
order=np.argsort(v);ax[0].plot(np.arange(1,129),v[order],'o',ms=3,color='#38834f')
ax[0].scatter([128],[v[idx]],color='#b84a3a',s=50,zorder=4)
ax[0].annotate('task 12: 367.54',xy=(128,v[idx]),xytext=(63,75),arrowprops={'arrowstyle':'->','color':'#b84a3a'},color='#962f22')
ax[0].axhline(v.mean(),ls='--',color='#277da8',label='Mean 3.2767')
ax[0].axhline(np.median(v),ls=':',color='#555555',label='Median 0.3340')
ax[0].set_yscale('log');ax[0].set_xlabel('Test tasks sorted by loss');ax[0].set_ylabel('Query half-MSE after 10 updates');ax[0].legend(loc='upper left')
curve=z['ordinary_query_losses'][:,idx];ax[1].plot(curve,color='#b84a3a',label='Task 12')
ax[1].plot(np.median(z['ordinary_query_losses'],axis=1),color='#38834f',label='Median of all 128 tasks')
ax[1].axvline(10,ls=':',color='gray');ax[1].set_yscale('log');ax[1].set_xlabel('Inner updates');ax[1].set_ylabel('Query half-MSE');ax[1].legend()
for a in ax:a.grid(alpha=.2)
fig.tight_layout()
metrics={'seed':73,'selected_outer_step':200,'mean':float(v.mean()),'median':float(np.median(v)),'worst_task_index':idx,'worst_loss':float(v[idx]),'worst_fraction_of_total_loss':float(v[idx]/v.sum()),'mean_of_other_127_tasks':float(np.delete(v,idx).mean()),'new_outer_updates':0}
print(json.dumps(metrics,ensure_ascii=False))
# EXPORT
dest=Path('assets/experiments/lstm-learned-optimizer-2019/23-notebook-tail.png')
fig.savefig(dest,dpi=150,bbox_inches='tight',facecolor='white')
plt.close(fig)
from PIL import Image
w,h=Image.open(dest).size
p=Path('sources/notes')/(B+'-computed-assets.json');a=json.loads(p.read_text(encoding='utf8'))
entry={'key':'23-notebook-tail','kind':'computed','path':dest.as_posix(),'width':w,'height':h,'alt':'新種子73的Gate-LSTM：左圖逐任務第十步query損失，右圖最差任務與全部任務中位數的五十步軌跡。','caption':'128個固定test任務中，index12的第十步損失為367.537，占總損失87.63%；正式平均3.2767與中位數0.3340都保留。右圖從同一個選定模型繼續跑到50步。','native_reviewed':False,'data':'experiments/output/lstm-learned-optimizer-2019/notebook-seed73/tail-diagnostic.json'}
a['assets']=[x for x in a['assets'] if x['key']!=entry['key']]+[entry];a['count']=len(a['assets']);p.write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'figure':entry,'training_updates_added':0},ensure_ascii=False))
