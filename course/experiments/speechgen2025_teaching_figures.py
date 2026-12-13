"""Figures from the saved 2025 HW10 Mimi experiment."""
from pathlib import Path
import sys, json, wave
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/morning-spokenlm2026-deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from PIL import Image
FONT=FontProperties(fname=r'C:\Windows\Fonts\msjh.ttc')
plt.rcParams.update({'font.family':FONT.get_name(),'axes.unicode_minus':False,'font.size':12,'figure.facecolor':'#fcfcf8','axes.facecolor':'#fcfcf8','savefig.facecolor':'#fcfcf8'})
OUT=ROOT/'assets/experiments/morning-speechgen2025'
OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'experiments/output/morning-speechgen2025'
manifest=[]
def save(fig,name):
    p=OUT/(name+'.png')
    fig.savefig(p,dpi=150,bbox_inches='tight')
    plt.close(fig)
    im=Image.open(p); im.save(OUT/(name+'.webp'),quality=94)
    manifest.append({'path':str((OUT/(name+'.webp')).relative_to(ROOT)).replace('\\','/'),'width':im.width,'height':im.height})
tokens=np.load(DATA/'tokens-2s.npy')[0,:6,:10]
fig,ax=plt.subplots(figsize=(12.8,5.4))
for row in range(6):
    for col in range(10):
        ax.add_patch(Rectangle((col,row),1,1,facecolor='#f5dec3' if row==0 else '#d8e9ef',edgecolor='white',linewidth=2))
        ax.text(col+.5,row+.5,str(tokens[row,col]),ha='center',va='center',fontsize=14)
ax.set(xlim=(0,10),ylim=(6,0),xticks=np.arange(10)+.5,yticks=np.arange(6)+.5)
ax.set_xticklabels([str(i) for i in range(10)])
ax.set_yticklabels(['第 0 層（語意）']+[f'第 {i} 層（聲學）' for i in range(1,6)])
ax.set_xlabel('frame 索引；每前進一格，時間前進 0.08 秒',labelpad=14)
ax.set_title('2 秒音訊的實際 token：取前 6 層、前 10 個 frame',loc='left',pad=18,fontsize=18)
ax.tick_params(length=0,pad=8)
for s in ax.spines.values():s.set_visible(False)
fig.subplots_adjust(bottom=.22)
fig.text(.13,.005,'完整張量 [1, 32, 25]；橫向走時間，縱向換碼本。每格整數是該碼本的查表索引。',fontsize=12)
save(fig,'token-grid')
fig,ax=plt.subplots(figsize=(12.8,7))
for split in range(9):
    for layer in range(8):
        a=layer<split
        ax.add_patch(Rectangle((layer,split),1,1,facecolor='#ae554b' if a else '#32728b',edgecolor='white',linewidth=2))
        ax.text(layer+.5,split+.5,'A' if a else 'J',ha='center',va='center',color='white',fontsize=17,fontweight='bold')
    ax.text(8.22,split+.5,f'Alice {split} 層 / James {8-split} 層',va='center',fontsize=13)
ax.set(xlim=(0,11.4),ylim=(9,0),xticks=np.arange(8)+.5,yticks=np.arange(9)+.5)
ax.set_xticklabels([str(i) for i in range(8)])
ax.set_yticklabels([f'split = {i}' for i in range(9)])
ax.xaxis.tick_top();ax.xaxis.set_label_position('top');ax.set_xlabel('codebook layer',labelpad=12)
ax.tick_params(length=0,pad=7)
for s in ax.spines.values():s.set_visible(False)
fig.suptitle('往下移動 split：逐層把 James 換成 Alice',x=.125,ha='left',y=1.01,fontsize=19)
fig.text(.125,.01,'每一格涵蓋整段 85 個 frame；所有組合都是 [1, 8, 85]，解碼後約 6.8 秒。',fontsize=12)
save(fig,'mix-source-map')
def read(name):
    with wave.open(str(ROOT/'assets/audio/morning-speechgen2025'/name),'rb') as w:
        sr=w.getframerate(); a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)/32768
    return a,sr
fig,axes=plt.subplots(2,2,figsize=(13.8,7.8),sharex=True,sharey=True)
for row,name in enumerate(['English_speech','music']):
    for col,suffix in enumerate(['original-24k','q8']):
        a,sr=read(f'{name}-{suffix}.wav')
        a=a[:4*sr]
        axes[row,col].specgram(a,NFFT=512,Fs=sr,noverlap=384,cmap='magma',vmin=-100,vmax=-25)
        axes[row,col].set_ylim(0,12000)
        axes[row,col].set_title(('英文' if row==0 else '音樂')+('原音' if col==0 else '8 層 Mimi 重建'))
        axes[row,col].set_xlabel('時間（秒）')
        axes[row,col].set_ylabel('頻率（Hz）')
fig.suptitle('同一個 4 秒片段：重建前後的頻譜',x=.125,ha='left',fontsize=20)
fig.text(.125,.005,'固定窗長 512、步距 128、相同色階 -100 至 -25 dB。亮色表示該時間與頻率的能量較強。',fontsize=12)
fig.tight_layout(rect=(0,.035,1,.95))
save(fig,'reconstruction-spectrograms')
OLD=ROOT/'experiments/output/morning-spokenlm2026-full'
coords=np.load(OLD/'umap-coordinates.npz')
labels=np.array([x['emotion'] for x in json.loads((OLD/'emotion-selection.json').read_text(encoding='utf-8'))['selected']])
stats=json.loads((OLD/'plot-results.json').read_text(encoding='utf-8'))
colors={'Amused':'#d5a42c','Angry':'#c95f60','Disgusted':'#40978d','Neutral':'#4c83b4','Sleepy':'#9470ae'}
chinese={'Amused':'愉悅','Angry':'憤怒','Disgusted':'厭惡','Neutral':'平靜','Sleepy':'睏倦'}
fig,axes=plt.subplots(2,2,figsize=(13.5,10.4))
for ax,layer in zip(axes.flat,[0,6,16,31]):
    xy=coords[f'layer_{layer}']
    for label,color in colors.items():
        mask=labels==label
        ax.scatter(xy[mask,0],xy[mask,1],s=12,c=color,alpha=.68,linewidths=0,label=chinese[label]+' '+label)
    ratio=stats['layers'][str(layer)]['five_neighbor_same_label_fraction_in_256d']
    kind='語意碼本' if layer==0 else '聲學碼本'
    ax.set_title(f'第 {layer} 層（{kind}）・同類近鄰 {ratio:.1%}',loc='left',fontsize=14)
    ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2');ax.grid(alpha=.12);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
handles,names=axes[0,0].get_legend_handles_labels()
fig.legend(handles,names,loc='lower center',ncol=5,frameon=False,fontsize=10)
fig.suptitle('1,790 段官方情緒音訊：每一點是一段音訊的平均向量',fontsize=19)
fig.tight_layout(rect=(0,.05,1,.95))
save(fig,'emotion-umap')
(OUT/'figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False))
