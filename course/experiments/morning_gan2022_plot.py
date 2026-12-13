from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'assets/experiments/morning-gan2022';out.mkdir(parents=True,exist_ok=True)
data=json.loads((ROOT/'experiments/output/morning-gan2022/results.json').read_text(encoding='utf-8'))
font=FontProperties(fname='C:/Windows/Fonts/msjh.ttc')
plt.rcParams['font.family']=font.get_name()
plt.rcParams['axes.unicode_minus']=False
colors=['#128e87','#845ab5','#d76d32','#1e5caf']
labels=['Clipping c=0.001','Clipping c=0.01','Clipping c=0.1','Gradient penalty λ=10']
fig,ax=plt.subplots(figsize=(10.4,6.1),dpi=150)
fig.subplots_adjust(left=.115,right=.97,top=.82,bottom=.22)
for arm,color,label in zip(data['arms'],colors,labels):
    ax.semilogy(range(1,6),arm['profiles'][-1]['activation_gradient_norms'],
                marker='o',lw=2.3,ms=6,color=color,label=label)
ax.set_xticks(range(1,6),['1\n8×32×32','2\n16×16×16','3\n32×8×8','4\n64×4×4','5\n1×1×1'])
ax.set_ylim(1e-9,4)
ax.set_yticks([1e-9,1e-7,1e-5,1e-3,1e-1,1], ['1e-9','1e-7','1e-5','1e-3','1e-1','1'])
ax.set_xlim(.8,5.2)
ax.set_ylabel('逐張 activation 梯度的 L2 norm，再取 batch 平均',fontsize=10)
ax.set_xlabel('層號與每張圖的 activation shape（由輸入端走向分數端）',fontsize=10)
ax.grid(axis='y',alpha=.22)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower right',fontsize=9,framealpha=.95)
fig.suptitle('同一個五層 critic：梯度怎麼傳回前層',fontsize=17,x=.115,ha='left',y=.965)
fig.text(.115,.89,'320 張訓練圖 · 每組 D 更新 200 次、G 更新 40 次 · RMSprop，learning rate 0.00005',fontsize=10,color='#45566a')
fig.text(.115,.075,'Lreal = -mean D(x)；固定 B=16，conv1–4 在 LeakyReLU 後取樣，conv5 取原始分數。\n逐張將 C×H×W 攤平後取 L2 norm；因此最後一層的 norm 都等於 1/16=0.0625。',fontsize=9.5,color='#45566a')
fig.savefig(out/'activation-gradients.png',facecolor='white')
plt.close(fig)
font_title=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',24)
font_small=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',17)
canvas=Image.new('RGB',(1090,695),'white');draw=ImageDraw.Draw(canvas)
draw.text((25,12),'固定 32 個噪聲：各組第 200 次 critic 更新後的輸出',font=font_title,fill='#172b44')
for i,(arm,label) in enumerate(zip(data['arms'],labels)):
    x=25+(i%2)*540;y=60+(i//2)*300
    draw.text((x,y),label,font=font_small,fill=colors[i])
    with Image.open(ROOT/arm['samples']) as im:canvas.paste(im,(x,y+28))
draw.text((25,665),'G 共更新 40 次；同一格使用相同 z。每小格為 64×64 原生輸出。',font=font_small,fill='#45566a')
canvas.save(out/'generated-samples.webp',quality=95)

print('Wrote assets/experiments/morning-gan2022/activation-gradients.png and generated-samples.webp')
