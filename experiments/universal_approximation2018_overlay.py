"""Overlay all three HW1-1 architectures on each target, using fixed seed 11."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path('experiments').resolve()))
import universal_approximation2018_figures as f
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
fig,axes=plt.subplots(2,1,figsize=(10,8.5))
for ax,fn,title in zip(axes,['square','cos4pi'],['x squared','cos(4 pi x)']):
 for i,arch in enumerate(f.ARCHS):
  z=np.load(f.OUT/f'refined-{fn}-{arch}-seed-11.npz')
  x=z['test_x'].ravel()
  if i==0:ax.plot(x,z['test_y'].ravel(),color='#222',lw=3,alpha=.65,label='target')
  ax.plot(x,z['test_prediction'].ravel(),color=f.COL[i],ls=['-','--',':'][i],label=f.LABEL[i])
 ax.set_xlabel('x');ax.set_ylabel('output');ax.set_title(title+' / fixed seed 11 / after refinement');ax.legend(ncols=2)
f.savefig(fig,'21-target-overlays')
p=f.OUT/'figure-manifest.json';d=json.loads(p.read_text(encoding='utf-8'))
d['figures']=[r for r in d['figures']if r['name']!='21-target-overlays']+f.manifest
d['overlay_provenance']={'seed':11,'selection':'same seed chosen in advance for all architectures; all three seeds shown in figures 14 and 15','stage':'best validation checkpoint after refinement'}
p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Preserve the chart's original text pixels after native inspection found dropped glyphs in the lossy export.
for name in ['13-cos4pi-learning','21-target-overlays']:
 with Image.open(f.FIG/(name+'.png'))as im:im.convert('RGB').save(f.ASSET/(name+'.webp'),lossless=True,method=6)
print(json.dumps({'figure':f.manifest[-1],'lossless_exports':['13-cos4pi-learning','21-target-overlays']},ensure_ascii=False))
