"""Additional source-page arithmetic and visual inspection of fixed trained cases."""
from pathlib import Path
import importlib.util,json,math
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/fall2017-gated-attention'
spec=importlib.util.spec_from_file_location('gated_train',ROOT/'experiments/fall2017_gated_attention_training.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
model=mod.AttentionReverser()
checkpoint=torch.load(OUT/'reversal-best.pt',map_location='cpu',weights_only=True)
model.load_state_dict(checkpoint['state_dict']);model.eval()
result=json.loads((OUT/'training-results.json').read_text(encoding='utf-8'))
cases=result['best']['long_test']['cases']
failure=next(c for c in cases if not c['greedy_exact'])
improved=next(c for c in cases if c['beam4_exact'] and not c['greedy_exact'])
@torch.no_grad()
def attention_case(case,tokens):
    src,lens,_=mod.batch([dict(source=case['source'],target=list(reversed(case['source'])))])
    states,keys,valid=model.encode(src,lens);h=model.initial[None,:]
    previous=torch.tensor([mod.BOS]);rows=[];score=0.
    for token in tokens:
        logits,h,a=model.step(previous,h,states,keys,valid)
        score+=float(torch.log_softmax(logits[0],0)[token]);rows.append(a[0].tolist())
        previous=torch.tensor([token])
    return dict(attention=rows,log_probability=score)
fg=attention_case(failure,failure['greedy_tokens'])
ig=attention_case(improved,improved['greedy_tokens'])
ib=attention_case(improved,improved['beam4_tokens'])
checks=[]
for name,case,calc in [('failure greedy',failure,fg),('improved greedy',improved,ig)]:
    n=len(case['source']);error=float(np.max(np.abs(np.array(case['attention'])[:,:n]-np.array(calc['attention']))))
    pe=abs(case['greedy_log_probability']-calc['log_probability'])
    assert error<1e-13 and pe<1e-13
    checks.append(dict(name=name,attention_max_error=error,logprob_error=pe))
assert abs(ib['log_probability']-improved['beam4_log_probability'])<1e-13
M=np.array([[0.,1.,0.,1.],[0.,2.,1.,0.]])
key=np.array([1.,2.]);score=key@M
z=50*score;y=np.exp(z-z.max());y=y/y.sum()
old=np.array([0.,0.,.5,.5]);interpolation=.5*y+.5*old
shift=np.r_[0.,interpolation[:-1]]
sharp=shift**50;sharp=sharp/sharp.sum()
source_case=dict(memory_columns=M.tolist(),key=key.tolist(),inner_product=score.tolist(),beta=50,
    content=y.tolist(),old_weights=old.tolist(),gate=.5,interpolation=interpolation.tolist(),
    boundary='Slide p55 depicts zero boundary for this right shift; paper Eq13 leaves boundary implicit.',
    shifted=shift.tolist(),gamma=50,sharpened=sharp.tolist())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
def heat(ax,source,output,attention,title):
    a=np.array(attention)
    im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set(xticks=range(len(source)),xticklabels=source,yticks=range(len(output)),yticklabels=output,
           xlabel='Source position / digit',ylabel='Generated token',title=title)
    return im
fig,ax=plt.subplots(figsize=(9,6))
im=heat(ax,failure['source'],failure['greedy'],fg['attention'],'Length 10: one repeated zero is omitted')
fig.colorbar(im,ax=ax,label='Attention probability',fraction=.035)
fig.tight_layout();fig.savefig(OUT/'long-reversal-attention.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(12,5.5))
heat(ax[0],improved['source'],improved['greedy'],ig['attention'],'Greedy: ... 0, 7, 7, EOS')
im=heat(ax[1],improved['source'],improved['beam4'],ib['attention'],'Beam 4: ... 0, 5, 7, EOS')
fig.subplots_adjust(left=.06,right=.9,bottom=.15,top=.88,wspace=.27)
cax=fig.add_axes([.92,.15,.015,.73]);fig.colorbar(im,cax=cax,label='Attention probability')
fig.savefig(OUT/'beam-reversal-attention.png',dpi=150);plt.close(fig)
saved=dict(source_page_55=source_case,failure=failure,improved=improved,
    failure_recomputed=fg,improved_greedy_recomputed=ig,improved_beam_recomputed=ib,checks=checks,
    beam_logprob_error=abs(ib['log_probability']-improved['beam4_log_probability']),
    length_results=[dict(length=n,examples=sum(len(c['source'])==n for c in cases),
        greedy_correct=sum(len(c['source'])==n and c['greedy_exact'] for c in cases),
        beam4_correct=sum(len(c['source'])==n and c['beam4_exact'] for c in cases)) for n in [8,9,10]])
(OUT/'supplemental-results.json').write_text(json.dumps(saved,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(source_page_55=source_case,checks=checks,length_results=saved['length_results']),ensure_ascii=False))
