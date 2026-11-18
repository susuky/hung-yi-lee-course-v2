"""Figures and extra forward passes for the saved Gated RNN 2017 run."""
from pathlib import Path
import json,sys,math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from gated_rnn2017 import OUT, ROOT, DTYPE, MEM_KINDS, load_cell, softmax, save_json, GEN_NAMES
torch.set_num_threads(2)
ASSET=ROOT/'assets/experiments/gated-rnn-sequence-generation-2017'
ASSET.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#faf9f5','axes.facecolor':'#faf9f5','axes.labelcolor':'#243342','text.color':'#243342','xtick.color':'#243342','ytick.color':'#243342','savefig.facecolor':'#faf9f5'})
colors=['#3c6e91','#7c71a8','#2d8b78','#c05f3f','#c18d2e','#8b4770']
labels=['tanh RNN','LSTM: bias 0','LSTM: bias 1','LSTM: f = 1','LSTM: no output tanh','GRU']
R=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
M=json.loads((OUT/'mechanisms.json').read_text(encoding='utf-8'))
manifest=[]
def save(fig,stem):
    fig.savefig(ASSET/(stem+'.png'),dpi=135,bbox_inches='tight')
    im=Image.open(ASSET/(stem+'.png')).convert('RGB')
    im.save(ASSET/(stem+'.webp'),quality=92)
    manifest.append({'path':str((ASSET/(stem+'.webp')).relative_to(ROOT)).replace('\\','/'),'png':str((ASSET/(stem+'.png')).relative_to(ROOT)).replace('\\','/'),'width':im.width,'height':im.height})
    plt.close(fig)
def bars_text(ax,rects,fmt='{:.1f}'):
    for r in rects:
        h=r.get_height();ax.text(r.get_x()+r.get_width()/2,h,fmt.format(h),ha='center',va='bottom',fontsize=10)

# A concrete sequence used in all six trained memory models.
tr=np.load(OUT/'lstm-f1-forward.npz')
tok=tr['trace_tokens']
fig,ax=plt.subplots(figsize=(12,2.8));ax.set_xlim(-.6,len(tok)-.4);ax.set_ylim(-.7,1.15);ax.axis('off')
for j,t in enumerate(tok):
    color='#2d8b78' if t<8 else '#c18d2e' if t==11 else '#d8dde0'
    ax.add_patch(plt.Rectangle((j-.44,0),.88,.56,color=color))
    label=f'W{t}' if t<8 else 'READ' if t==11 else 'ABC'[t-8]
    ax.text(j,.28,label,ha='center',va='center',color='white' if t<8 else '#243342',fontsize=11)
    ax.text(j,-.2,str(j+1),ha='center',fontsize=10)
ax.annotate('latest WRITE = 1',xy=(8,.59),xytext=(9.7,.94),arrowprops={'arrowstyle':'->','color':'#243342'},ha='center')
ax.text(0,-.6,'W2 → W5 → W1; noise A/B/C; predict 1 only at READ.',fontsize=13)
ax.set_title('Selective memory: overwrite when a WRITE token arrives',pad=18)
save(fig,'01-memory-task')

fig,ax=plt.subplots(figsize=(11,5.4))
for k,c,l in zip(MEM_KINDS,colors,labels):
    hist=R['memory'][k]['history'];ax.plot([v['step'] for v in hist],[v['dev']['loss'] for v in hist],'-o',color=c,label=l,markersize=4)
ax.set_yscale('log');ax.set_xlabel('Optimizer updates');ax.set_ylabel('Development cross-entropy');ax.set_title('Same batches, same 1,200 updates, six recurrent cells');ax.legend(ncol=2,fontsize=10);ax.grid(alpha=.2)
save(fig,'02-memory-learning')

fig,ax=plt.subplots(figsize=(11,5.4))
Ls=[30,48,96,192]
for k,c,l in zip(MEM_KINDS,colors,labels):
    ys=[100*R['memory'][k]['splits'][f'hold{n}']['accuracy'] for n in Ls]
    ax.plot(range(4),ys,'-o',label=l,color=c,markersize=6,alpha=.85)
    if k in ('lstm-no-forget','lstm-no-output-tanh'):
        for x,y in enumerate(ys[2:],start=2):ax.annotate(f'{y:.2f}%',(x,y),xytext=(7,7),textcoords='offset points',color=c,fontsize=10)
ax.set_xticks(range(4),Ls);ax.set_ylim(0,108);ax.set_xlabel('Sequence length (one WRITE, then noise until READ)');ax.set_ylabel('Correct / 256 (%)');ax.set_title('Longer holds expose two ablations');ax.legend(ncol=2,loc='lower left',fontsize=10);ax.grid(axis='y',alpha=.2)
save(fig,'03-memory-holds')

fig,axes=plt.subplots(5,1,figsize=(12,10),sharex=True)
for ax,key in zip(axes,['f','i','o','c','h']):
    a=tr['trace_'+key][0].T
    kw={'vmin':0,'vmax':1,'cmap':'viridis'} if key in ['f','i','o'] else {'vmin':-max(abs(a.min()),abs(a.max())),'vmax':max(abs(a.min()),abs(a.max())),'cmap':'RdBu_r'}
    im=ax.imshow(a,aspect='auto',**kw);ax.set_ylabel(key);ax.set_yticks([0,7,15],[1,8,16]);fig.colorbar(im,ax=ax,fraction=.018,pad=.02)
    for t in [0,3,8]:ax.axvline(t-.5,color='#c18d2e',alpha=.8,linewidth=1)
axes[0].set_title('LSTM (bias 1): all 16 units, all 16 time steps')
axes[-1].set_xticks(range(len(tok)),[f'W{t}' if t<8 else 'READ' if t==11 else 'ABC'[t-8] for t in tok],rotation=45,ha='right')
axes[-1].set_xlabel('WRITE tokens at steps 1, 4, 9')
fig.tight_layout();save(fig,'04-lstm-trace')

data=np.load(OUT/'memory-data.npz')
ix=np.array([np.flatnonzero(data['hold192_labels']==i)[0] for i in range(8)])
long_stats={}
fig,axes=plt.subplots(1,2,figsize=(12,5))
for k,col in [('lstm-f1',colors[2]),('lstm-no-forget',colors[3]),('lstm-no-output-tanh',colors[4])]:
    m=load_cell(k,k)
    with torch.no_grad():
        _,tt=m.sequence(F.one_hot(torch.tensor(data['hold192_tokens'][ix]),12).to(DTYPE),True)
    arr={key:v.numpy() for key,v in tt.items()}
    np.savez_compressed(OUT/(k+'-hold192-trace.npz'),indices=ix,tokens=data['hold192_tokens'][ix],labels=data['hold192_labels'][ix],**arr)
    long_stats[k]={}
    for ax,key in zip(axes,['c','h']):
        rms=np.sqrt(np.mean(arr[key]**2,axis=(0,2)))
        long_stats[k][key+'_rms']=rms
        ax.plot(np.arange(1,193),rms,label=k,color=col)
        ax.set_xlabel('Time step');ax.set_ylabel(f'RMS({key}) over 8 examples × 16 units');ax.grid(alpha=.2)
    long_stats[k]['final_correct']=int((arr['logits'][:,-1].argmax(1)==data['hold192_labels'][ix]).sum())
axes[0].set_title('Cell state scale');axes[1].set_title('State exposed to readout');axes[0].legend(fontsize=9);fig.suptitle('Saved models on one fixed example per WRITE class',fontsize=15);fig.tight_layout()
save(fig,'05-long-hold-state-scale')

fig,ax=plt.subplots(figsize=(10,5))
t=np.arange(0,51)
for bias,col in [(0,colors[0]),(1,colors[2]),(2,colors[4])]:
    f=M['forget_bias_retention'][str(bias)]['forget_gate'];ax.plot(t,f**t,color=col,label=f'bias {bias}: f = {f:.4f}')
ax.set_yscale('log');ax.set_xlabel('Number of repeated steps');ax.set_ylabel('Direct-path multiplier f^k');ax.set_title('A positive initial bias lengthens the initial memory scale');ax.grid(alpha=.2);ax.legend()
save(fig,'06-forget-retention')

fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(3)
for off,key,col in [(-.25,'c_previous','#aab8c2'),(0,'c',colors[2]),(.25,'h',colors[4])]:
    rr=ax.bar(x+off,[v[key] for v in M['scalar_lstm']],.24,label=key,color=col)
    for r in rr:ax.text(r.get_x()+r.get_width()/2,r.get_height()+(.025 if r.get_height()>=0 else -.025),f'{r.get_height():.3f}',ha='center',va='bottom' if r.get_height()>=0 else 'top',fontsize=10)
ax.axhline(0,color='#53626d',linewidth=.8);ax.set_xticks(x,['keep','replace','hide output']);ax.set_ylim(-.65,1.08);ax.set_title('Same old memory, three different gate settings');ax.legend(ncol=3)
save(fig,'07-scalar-gates')

fig,ax=plt.subplots(figsize=(8.5,4.5));v=M['lstm_jacobian'];rr=ax.bar(['direct c-path: f1 × f2','full derivative: dc2/dc0'],[v['direct_path_product'],v['full_unrolled_derivative']],color=[colors[0],colors[2]],width=.55);bars_text(ax,rr,'{:.6f}');ax.set_ylim(0,.75);ax.set_ylabel('Sensitivity');ax.set_title('The h → gate routes also contribute to the gradient')
save(fig,'08-full-vs-direct-gradient')

fig,ax=plt.subplots(figsize=(10,4.7));rr=ax.barh(labels,[R['memory'][k]['parameter_count'] for k in MEM_KINDS],color=colors)
for r in rr:ax.text(r.get_width()+20,r.get_y()+r.get_height()/2,str(int(r.get_width())),va='center')
ax.set_xlim(0,2350);ax.set_xlabel('Trainable scalar parameters (including readout)');ax.invert_yaxis();ax.set_title('Hidden width 16, input width 12, output width 8')
save(fig,'09-parameter-counts')

fig,ax=plt.subplots(figsize=(10,5.2));x=np.arange(3)
for offset,feedback,col in [(-.19,'hard',colors[2]),(.19,'soft',colors[3])]:
    ys=[100*R['grammar'][k]['feedback'][feedback]['exact_valid_rate'] for k in ['teacher','scheduled','model']]
    rr=ax.bar(x+offset,ys,.36,label=feedback+' feedback',color=col);bars_text(ax,rr,'{:.2f}%')
ax.set_xticks(x,['Teacher forcing','Scheduled: 1 → 0.5','Always model']);ax.set_ylim(0,113);ax.set_ylabel('Exactly valid sentence / 2,048 (%)');ax.set_title('Four valid sentences; identical evaluation sampling uniforms');ax.legend(loc='upper right',fontsize=10)
save(fig,'10-token-feedback')

m=load_cell('lstm-f1','grammar-teacher',8,7)
with torch.no_grad():
    h0=torch.zeros((1,16),dtype=DTYPE);c0=torch.zeros_like(h0)
    h1,c1,_=m.step(F.one_hot(torch.tensor([0]),8).to(DTYPE),h0,c0)
    p1=torch.softmax(m.readout(h1),-1)
    inp=torch.cat([F.one_hot(torch.tensor([1,2]),8).to(DTYPE),torch.cat([torch.zeros((1,1),dtype=DTYPE),p1],-1)],0)
    h2,c2,_=m.step(inp,h1.repeat(3,1),c1.repeat(3,1))
    p2=torch.softmax(m.readout(h2),-1).numpy()
branch={'first_probabilities':p1.numpy()[0],'input_vectors':inp.numpy(),'second_probabilities':p2,'first_h':h1.numpy()[0],'first_c':c1.numpy()[0],'second_h':h2.numpy(),'second_c':c2.numpy()}
save_json(OUT/'grammar-feedback-branches.json',branch)
fig,ax=plt.subplots(figsize=(10,5));x=np.arange(3)
for off,j,col in [(-.19,2,colors[0]),(.19,3,colors[4])]:
    rr=ax.bar(x+off,100*p2[:,j],.36,label=GEN_NAMES[j+1],color=col);bars_text(ax,rr,'{:.2f}%')
ax.set_xticks(x,['Feed selected I','Feed selected you','Feed full distribution']);ax.set_ylabel('Next-token probability (%)');ax.set_ylim(0,114);ax.set_title('At step 2, the selected first token resolves the branch');ax.legend()
save(fig,'11-grammar-branch-probabilities')

fig,ax=plt.subplots(figsize=(10,4.8))
for route,col in [('teacher',colors[2]),('scheduled',colors[4]),('model',colors[3])]:
    hist=R['grammar'][route]['history'];ax.plot([v['step'] for v in hist],[v['gold_prefix_nll_after_update'] for v in hist],'-o',label=route,color=col,markersize=4)
ax.axhline(math.log(2)/2,color='#647382',linestyle='--',label='balanced four-sentence optimum: ln(2)/2');ax.set_xlabel('Optimizer updates');ax.set_ylabel('Mean NLL on the four gold sequences');ax.set_ylim(.25,2.25);ax.set_title('Gold-prefix likelihood during the 600-update run');ax.legend(fontsize=10);ax.grid(alpha=.2)
save(fig,'12-grammar-learning')

A=M['attention'];fig,axes=plt.subplots(1,2,figsize=(11,4.8));x=np.arange(4);rr=axes[0].bar(x,A['alpha'],color=colors[0]);bars_text(axes[0],rr,'{:.3f}');axes[0].set_xticks(x,[f'h{i+1}\nscore {s:.2f}' for i,s in enumerate(A['scores'])]);axes[0].set_ylim(0,.55);axes[0].set_ylabel('Softmax weight');axes[0].set_title('Scores → weights')
H=np.array(A['H']);c=np.array(A['context']);axes[1].scatter(H[:,0],H[:,1],s=120,color=colors[0])
for i,h in enumerate(H):axes[1].annotate(f'h{i+1}',h,xytext=(6,6),textcoords='offset points')
axes[1].scatter(*c,s=150,marker='*',color=colors[3],label=f'context ({c[0]:.3f}, {c[1]:.3f})');axes[1].set_xlim(-1.3,1.4);axes[1].set_ylim(-.2,1.3);axes[1].set_title('Weighted context');axes[1].legend(fontsize=9);axes[1].grid(alpha=.2);fig.tight_layout();save(fig,'13-attention-calculation')

fig,axes=plt.subplots(1,3,figsize=(12,4.7))
for ax,(name,v) in zip(axes,M['coverage'].items()):
    a=np.array(v['alpha']);ax.imshow(a,vmin=0,vmax=1,cmap='Blues')
    for (i,j),val in np.ndenumerate(a):ax.text(j,i,f'{val:g}',ha='center',va='center',color='white' if val>.6 else '#243342')
    ax.set_xticks(range(4),[f'h{i+1}' for i in range(4)]);ax.set_yticks(range(4),[f'word {i+1}' for i in range(4)])
    ax.set_title(f'{name}\ncoverage loss = {v["penalty"]:g}');ax.set_xlabel('Column sums: '+', '.join(f'{z:g}' for z in v['column_sums']))
fig.tight_layout();save(fig,'14-coverage')

B=M['beam'];fig,ax=plt.subplots(figsize=(10,4.8));cols=[colors[2] if s=='BBB' else colors[3] if s=='ABB' else '#aab8c2' for s in B['sequences']]
rr=ax.bar(B['sequences'],B['sequence_probabilities'],color=cols);bars_text(ax,rr,'{:.3f}');ax.set_ylim(0,.39);ax.set_ylabel('Whole-sequence probability');ax.set_title('Greedy chooses ABB; beam size 2 keeps the route to BBB');save(fig,'15-exhaustive-probabilities')
fig,axes=plt.subplots(1,3,figsize=(12,5))
for t,(ax,st) in enumerate(zip(axes,B['beam_steps'])):
    seq=[a[0] for a in st['candidates']];p=[a[1] for a in st['candidates']];kept={a[0] for a in st['kept']}
    rr=ax.barh(seq,p,color=[colors[2] if s in kept else '#c6cdd1' for s in seq])
    for r in rr:ax.text(r.get_width()+.01,r.get_y()+r.get_height()/2,f'{r.get_width():.3f}',va='center',fontsize=11)
    ax.set_xlim(0,.72 if t==0 else .45);ax.invert_yaxis();ax.set_title(f'Step {t+1}');ax.set_xlabel('Prefix probability')
fig.suptitle('Keep the best two complete prefixes after each expansion',fontsize=15);fig.tight_layout();save(fig,'16-beam-expansion')

P=M['policy'];fig,ax=plt.subplots(figsize=(10,4.8));h=P['history'];ax.plot([v['step'] for v in h],[v['expected_reward'] for v in h],'-o',color=colors[2],label='expected reward',markersize=4);ax.plot([v['step'] for v in h],[v['probability_BBB'] for v in h],'-s',color=colors[0],label='P(BBB)',markersize=4);ax.set_xlabel('Exact gradient-ascent updates');ax.set_ylabel('Value');ax.set_title('Reward(BBB)=1, reward(ABB)=0.25; other rewards=0');ax.legend();ax.grid(alpha=.2);save(fig,'17-policy-updates')
fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(7);ax.bar(x,P['gradient'],color=colors[0],label='exact policy-gradient sum');ax.scatter(x,P['finite_difference_gradient'],marker='x',s=70,color=colors[3],label='central finite difference');ax.set_xticks(x,['BOS']+P['prefixes'][1:]);ax.set_xlabel('Prefix whose B logit is updated');ax.set_ylabel('d(expected reward)/d(logit)');ax.set_ylim(-.01,.215);ax.set_title('The reward stays discrete; the sequence probabilities are differentiable');ax.legend(fontsize=10);save(fig,'18-policy-gradient')

U=np.array([[1.,2.],[-1.,.5]]);hv=np.array([.8,-.4]);rv=np.array([.1,.9]);before=U@(rv*hv);after=rv*(U@hv)
reset={'U':U,'h':hv,'r':rv,'reset_before':before,'reset_after':after,'candidate_before':np.tanh(before),'candidate_after':np.tanh(after)}
save_json(OUT/'gru-reset-order.json',reset)
fig,ax=plt.subplots(figsize=(9,4.7));x=np.arange(2)
for off,a,col,lab in [(-.19,before,colors[0],'U (r * h)'),(.19,after,colors[4],'r * (U h)')]:
    rr=ax.bar(x+off,a,.36,label=lab,color=col)
    for r in rr:ax.text(r.get_x()+r.get_width()/2,r.get_height()-.025,f'{r.get_height():.2f}',ha='center',va='top')
ax.axhline(0,color='#647382',linewidth=.8);ax.set_xticks(x,['coordinate 1','coordinate 2']);ax.set_ylim(-1.08,.2);ax.set_ylabel('Candidate pre-activation, input term = 0');ax.set_title('Moving the reset gate across a matrix changes the calculation');ax.legend();save(fig,'19-gru-reset-order')

extra={'long_hold_trace_indices':ix,'long_hold_state_statistics':long_stats,'grammar_branches_file':'grammar-feedback-branches.json','reset_order_file':'gru-reset-order.json','figures':manifest}
save_json(OUT/'analysis.json',extra)
save_json(ROOT/'sources/notes/20261114-eighteenth-gated-rnn2017-figure-manifest.json',manifest)
print(json.dumps({'figures':len(manifest),'grammar_first':branch['first_probabilities'].tolist(),'grammar_second':p2.tolist(),'long_hold_end':{k:{'c_rms':v['c_rms'][-1],'h_rms':v['h_rms'][-1],'correct':v['final_correct']} for k,v in long_stats.items()}},ensure_ascii=False))
