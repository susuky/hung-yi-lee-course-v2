"""Plots for the current numerical examples and fixed Listen/Translate runs."""
from pathlib import Path
import json, wave
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(fig,path):
 fig.savefig(path,dpi=150);plt.close(fig)
def example_figures(g,directory=BASE):
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 q=g['preemphasis_frames'];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 ax[0].plot(q['input'],'o-',label='Original')
 ax[0].plot(q['preemphasis'],'s-',label=f"Pre-emphasis a={q['coefficient']:g}")
 ax[0].set(xlabel='Sample',ylabel='Amplitude',title='A difference emphasizes rapid changes');ax[0].legend(fontsize=9)
 for i,p in enumerate(q['power']):ax[1].plot(q['frequency_hz'],p,'o-',label=f'Frame {i}')
 ax[1].set(xlabel='Frequency (Hz)',ylabel='Squared FFT magnitude',title=f"{q['frame_length']} samples, Hamming, FFT {q['fft_size']}");ax[1].legend(fontsize=9)
 save(fig,directory/'03-preemphasis-power.png')
 q=g['mel_dct'];fig,ax=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
 for a,data,title in zip(ax,[q['band_energy'],q['log_energy'],q['cepstra']],['Band energies','Natural log energies','Orthonormal DCT']):
  a.bar(np.arange(len(data)),data,color=['#277c8e','#e5a144']);a.set_xticks(np.arange(len(data)));a.set(title=title,xlabel='Index')
  for i,v in enumerate(data):a.text(i,v,f'{v:.4f}',ha='center',va='bottom' if v>=0 else 'top')
  lo,hi=min(0,min(data)),max(0,max(data));span=max(hi-lo,1);a.set_ylim(lo-.2*span,hi+.25*span)
 save(fig,directory/'04-mel-dct.png')
 q=g['delta_cmn'];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 ax[0].plot(q['input'],'o-',label='Input');ax[0].plot(q['first'],'s-',label='First delta');ax[0].set(title='A local slope over five frames',xlabel='Frame');ax[0].legend()
 ax[1].plot(q['second_convolved_before_edge_repeat'],'o-',label='Convolve kernels, then extend original')
 ax[1].plot(q['second_repeat_intermediate_edge'],'s--',label='Extend intermediate delta again')
 ax[1].set(title='The boundary rule changes the second delta',xlabel='Frame');ax[1].legend(fontsize=8,loc='upper right')
 save(fig,directory/'05-delta-boundaries.png')
 q=g['masked_recurrence'];fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 for a,vals,title in [(ax[0],q['masked_states'],'State after each time step'),(ax[1],q['last_gradient_wrt_time_by_batch'],'Gradient of final state with respect to input')]:
  vals=np.array(vals);im=a.imshow(vals,cmap='Blues',aspect='auto');a.set_xticks([0,1],['Sequence 0','Sequence 1']);a.set_yticks(range(len(vals)),range(1,len(vals)+1));a.set(title=title,ylabel='Time step')
  for index in np.ndindex(vals.shape):a.text(index[1],index[0],f'{vals[index]:g}',ha='center',va='center',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
  fig.colorbar(im,ax=a,shrink=.65)
 save(fig,directory/'06-mask-state-gradient.png')
 q=g['hinge_vectors'];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for akey,label,color in [('audio','Audio','#277c8e'),('positive','Correct text','#509f70'),('negative','Wrong text','#d27844')]:
  v=np.array(q[akey]);u=np.array(q['updated_'+akey]);ax[0].quiver(0,0,v[0],v[1],angles='xy',scale_units='xy',scale=1,color=color,label=label)
  ax[0].scatter(*u,color=color,marker='x',s=55)
 vs=np.array([q[k] for k in ['audio','positive','negative','updated_audio','updated_positive','updated_negative']]);bound=max(abs(vs).max()*1.3,.1)
 ax[0].set(xlim=(-bound,bound),ylim=(-bound,bound),title='Arrows before update; crosses after',xlabel='Coordinate 0',ylabel='Coordinate 1');ax[0].set_aspect('equal');ax[0].legend(fontsize=8)
 vals=[q['loss'],q['updated_loss']];ax[1].bar(['Before','After'],vals,color=['#277c8e','#e5a144'])
 for i,v in enumerate(vals):ax[1].text(i,v,f'{v:.6f}',ha='center',va='bottom')
 ax[1].set(title=f"One simultaneous gradient step, eta={q['learning_rate']:g}",ylabel='Hinge loss',ylim=(0,max(vals)*1.22))
 save(fig,directory/'07-hinge-update.png')
 q=g['tiny_seq2seq'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 ax[0].barh(q['parameter_names'],q['gradient'],color='#277c8e');ax[0].invert_yaxis();ax[0].set(title='All 15 shared-parameter derivatives',xlabel='Gradient of summed NLL');ax[0].tick_params(axis='y',labelsize=8)
 vals=[q['loss'],q['updated_loss']];ax[1].bar(['Before','After'],vals,color=['#277c8e','#e5a144']);ax[1].set(title=f"One update, eta={q['learning_rate']:g}",ylabel='Summed NLL',ylim=(0,max(vals)*1.2))
 for i,v in enumerate(vals):ax[1].text(i,v,f'{v:.6f}',ha='center',va='bottom')
 save(fig,directory/'08-tiny-seq2seq-gradients.png')
 return [str(directory/x) for x in ['03-preemphasis-power.png','04-mel-dct.png','05-delta-boundaries.png','06-mask-state-gradient.png','07-hinge-update.png','08-tiny-seq2seq-gradients.png']]
def waveform_figure(directory=BASE):
 with wave.open(str(BASE/'source-example-1.wav'),'rb') as w:
  fs=w.getframerate();channels=w.getnchannels();a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,channels).mean(1)/32768.
 L=440;hop=220;fft=512;starts=np.arange(0,len(a)-L+1,hop);window=np.hamming(L)
 spec=np.abs(np.fft.rfft(np.array([a[s:s+L]*window for s in starts]),n=fft,axis=1))**2
 db=10*np.log10(np.maximum(spec,1e-12));t=(starts+L/2)/fs;freq=np.fft.rfftfreq(fft,1/fs)
 fig,ax=plt.subplots(2,1,figsize=(10,5.4),layout='constrained',sharex=True)
 ax[0].plot(np.arange(len(a))/fs,a,lw=.65,color='#277c8e');ax[0].set(title=f'Official example_wav/1.wav: {fs:,} Hz; stereo averaged for this plot',ylabel='PCM / 32768')
 im=ax[1].pcolormesh(t,freq,db.T,cmap='magma',shading='auto',vmin=float(db.max()-65),vmax=float(db.max()))
 ax[1].set(title='Illustrative spectrogram: 20 ms Hamming window, 10 ms hop, FFT 512',xlabel='Time (s)',ylabel='Frequency (Hz)',ylim=(0,6000));fig.colorbar(im,ax=ax[1],label='Squared FFT magnitude (dB)')
 save(fig,Path(directory)/'01-wave-spectrogram.png')
 return {'file':'source-example-1.wav','sample_rate':fs,'channels':channels,'samples':len(a),'duration':len(a)/fs,'window':L,'hop':hop,'fft':fft,'spectrogram_frames':len(starts)}
def raw_figure(directory=BASE):
 a=np.load(BASE/'raw_examples.npz')['raw_0'];limit=float(np.percentile(abs(a),99))
 fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
 im=ax.imshow(a.T,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
 ax.axhline(12.5,color='black',ls='--');ax.axhline(25.5,color='black',ls='--')
 ax.set(title=f'Original train.data[0], caption: 3 characters; shape {a.shape[0]} x 39',xlabel='Original feature-frame index',ylabel='Feature index')
 ax.set_yticks([0,6,12,19,25,32,38]);fig.colorbar(im,ax=ax,label='Saved feature value; symmetric 99th percentile range')
 save(fig,Path(directory)/'02-original-features.png')
 return {'original_train_index':0,'shape':list(a.shape),'plot_color_limit':limit}
def model_figures(directory=BASE):
 directory=Path(directory)
 data={m:load(BASE/f'training-{m}'/'results.json') for m in ['seq2seq','dual']}
 history={m:load(BASE/f'training-{m}'/'history.json') for m in data}
 fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for col,mode in enumerate(data):
  h=history[mode];tr=[x for x in h if 'batch_loss' in x];va=[x for x in h if 'validation_accuracy' in x]
  ax[0,col].plot([x['step'] for x in tr],[x['batch_loss'] for x in tr],lw=.7,alpha=.4,label='Pre-update batch loss')
  ax[0,col].plot([x['step'] for x in va],[x['validation_loss'] for x in va],'o-',label='Post-update validation')
  ax[0,col].set(title=mode, xlabel='Optimizer update',ylabel='Token NLL / sentence-average NLL' if mode=='seq2seq' else 'Mean hinge');ax[0,col].legend(fontsize=8)
  ax[1,col].plot([x['step'] for x in va],[x['validation_accuracy']*100 for x in va],'o-',color='#277c8e')
  ax[1,col].axhline(25,color='gray',ls=':');ax[1,col].axvline(data[mode]['best_step'],color='#d27844',ls='--',label=f"Selected step {data[mode]['best_step']}")
  ax[1,col].set(xlabel='Optimizer update',ylabel='Validation four-choice accuracy (%)');ax[1,col].legend(fontsize=8)
 save(fig,directory/'09-training.png')
 d=load(BASE/'diagnostics.json');fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for a,mode in zip(ax,['seq2seq','dual']):
  x=np.arange(2)
  for j,(key,label,color) in enumerate([('ordinary','Paired audio','#277c8e'),('rotated','Different audio, same text length','#e5a144'),('zero','Zero normalized features','#6c849c')]):
   vals=[d['models'][mode][name][key+'_correct'] for name in ['best','last']]
   a.bar(x+(j-1)*.24,vals,.24,label=label,color=color)
   for xx,v in zip(x+(j-1)*.24,vals):a.text(xx,v,str(v),ha='center',va='bottom',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','pad':1})
  a.set_xticks(x,[f"Selected ({d['models'][mode]['best']['step']})",'Last (1200)'])
  a.axhline(128,color='gray',ls=':');a.set(title=mode,ylabel='Correct / 512',ylim=(0,185));a.legend(fontsize=7,loc='upper left')
 save(fig,directory/'10-audio-diagnostics.png')
 # One dual-encoder case: original audio correct, replacing it changes the answer.
 case=d['case_groups']['dual-best']['ordinary_right_rotated_wrong']['examples'][0]
 x=np.arange(4);fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
 ax.bar(x-.18,case['ordinary_scores'],.36,label='Original audio',color='#277c8e')
 ax.bar(x+.18,case['rotated_scores'],.36,label='Rotated audio',color='#e5a144')
 ax.set_xticks(x,[f"Option {i}"+(' (correct)' if i==case['answer'] else '') for i in x])
 ax.set(title=f"Dual encoder selected checkpoint: test row {case['row']}",ylabel='Cosine score');ax.legend()
 save(fig,directory/'11-candidate-case.png')
 return case
def main():
 g=load(BASE/'numeric.json')['groups']
 example_figures(g)
 waveinfo=waveform_figure();raw=raw_figure();case=model_figures()
 out={'waveform':waveinfo,'raw_features':raw,'candidate_case':case,'figures':[p.name for p in sorted(BASE.glob('[0-9][0-9]-*.png'))]}
 (BASE/'figure-data.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
