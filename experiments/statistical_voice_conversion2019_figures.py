"""Read fixed Statistical VC outputs and draw all lesson figures; no training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.signal import stft
from scipy.io import wavfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/statistical-voice-conversion-2019'
FIG=ROOT/'assets/diagrams/statistical-voice-conversion-2019'
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,
                     'legend.fontsize':10,'figure.dpi':135,'savefig.dpi':135,
                     'axes.spines.top':False,'axes.spines.right':False})
BLUE='#205493';ORANGE='#d36b22';GREEN='#00846b';PURPLE='#76529b';GRAY='#6b7280'
M=json.loads((OUT/'mechanisms.json').read_text(encoding='utf8'))
R=json.loads((OUT/'results.json').read_text(encoding='utf8'))
Z=dict(np.load(OUT/'mechanisms.npz'))
MAN=[]
def arr(x):
    return Z[x['array_key']] if isinstance(x,dict) and 'array_key' in x else np.asarray(x)
def save(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    from PIL import Image
    with Image.open(FIG/name) as im:w,h=im.size
    MAN.append({'path':(FIG/name).relative_to(ROOT).as_posix(),'width':w,'height':h})
def grid(ax):
    ax.grid(alpha=.20);ax.set_axisbelow(True)
def feature(speaker,uid='30001'):
    return dict(np.load(OUT/'features'/f'{speaker}-{uid}.npz'))
def figure01():
    f=[feature('VCC2SM1'),feature('VCC2TF1')]
    fig,axs=plt.subplots(3,2,figsize=(12.3,8.2),layout='constrained',
                         gridspec_kw={'height_ratios':[1,2,1]})
    ref=max(float(d['sp'].max()) for d in f)
    for j,(d,label) in enumerate(zip(f,['Source: VCC2SM1 / 30001','Target: VCC2TF1 / 30001'])):
        t=np.arange(len(d['filtered_waveform']))/22050
        axs[0,j].plot(t,d['filtered_waveform']/32768,color=[BLUE,ORANGE][j],lw=.6)
        axs[0,j].set(title=label,ylabel='PCM / 32768',xlim=(0,7.8),ylim=(-.8,.8));grid(axs[0,j])
        db=10*np.log10(np.maximum(d['sp']/ref,1e-8))
        im=axs[1,j].pcolormesh(d['times'],np.linspace(0,11025,513)/1000,db.T,
                              cmap='magma',vmin=-70,vmax=0,shading='auto',rasterized=True)
        axs[1,j].set(ylabel='Frequency (kHz)',ylim=(0,6),xlim=(0,7.8))
        pitch=np.where(d['f0']>0,d['f0'],np.nan)
        axs[2,j].plot(d['times'],pitch,color=[BLUE,ORANGE][j],lw=1)
        axs[2,j].set(xlabel='Time (s)',ylabel='F0 (Hz)',ylim=(0,340),xlim=(0,7.8));grid(axs[2,j])
    fig.colorbar(im,ax=list(axs.flat),shrink=.55,label='WORLD power (dB; shared maximum = 0)')
    fig.suptitle('Same sentence, different timing and pitch')
    save(fig,'01-parallel-recordings.png')
def figure02():
    trace=json.loads((OUT/'training-trace.json').read_text(encoding='utf8'))
    fig,axs=plt.subplots(1,2,figsize=(12.2,4.7),layout='constrained')
    for i,c in [(1,BLUE),(2,ORANGE)]:
        path=np.load(OUT/f'alignment-{i}.npz')['10001']
        axs[0].plot(path[:,0],path[:,1],color=c,lw=1.4,label=f'Alignment round {i}')
        hist=trace[i-1]['em'][1:]
        axs[1].plot([h['update'] for h in hist],[h['mean_log_likelihood'] for h in hist],
                    color=c,label=f"Round {i}: {trace[i-1]['pairs']:,} pairs")
    axs[0].set(title='10001: DTW path after power filtering',xlabel='Source active-frame index',ylabel='Target active-frame index')
    axs[1].set(title='Block-covariance EM updates 1-100',xlabel='EM update',ylabel='Mean joint log density')
    for ax in axs:grid(ax);ax.legend(loc='lower right')
    save(fig,'02-alignment-em.png')
def figure03():
    d=M['gaussian'];y=np.linspace(-4,6,600);p=np.array(d['posterior'])
    curves=np.array([norm.pdf(y,mu,np.sqrt(v)) for mu,v in zip(d['conditional_mean'],d['conditional_var'])])
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained',gridspec_kw={'width_ratios':[1,2.2]})
    bars=axs[0].bar(['Component 1','Component 2'],p,color=[BLUE,ORANGE])
    axs[0].bar_label(bars,fmt='%.6f',padding=4)
    axs[0].set(title='Posterior given x = 0.25',ylabel='Probability',ylim=(0,.7))
    for i,c in enumerate([BLUE,ORANGE]):axs[1].plot(y,p[i]*curves[i],color=c,label=f'Weighted component {i+1}')
    axs[1].plot(y,p@curves,color=GREEN,lw=2.4,label='Conditional mixture')
    axs[1].axvline(d['mmse'],color=PURPLE,ls='--',label=f"MMSE = {d['mmse']:.4f}")
    axs[1].axvline(d['hard_mean'],color=GRAY,ls=':',label='Hard component mean = 2.6')
    axs[1].set(title='A mean can fall between two likely regions',xlabel='Target feature y',ylabel='Probability density')
    for ax in axs:grid(ax)
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2)
    save(fig,'03-conditional-mixture.png')
def figure04():
    d=M['mlpg'];t=np.arange(1,6)
    fig,axs=plt.subplots(1,3,figsize=(12.8,4.2),layout='constrained',gridspec_kw={'width_ratios':[1.5,1.5,1]})
    axs[0].plot(t,d['static_mean'],'o--',c=GRAY,label='Framewise means')
    axs[0].plot(t,d['trajectory'],'o-',c=BLUE,label='MLPG trajectory')
    axs[0].set(title='One consistent trajectory',xlabel='Frame',ylabel='Static feature');axs[0].legend()
    W=np.array(d['W']);dy=W[5:]@np.array(d['trajectory'])
    axs[1].plot(t,d['delta_mean'],'o--',c=GRAY,label='Requested delta means')
    axs[1].plot(t,dy,'o-',c=ORANGE,label='Delta of MLPG output')
    axs[1].set(title='Dynamic constraints',xlabel='Frame',ylabel='Delta feature');axs[1].legend()
    bars=axs[2].bar(['Framewise','MLPG'],[d['cost_framewise'],d['cost_mlpg']],color=[GRAY,BLUE])
    axs[2].bar_label(bars,fmt='%.3f',padding=3)
    axs[2].set(title='Weighted squared cost',ylabel='Cost',ylim=(0,135))
    for ax in axs:grid(ax);ax.set_xticks(t if ax is not axs[2] else [0,1], None if ax is not axs[2] else ['Framewise','MLPG'])
    save(fig,'04-mlpg-trajectory.png')
def figure05():
    d=M['gv_ms'];fig,axs=plt.subplots(1,3,figsize=(13.2,4.1),layout='constrained')
    for key,c in [('0.0',GRAY),('0.5',BLUE),('1.0',ORANGE)]:
        axs[0].plot(range(1,6),d['variants'][key],'o-',c=c,label=f"GV {key}; variance {d['variances'][key]:g}")
    axs[0].set(title='GV strength changes amplitude',xlabel='Frame',ylabel='Feature');axs[0].legend()
    axs[1].step(range(8),d['slow'],where='mid',color=BLUE,label='One slow change')
    axs[1].step(range(8),d['fast'],where='mid',color=ORANGE,label='Alternating')
    axs[1].set(title='Both sequences have variance 1',xlabel='Frame',ylabel='Feature',ylim=(-1.3,1.3));axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
    f=np.arange(5)/8
    axs[2].plot(f,d['slow_modulation_power'],'o-',c=BLUE,label='One slow change')
    axs[2].plot(f,d['fast_modulation_power'],'o-',c=ORANGE,label='Alternating')
    axs[2].set(title='Their modulation spectra differ',xlabel='Cycles per frame',ylabel='Squared FFT magnitude');axs[2].legend()
    for ax in axs:grid(ax)
    save(fig,'05-gv-modulation.png')
def figure06():
    rows=[R['mean_metrics']['source'],R['mean_metrics']['mmse'],R['mean_metrics']['mlpg'],
          M['followup_gv']['mean_metrics'],R['mean_metrics']['mlpg_gv']]
    labels=['Source','MMSE','MLPG','GV 0.5','GV 1.0'];x=np.arange(5)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for off,key,c,lab in [(-.19,'mcd_own_dtw',BLUE,'Each output DTW'),(.19,'mcd_fixed_source_dtw',ORANGE,'Fixed source DTW')]:
        bs=axs[0].bar(x+off,[r[key] for r in rows],.36,color=c,label=lab)
        axs[0].bar_label(bs,fmt='%.2f',padding=3,fontsize=9)
    axs[0].set(title='Five evaluation sentences: equal-utterance mean',ylabel='MCD (dB)',ylim=(0,11.5))
    axs[0].legend(loc='upper right')
    bs=axs[1].bar(x,[r['mean_gv_ratio'] for r in rows],color=[GRAY,PURPLE,BLUE,GREEN,ORANGE])
    axs[1].bar_label(bs,fmt='%.3f',padding=3)
    axs[1].axhline(1,color='black',ls='--',lw=1,label='Target training GV')
    axs[1].set(title='Feature variance relative to target training GV',ylabel='Mean variance ratio',ylim=(0,1.6));axs[1].legend()
    for ax in axs:ax.set_xticks(x,labels);grid(ax)
    save(fig,'06-fixed-model-results.png')
def figure07():
    d=M['direct_filter'];w=np.load(OUT/'wsola-preview.npz');gen=np.load(OUT/'generalized-diff-core.npz')
    fig,axs=plt.subplots(2,2,figsize=(12.2,7.3),layout='constrained')
    freq=arr(d['frequency'])
    axs[0,0].plot(freq,arr(d['source_response_db']),color=BLUE,label='Source envelope')
    axs[0,0].plot(freq,arr(d['target_response_db']),color=ORANGE,label='Target envelope')
    axs[0,0].set(title='Stationary example: move one resonance',xlabel='Frequency (Hz)',ylabel='Magnitude (dB)',xlim=(0,3000));axs[0,0].legend()
    t=arr(d['seconds']);take=(t>=.1)&(t<.14)
    for k,c,ls in [('source',BLUE,'-'),('converted',ORANGE,'-'),('expected',GREEN,'--')]:
        axs[0,1].plot(t[take],arr(d[k])[take],color=c,ls=ls,label=k,lw=1.1)
    axs[0,1].set(title='Inverse source filter, then target filter',xlabel='Time (s)',ylabel='Amplitude');axs[0,1].legend()
    axs[1,0].plot(freq,arr(d['filter_phase_change_radians']),color=PURPLE)
    axs[1,0].set(title='The differential filter also changes phase',xlabel='Frequency (Hz)',ylabel='Phase change (rad)',xlim=(0,3000))
    for f,c,lab in [(w['original_f0'],BLUE,'Source'),(w['shifted_f0'],GRAY,'WSOLA + resample'),
                    (gen['gv-half_f0'],ORANGE,'Generalized core, GV 0.5')]:
        axs[1,1].plot(w['times'],np.where(f>0,f,np.nan),color=c,lw=.9,label=lab)
    axs[1,1].set(title='Actual recording 30001: pitch shift 2.11',xlabel='Time (s)',ylabel='Estimated F0 (Hz)',ylim=(0,1.05*max(w['original_f0'].max(),w['shifted_f0'].max(),gen['gv-half_f0'].max())));axs[1,1].legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
    for ax in axs.flat:grid(ax)
    save(fig,'07-direct-filter-pitch.png')
def figure08():
    base=ROOT/'assets/audio/statistical-voice-conversion-2019'
    items=[('source','Original source'),('target','Original target'),
           ('mlpg','WORLD / MLPG'),('mlpg_gv','WORLD / MLPG + GV 1'),
           ('diff_spectral_only','DIFF spectral only / source pitch'),
           ('generalized-diff-gv-half','Generalized core / GV 0.5')]
    fig,axs=plt.subplots(3,2,figsize=(12.5,8.4),layout='constrained')
    for ax,(slug,title) in zip(axs.flat,items):
        fs,x=wavfile.read(base/f'30001-{slug}.wav')
        f,t,z=stft(x.astype(float)/32768,fs=fs,nperseg=1024,noverlap=914,boundary=None)
        db=20*np.log10(np.maximum(np.abs(z),1e-7))
        im=ax.pcolormesh(t,f/1000,db,cmap='magma',vmin=-100,vmax=-20,shading='auto',rasterized=True)
        ax.set(title=title,xlabel='Time (s)',ylabel='Frequency (kHz)',ylim=(0,6),xlim=(0,7.8))
    fig.colorbar(im,ax=list(axs.flat),label='STFT magnitude (dBFS; shared scale)')
    save(fig,'08-waveform-comparison.png')
def figure09():
    d=M['noise_shaping'];freq=arr(d['frequency'])
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for key,col,lab,ls in [('direct_error_psd',GRAY,'Quantize waveform','-'),
                          ('shaped_error_psd',BLUE,'Quantize residual, then synthesis','-'),
                          ('predicted_shaped_psd',ORANGE,'Residual PSD times filter gain','--')]:
        axs[0].plot(freq,10*np.log10(np.maximum(arr(d[key]),1e-18)),color=col,label=lab,ls=ls)
    axs[0].set(title='Move quantization noise across frequency',xlabel='Frequency (Hz)',ylabel='Error PSD (dB / Hz)');axs[0].legend()
    vals=[d['low_band_power_ratio'],d['high_band_power_ratio']]
    bs=axs[1].bar(['0-500 Hz','4-8 kHz'],vals,color=[ORANGE,BLUE])
    axs[1].bar_label(bs,labels=[f'{v:.3f}x' for v in vals],padding=4)
    axs[1].axhline(1,color=GRAY,ls='--')
    axs[1].set(title='Shaped / direct error power',ylabel='Band power ratio',ylim=(0,38))
    for ax in axs:grid(ax)
    save(fig,'09-noise-shaping.png')
def figure10():
    d=M['neural_waveform'];original=json.loads((OUT/'original-wavenet-mechanism.json').read_text(encoding='utf8'))
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.5),layout='constrained')
    for row,lags in enumerate(d['reachable_lags']):
        axs[0].scatter(lags,np.full(len(lags),row+1),s=65,color=[BLUE,ORANGE,GREEN][row])
    axs[0].set(title='Kernel 2, dilations 1 / 2 / 4',xlabel='Lag from newest available input',ylabel='Layers used',yticks=[1,2,3],xticks=range(8))
    f=np.array(d['qpnet_f0'])
    axs[1].plot(f,d['qpnet_constant_f0_field'],'o-',color=BLUE,label='QPNet (constant F0)')
    axs[1].axhline(d['wn_compact_field'],color=GRAY,ls='--',label='Compact WN: 61')
    axs[1].set(title='Adaptive delay follows the pitch period',xlabel='F0 (Hz)',ylabel='Receptive field (samples)',ylim=(0,1000));axs[1].legend()
    bs=axs[2].bar(['Stored property','Measured graph'],[original['original_receptive_field_property'],original['actual_input_support_count']],color=[GRAY,ORANGE])
    axs[2].bar_label(bs,padding=3)
    axs[2].set(title='Original hands-on model: extra input conv',ylabel='Input positions affecting one output',ylim=(0,39))
    for ax in axs:grid(ax)
    save(fig,'10-neural-receptive-fields.png')
def figure11():
    d=M['lp'];check=M['dsp_checks']
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.6),layout='constrained')
    cov=np.array(d['covariance'])
    im=axs[0].imshow(cov,cmap='Blues',vmin=0,vmax=.2)
    for i in range(3):
        for j in range(3):axs[0].text(j,i,f'{cov[i,j]:.4f}',ha='center',va='center',color='white' if cov[i,j]>.12 else 'black')
    axs[0].set(title='Gaussian AR(1): induced covariance',xlabel='Observation',ylabel='Observation',xticks=[0,1,2],xticklabels=[1,2,3],yticks=[0,1,2],yticklabels=[1,2,3])
    fig.colorbar(im,ax=axs[0],label='Covariance')
    f=arr(check['frequencies'])
    axs[1].plot(f,arr(check['expected_magnitude']),color=BLUE,lw=2,label='Ideal cepstral transfer function')
    axs[1].plot(f,arr(check['mlsa_magnitude']),color=ORANGE,ls='--',label='Ported MLSA / Pade order 4')
    axs[1].set(title='A fixed-filter check of the DSP port',xlabel='Frequency (Hz)',ylabel='Magnitude gain')
    axs[1].legend();grid(axs[1])
    save(fig,'11-lp-mlsa-check.png')
def run():
    MAN.clear()
    for f in [figure01,figure02,figure03,figure04,figure05,figure06,figure07,figure08,figure09,figure10,figure11]:f()
    (OUT/'figure-manifest.json').write_text(json.dumps(MAN,indent=2),encoding='utf8')
    print(json.dumps(MAN,indent=2))
    return MAN
if __name__=='__main__':run()
