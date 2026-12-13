"""Small, executable mechanisms accompanying Statistical VC 2019.

Saved numerical probes use explicit arrays. The fitted 20-pair GMM is read but
never retrained here. Source-derived DSP functions live in *_dsp.py.
"""
from pathlib import Path
import json, importlib.util
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from scipy.signal import lfilter, resample, welch, freqz
from scipy.io import wavfile
import pyworld
import statistical_voice_conversion2019 as vc
from statistical_voice_conversion2019_dsp import (
    freqt_one,sp2mc,mc2sp,mc2b,mlsa,delta_sprocket)

OUT=vc.OUT
ROOT=Path(__file__).resolve().parents[1]
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.floating,np.integer)):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x

def gaussian_example():
    weights=np.array([.6,.4]);mx=np.array([-1.,1.]);my=np.array([-2.,2.])
    vx=np.array([1.,.5]);vy=np.array([.8,1.2]);cross=np.array([.6,-.4]);x=.25
    lp=np.log(weights)-.5*(np.log(2*np.pi*vx)+(x-mx)**2/vx)
    posterior=np.exp(lp-logsumexp(lp))
    means=my+cross/vx*(x-mx);variance=vy-cross**2/vx
    transform=np.array([[1.,0.],[-1.,1.]])
    joints=[np.array([[a,c],[c,b]]) for a,b,c in zip(vx,vy,cross)]
    diffs=[transform@j@transform.T for j in joints]
    return dict(x=x,weights=weights,source_means=mx,target_means=my,
                source_var=vx,target_var=vy,cross_cov=cross,posterior=posterior,
                conditional_mean=means,conditional_var=variance,
                mmse=float(posterior@means),hard_component=int(posterior.argmax()),
                hard_mean=float(means[posterior.argmax()]),
                diff_mean=means-x,diff_covariances=diffs,transform=transform)

def mlpg_example():
    static=np.array([0.,2.,-1.,2.,0.]);dynamic=np.array([0.,.5,.5,-.5,-.5])
    T=len(static);D=np.eye(T)-np.eye(T,k=-1);W=np.vstack([np.eye(T),D])
    mu=np.r_[static,dynamic];var=np.r_[np.ones(T),np.full(T,.25)]
    precision=1/var;normal=W.T@(precision[:,None]*W)
    rhs=W.T@(precision*mu);y=np.linalg.solve(normal,rhs)
    source=np.array([[2.],[3.],[4.]])
    port=vc.mlpg(np.c_[static,dynamic],np.c_[np.ones(T),np.full(T,.25)])[:,0]
    return dict(static_mean=static,delta_mean=dynamic,variance=var,W=W,
        normal_matrix=normal,rhs=rhs,trajectory=y,ported_trajectory=port,
        gradient=2*W.T@(precision*(W@y-mu)),
        cost_framewise=float(np.sum((W@static-mu)**2/var)),
        cost_mlpg=float(np.sum((W@y-mu)**2/var)),
        boundary_source=source[:,0],extractor_delta=delta_sprocket(source)[:,1],
        original_W_delta=(np.eye(3)-np.eye(3,k=-1))@source[:,0])

def gv_ms_example():
    y=np.array([-2.,-1.,0.,1.,2.]);center=y.mean();training_converted=2.;target=8.
    variants={str(a):(1-a)*y+a*((y-center)*np.sqrt(target/training_converted)+center)
              for a in [0.,.5,1.]}
    slow=np.r_[-np.ones(4),np.ones(4)];fast=np.array([-1.,1.]*4)
    return dict(original=y,target_variance=target,training_converted_variance=training_converted,
      variants=variants,variances={a:float(np.var(v)) for a,v in variants.items()},
      slow=slow,fast=fast,slow_variance=float(np.var(slow)),fast_variance=float(np.var(fast)),
      slow_modulation_power=abs(np.fft.rfft(slow))**2,
      fast_modulation_power=abs(np.fft.rfft(fast))**2)

def lp_example():
    a=.8;sigma2=.09;x=np.array([.2,.5,-.1])
    A=np.eye(3)-a*np.eye(3,k=-1);e=A@x
    covariance=sigma2*np.linalg.inv(A.T@A)
    conditional_nll=.5*np.sum(np.log(2*np.pi*sigma2)+e**2/sigma2)
    joint_nll=-multivariate_normal.logpdf(x,mean=np.zeros(3),cov=covariance)
    return dict(a=a,sigma_squared=sigma2,x=x,A=A,residual=e,covariance=covariance,
                conditional_nll=conditional_nll,joint_nll=joint_nll,
                initial_condition="x[0]=0 before the three observations")

def direct_filter_example():
    fs=16000;n=8192;t=np.arange(n)/fs
    excitation=np.zeros(n);excitation[::160]=1.
    r=.96
    ax=np.array([1.,-2*r*np.cos(2*np.pi*800/fs),r*r])
    ay=np.array([1.,-2*r*np.cos(2*np.pi*1200/fs),r*r])
    source=lfilter([1.],ax,excitation)
    expected=lfilter([1.],ay,excitation)
    converted=lfilter(ax,ay,source)
    f,hx=freqz([1.],ax,worN=2048,fs=fs)
    _,hy=freqz([1.],ay,worN=2048,fs=fs)
    return dict(fs=fs,period_samples=160,source_hz=800,target_hz=1200,
        source_filter_denominator=ax,target_filter_denominator=ay,
        maximum_waveform_difference=float(np.max(abs(converted-expected))),
        filter_phase_change_radians=np.angle(hy/hx),
        frequency=f,source_response_db=20*np.log10(abs(hx)),
        target_response_db=20*np.log10(abs(hy)),
        excitation=excitation,source=source,converted=converted,
        expected=expected,seconds=t)

def noise_shaping_example():
    rng=np.random.default_rng(20261114);n=32768;fs=16000;a=.9;step=.01
    residual=rng.normal(0,.03,n);source=lfilter([1.],[1.,-a],residual)
    direct=step*np.round(source/step)
    quantized_residual=step*np.round(residual/step)
    shaped=lfilter([1.],[1.,-a],quantized_residual)
    f,psd_direct=welch(direct-source,fs,nperseg=1024)
    _,psd_shaped=welch(shaped-source,fs,nperseg=1024)
    _,psd_e=welch(quantized_residual-residual,fs,nperseg=1024)
    response=1/(1+a*a-2*a*np.cos(2*np.pi*f/fs))
    low=f<1000;high=f>=4000
    return dict(fs=fs,a=a,step=step,frequency=f,direct_error_psd=psd_direct,
        shaped_error_psd=psd_shaped,residual_error_psd=psd_e,predicted_shaped_psd=response*psd_e,
        direct_mse=float(np.mean((direct-source)**2)),
        shaped_mse=float(np.mean((shaped-source)**2)),
        low_band_power_ratio=float(psd_shaped[low].sum()/psd_direct[low].sum()),
        high_band_power_ratio=float(psd_shaped[high].sum()/psd_direct[high].sum()),
        source=source[:1024],direct=direct[:1024],shaped=shaped[:1024])

def waveform_network_example():
    values=np.array([-1.,-.1,-.01,0.,.01,.1,1.]);mu=255.
    compressed=np.sign(values)*np.log1p(mu*abs(values))/np.log1p(mu)
    codes=np.rint((compressed+1)*mu/2).astype(int)
    q=2*codes/mu-1;reconstructed=np.sign(q)*np.expm1(abs(q)*np.log1p(mu))/mu
    reachable={0}
    stages=[]
    for d in [1,2,4]:
        reachable=reachable|{v+d for v in reachable}
        stages.append(sorted(reachable))
    f0=np.array([50.,100.,200.,500.]);factor=np.ceil(22050/(8*f0)).astype(int)
    return dict(mu_values=values,compressed=compressed,codes=codes,reconstructed=reconstructed,
       causal_dilations=[1,2,4],reachable_lags=stages,
       upsample_16k_5ms=80,
       qpnet_f0=f0,qpnet_density=8,qpnet_sampling_rate=22050,
       qpnet_dilated_factor=factor,qpnet_constant_f0_field=46+15*factor,
       wn_full_field=3070,wn_compact_field=61,
       qpnet_note="Constant F0 example. With time-varying F0 each adaptive layer reads delays at its own time coordinates.")

def dsp_checks():
    rng=np.random.default_rng(20261114);c=rng.normal(0,.04,35)
    fs=22050;hop=110;n=hop*160
    exact_alpha0=np.zeros(70);exact_alpha0[:35]=c
    transformed=freqt_one(c,69,0.)
    mc=np.zeros(35);mc[:5]=[.1,.08,-.05,.02,.01]
    spectrum=mc2sp(mc,alpha=.455,fftlen=4096)
    restored=sp2mc(spectrum,34,.455)
    impulse=np.zeros(n);impulse[0]=1
    rows=np.tile(mc,(n//hop+1,1));filtered=mlsa(impulse,rows,hop,.455)
    omega=2*np.pi*np.arange(n//2+1)/n;zinv=np.exp(-1j*omega)
    allpass=(zinv-.455)/(1-.455*zinv)
    expected=np.exp(sum(mc[k]*allpass**k for k in range(35)))
    actual=np.fft.rfft(filtered)
    wave=rng.normal(0,1,hop*4+17)
    ident=mlsa(wave,np.zeros((6,35)),hop,.455)
    gainmc=np.zeros((6,35));gainmc[:,0]=np.log(2)
    gain=mlsa(wave,gainmc,hop,.455)
    return dict(alpha0_freqt_max_error=float(np.max(abs(transformed-exact_alpha0))),
        spectrum_roundtrip_max_error=float(np.max(abs(restored-mc))),
        mlsa_pade_vs_exact_complex_max_error=float(np.max(abs(actual-expected))),
        mlsa_pade_vs_exact_relative_max_error=float(np.max(abs((actual-expected)/expected))),
        zero_difference_max_error_complete_hops=float(np.max(abs(ident[:hop*4]-wave[:hop*4]))),
        gain2_max_error_complete_hops=float(np.max(abs(gain[:hop*4]-2*wave[:hop*4]))),
        trailing_incomplete_samples=17,tail_output=ident[-17:],
        frequencies=omega*fs/(2*np.pi),expected_magnitude=abs(expected),mlsa_magnitude=abs(actual),
        port="NumPy/Numba recurrence port of preserved SPTK C and pysptk conversion/synthesis")

def followup_gv(alpha=.5):
    model=dict(np.load(OUT/'gmm-2.npz'));stats=dict(np.load(OUT/'statistics.npz'))
    rows=[];audio=[]
    for uid in vc.TEST:
        s=vc.load_feature('VCC2SM1',uid);t=vc.load_feature('VCC2TF1',uid)
        saved=dict(np.load(OUT/'predictions'/(uid+'.npz')))
        p=vc.gv_filter(saved['mlpg'],stats['target_gv'],stats['converted_gv'],alpha)
        active=p[s['npow']>-15];target=t['mcep'][t['npow']>-15,1:]
        path=vc.align(active,target)
        fixed=vc.align(s['mcep'][s['npow']>-15,1:],target)
        rows.append(dict(id=uid,mcd_own_dtw=vc.mcd(active[path[:,0]],target[path[:,1]]),
            mcd_fixed_source_dtw=vc.mcd(active[fixed[:,0]],target[fixed[:,1]]),
            mean_gv_ratio=float(np.mean(np.var(p,axis=0)/stats['target_gv']))))
        np.savez_compressed(OUT/f'followup-gv-{uid}.npz',prediction=p)
        if uid=='30001':
            w=vc.world_synthesis(saved['converted_f0'],np.c_[s['mcep'][:,0],p],s['ap'],reference_mc=s['mcep'])
            old=json.loads((OUT/'results.json').read_text(encoding='utf8'))
            scale=next(v['shared_scale'] for v in old['audio'] if v['id']==uid)
            if abs(w).max()*scale>32767:raise RuntimeError('Shared playback scale would clip')
            dest=vc.ASSETS/f'{uid}-mlpg-gv-half.wav'
            wavfile.write(dest,22050,np.rint(w*scale).astype(np.int16))
            audio.append(dict(path=dest.relative_to(ROOT).as_posix(),samples=len(w),
              seconds=len(w)/22050,origin='generated by this followup',alpha=alpha,
              shared_scale=scale,listening_status='not yet listened'))
    return dict(alpha=alpha,rows=rows,audio=audio,
      mean_metrics={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'})

def wsola_example():
    source=vc.load_feature('VCC2SM1','30001')
    result=json.loads((OUT/'results.json').read_text(encoding='utf8'))
    ratio=result['f0_ratio_for_wsola']
    path=ROOT/'sources/repos/sprocket-is19/sprocket/speech/wsola.py'
    spec=importlib.util.spec_from_file_location('original_statvc_wsola',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    x=source['filtered_waveform']
    stretched=module.WSOLA(22050,1/ratio).duration_modification(x)
    shifted=resample(stretched,len(x))
    period=110/22050*1000
    f0,t=pyworld.harvest(np.asarray(shifted,dtype=np.float64),22050,
       f0_floor=80,f0_ceil=380,frame_period=period)
    original=source['f0'];both=(f0>0)&(original>0)
    stats=dict(ratio=ratio,source_samples=len(x),stretched_samples=len(stretched),
      output_samples=len(shifted),source_median_voiced_f0=float(np.median(original[original>0])),
      output_median_voiced_f0=float(np.median(f0[f0>0])),
      median_aligned_f0_ratio=float(np.median(f0[both]/original[both])),
      matched_voiced_frames=int(both.sum()),
      mean_absolute_log_ratio_error=float(np.mean(abs(np.log(f0[both]/original[both]/ratio)))),
      note="Original WSOLA class followed by scipy.signal.resample. This changes pitch and spectral envelope; no new mapping is trained for this preview.")
    np.savez_compressed(OUT/'wsola-preview.npz',source=x,stretched=stretched,shifted=shifted,
                        original_f0=original,shifted_f0=f0,times=t)
    scale=min(next(v['shared_scale'] for v in result['audio'] if v['id']=='30001'),
              30000/max(abs(shifted).max(),abs(stretched).max()))
    dest=vc.ASSETS/'30001-wsola-resample-preview.wav'
    wavfile.write(dest,22050,np.rint(shifted*scale).astype(np.int16))
    stats['audio']=dict(path=dest.relative_to(ROOT).as_posix(),samples=len(shifted),
        seconds=len(shifted)/22050,shared_scale=scale,origin='generated by original WSOLA class and resampling',
        listening_status='not yet listened')
    return stats

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    values=dict(gaussian=gaussian_example(),mlpg=mlpg_example(),gv_ms=gv_ms_example(),
        lp=lp_example(),direct_filter=direct_filter_example(),noise_shaping=noise_shaping_example(),
        neural_waveform=waveform_network_example(),dsp_checks=dsp_checks(),
        followup_gv=followup_gv(),wsola=wsola_example())
    # Keep dense plot arrays in NPZ; JSON contains the complete hand-calculation
    # and scalar outcomes, with long arrays referenced by their keys.
    arrays={}
    def pack(obj,prefix):
        if isinstance(obj,np.ndarray) and obj.size>128:
            key=prefix.replace('.','__');arrays[key]=obj
            return {'array_key':key,'shape':list(obj.shape)}
        if isinstance(obj,dict):return {k:pack(v,prefix+'.'+k) for k,v in obj.items()}
        if isinstance(obj,list):return [pack(v,prefix+'.'+str(i)) for i,v in enumerate(obj)]
        return serial(obj)
    summary=pack(values,'mechanisms')
    np.savez_compressed(OUT/'mechanisms.npz',**arrays)
    vc.json_write(OUT/'mechanisms.json',summary)
    print(json.dumps(serial({k:values[k] for k in ['gaussian','mlpg','lp','followup_gv','wsola']})),flush=True)
    print('DSP',json.dumps({k:serial(v) for k,v in values['dsp_checks'].items() if not isinstance(v,np.ndarray)}),flush=True)
    return values

if __name__=='__main__':run()
