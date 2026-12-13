"""Display and parameter experiments for the two speech notebooks."""
from pathlib import Path
import contextlib,copy,csv,html,json,os
import numpy as np
import pandas as pd
from IPython.display import display,HTML,Markdown,Image
from speech_core import (softmax,hmm,hmm_paths,ctc_fb,ctc_paths,ctc_prefix,
                        stft,istft,mel_matrix,dct_matrix,dtw,jsonable)

ACOUSTIC_CONFIG={
    "initial":[.6,.4],"transition":[[.7,.3],[.4,.6]],
    "emission":[[.5,.4,.1],[.1,.3,.6]],"observations":[0,1,2],
    "ctc_logits":[[.1,.9,-.2],[.7,.2,-.4],[.0,.8,-.1],[.3,.2,.5]],
    "ctc_target":[1,1],"ctc_step_size":.15,"beam_widths":[1,2,3]}
ADAPTATION_CONFIG={
    "rho":.4,"kld_step_size":.1,
    "teacher_logits":[[.8,-.2,.1],[-.3,.2,.7],[.1,.6,-.1]],
    "adapted_logit_change":[[.2,-.1,.05],[.1,-.2,.2],[-.1,.1,.2]],
    "labels":[0,2,1],"sample_rate":8000,"nfft":32,"hop":16,"frame_count":15,
    "frequencies":[500,1500],"amplitudes":[1.,.5],"phases":[0.,.3],
    "mel_filters":6,"mfcc_keep":3,"noise_snr_db":0.,"noise_seed":20150605,
    "voice_source":[[0.,.2],[.2,.3],[.8,.7],[1.,.8],[1.2,.9]],
    "voice_target":[[.1,.25],[.3,.4],[.9,.8],[1.3,1.1]]}

def acoustic_experiments(config):
    c=copy.deepcopy(config);pi=np.array(c["initial"],float);A=np.array(c["transition"],float)
    B=np.array(c["emission"],float);obs=np.array(c["observations"],int)
    E=B[:,obs].T;r=hmm(pi,A,E)
    post=r["gamma"];xi=r["xi"];T=len(obs)
    next_pi=post[0];next_A=xi.sum(0)/post[:-1].sum(0)[:,None]
    next_B=np.stack([post[obs==symbol].sum(0) for symbol in range(B.shape[1])],axis=1)/post.sum(0)[:,None]
    after=hmm(next_pi,next_A,next_B[:,obs].T)
    hz=dict(initial=pi,transition=A,emission_table=B,observations=obs,emissions=E,
        paths=hmm_paths(pi,A,E),**r,em_initial=next_pi,em_transition=next_A,
        em_emission=next_B,em_likelihood=after["likelihood"])
    logits=np.array(c["ctc_logits"],float);q=softmax(logits);target=list(c["ctc_target"])
    result=ctc_fb(q,target);paths,labels=ctc_paths(q)
    updated=logits-c["ctc_step_size"]*result["logit_gradient"];q2=softmax(updated)
    cz=dict(logits=logits,probabilities=q,target=target,**result,
        all_paths=paths,label_probabilities=labels,
        prefix_exact=ctc_prefix(q),prefix_beams={str(k):ctc_prefix(q,k) for k in c["beam_widths"]},
        step_size=c["ctc_step_size"],logits_after=updated,probabilities_after=q2,
        loss_after=ctc_fb(q2,target)["nll"])
    return jsonable({"config":c,"groups":{"custom_hmm":hz,"custom_ctc":cz}})

def adaptation_experiments(config):
    c=copy.deepcopy(config);teacher_z=np.array(c["teacher_logits"],float)
    teacher=softmax(teacher_z);z=teacher_z+np.array(c["adapted_logit_change"],float)
    y=np.array(c["labels"],int);rho=c["rho"];p=softmax(z);N=len(z)
    onehot=np.eye(z.shape[1])[y];mixed=(1-rho)*onehot+rho*teacher
    ce=-np.log(p[np.arange(N),y]).mean()
    kl=np.sum(teacher*(np.log(teacher)-np.log(p)))/N
    gradient=(p-mixed)/N;z2=z-c["kld_step_size"]*gradient;p2=softmax(z2)
    ce2=-np.log(p2[np.arange(N),y]).mean()
    kl2=np.sum(teacher*(np.log(teacher)-np.log(p2)))/N
    kg=dict(teacher_logits=teacher_z,teacher_probabilities=teacher,adapted_logits=z,
        adapted_probabilities=p,labels=y,rho=rho,mixed_targets=mixed,
        cross_entropy=ce,kl_teacher_to_adapted=kl,loss=(1-rho)*ce+rho*kl,
        gradient=gradient,logits_after=z2,probabilities_after=p2,loss_after=(1-rho)*ce2+rho*kl2)
    fs=c["sample_rate"];nfft=c["nfft"];hop=c["hop"];n=nfft+hop*(c["frame_count"]-1)
    time=np.arange(n)/fs;signal=np.zeros(n)
    for freq,amplitude,phase in zip(c["frequencies"],c["amplitudes"],c["phases"]):
        signal+=amplitude*np.sin(2*np.pi*freq*time+phase)
    frames,window,spectrum=stft(signal,nfft,hop);power=abs(spectrum)**2/nfft
    edges,freqs,filters=mel_matrix(fs,nfft,c["mel_filters"]);mel=power@filters.T
    logmel=np.log(np.maximum(mel,1e-10));D=dct_matrix(c["mel_filters"]);mfcc=logmel@D.T
    truncated=mfcc.copy();truncated[:,c["mfcc_keep"]:]=0.
    reconstructed=truncated@D
    rng=np.random.default_rng(c["noise_seed"]);noise=rng.normal(size=n)
    noise*=np.linalg.norm(signal)/np.linalg.norm(noise)*10**(-c["noise_snr_db"]/20)
    noisy=signal+noise;_,_,noisy_spectrum=stft(noisy,nfft,hop)
    oracle_wave=istft(abs(spectrum)*np.exp(1j*np.angle(noisy_spectrum)),window,hop,n)
    sg=dict(sample_rate=fs,nfft=nfft,hop=hop,time_seconds=time,signal=signal,
        frames=frames,window=window,spectrum_real=spectrum.real,spectrum_imag=spectrum.imag,
        power=power,frequencies=freqs,mel_edges_hz=edges,mel_weights=filters,
        mel_power=mel,log_mel=logmel,dct=D,mfcc=mfcc,retained_coefficients=c["mfcc_keep"],
        reconstructed_log_mel=reconstructed,reconstruction_error=reconstructed-logmel,
        full_dct_reconstruction=mfcc@D,waveform_reconstruction=istft(spectrum,window,hop,n),
        noise=noise,noisy=noisy,noisy_phase=np.angle(noisy_spectrum),
        oracle_magnitude_waveform=oracle_wave,
        input_snr_db=10*np.log10(np.sum(signal**2)/np.sum(noise**2)),
        oracle_magnitude_snr_db=10*np.log10(np.sum(signal**2)/np.sum((oracle_wave-signal)**2)))
    source=np.array(c["voice_source"],float);target=np.array(c["voice_target"],float)
    vg=dict(source=source,target=target,**dtw(source,target))
    return jsonable({"config":c,"groups":{"custom_kld":kg,"custom_features":sg,"custom_dtw":vg}})

def leaves(value,path=""):
    if isinstance(value,np.ndarray) and value.ndim==0:value=value.item()
    if isinstance(value,dict):
        for key,item in value.items():
            yield from leaves(item,path+"."+str(key) if path else str(key))
    elif isinstance(value,(list,tuple,np.ndarray)):
        for i,item in enumerate(value):yield from leaves(item,f"{path}[{i}]")
        if not len(value):yield {"path":path,"type":"empty_list","value":"[]"}
    else:
        if isinstance(value,np.generic):value=value.item()
        yield {"path":path,"type":type(value).__name__,"value":value}

def save_result(result,directory):
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    (out/"results.json").write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    if "config" in result:(out/"config.json").write_text(json.dumps(result["config"],ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return out

def export_group(name,group,directory,show_all=True):
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(leaves(group));path=out/(name+".csv")
    frame.to_csv(path,index=False,float_format="%.17g")
    if show_all:
        link=os.path.relpath(path,Path(__file__).resolve().parents[3] / "notebooks").replace("\\","/")
        display(HTML(f'<details><summary>全部輸入與中間結果：{html.escape(name)}（{len(frame)} 列）</summary>'+
            frame.to_html(index=False,max_rows=None,max_cols=None,escape=True,border=0)+
            '</details><p><a href="'+html.escape(link)+'">下載完整 CSV</a></p>'))
    return {"file":path.name,"rows":len(frame),"columns":list(frame.columns)}

def table(name,values,directory,columns=None,index=None):
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    df=values.copy() if isinstance(values,pd.DataFrame) else pd.DataFrame(values,columns=columns,index=index)
    df.to_csv(out/(name+".csv"),index=index is not None,float_format="%.17g")
    display(HTML(df.to_html(index=index is not None,max_rows=None,max_cols=None,escape=True,border=0)))
    return {"file":name+".csv","rows":len(df),"columns":list(df.columns)}

def show_fields(group,fields):
    for field in fields:
        value=group[field];display(Markdown("**"+field+"**"))
        if isinstance(value,dict):
            if all(not isinstance(v,(list,dict)) for v in value.values()):
                df=pd.DataFrame({"field":list(value),"value":list(value.values())})
            else:df=pd.DataFrame(leaves(value))
        elif isinstance(value,list):
            if value and isinstance(value[0],dict):df=pd.DataFrame(leaves(value))
            else:
                try:a=np.asarray(value)
                except ValueError:a=np.asarray(value,dtype=object)
                if a.dtype==object:df=pd.DataFrame(leaves(value))
                else:df=pd.DataFrame(a if a.ndim<3 else a.reshape(a.shape[0],-1))
        else:df=pd.DataFrame({"value":[value]})
        display(HTML(df.to_html(index=False,max_rows=None,max_cols=None,escape=True,border=0)))

def custom_figures(result,directory):
    from make_figures import heat,COLORS
    import matplotlib.pyplot as plt
    out=Path(directory);out.mkdir(parents=True,exist_ok=True);records=[]
    def save(fig,name,caption):
        path=out/(name+".png");fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)
        records.append(dict(filename=path.name,caption=caption))
    g=result["groups"]
    if "custom_hmm" in g:
        d=g["custom_hmm"];fig,axes=plt.subplots(1,3,figsize=(12,5),layout="constrained")
        for ax,key,title in zip(axes,["alpha","gamma","em_transition"],
                               ["Forward alpha","State posterior","After one EM update"]):
            a=np.array(d[key]);heat(ax,a,title,list(range(a.shape[1])),list(range(a.shape[0])))
        save(fig,"custom-hmm","改動轉移、emission 或觀測後，forward、後驗與 EM 更新一起重算。")
        d=g["custom_ctc"];fig,axes=plt.subplots(1,3,figsize=(12,5),layout="constrained")
        for ax,key,title in zip(axes,["probabilities","class_posterior","logit_gradient"],
                               ["Network probabilities","Alignment posterior","Logit gradient"]):
            a=np.array(d[key]);im=heat(ax,a,title,list(range(a.shape[1])),list(range(a.shape[0])),key=="logit_gradient",limits=None if key=="logit_gradient" else (0,1))
            if key=="class_posterior":probability_image=im
        fig.colorbar(probability_image,ax=list(axes[:2]),label="Probability",shrink=.8)
        save(fig,"custom-ctc",f"這組自訂 logits 的 CTC loss 由 {d['nll']:.6f} 更新為 {d['loss_after']:.6f}。")
    else:
        d=g["custom_kld"];fig,axes=plt.subplots(1,3,figsize=(12,5),layout="constrained")
        for ax,key,title in zip(axes,["teacher_probabilities","mixed_targets","gradient"],
                               ["Teacher","Mixed targets","Logit gradient"]):
            a=np.array(d[key]);im=heat(ax,a,title,list(range(a.shape[1])),list(range(a.shape[0])),key=="gradient",limits=None if key=="gradient" else (0,1))
            if key=="mixed_targets":probability_image=im
        fig.colorbar(probability_image,ax=list(axes[:2]),label="Probability",shrink=.8)
        save(fig,"custom-kld",f"rho={d['rho']:g}；每次改值都重算混合目標、KL 與完整梯度。")
        d=g["custom_features"];fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
        t=np.array(d["time_seconds"])*1000
        axes[0,0].plot(t,d["signal"],label="Clean");axes[0,0].plot(t,d["oracle_magnitude_waveform"],alpha=.65,label="Clean magnitude + noisy phase")
        axes[0,0].set(xlabel="Time (ms)",ylabel="Amplitude",title="Phase diagnostic");axes[0,0].legend()
        for row in d["mel_weights"]:axes[0,1].plot(d["frequencies"],row)
        axes[0,1].set(xlabel="Hz",ylabel="Weight",title="Mel filters on current FFT grid")
        for ax,key,title in zip(axes[1],["mfcc","reconstruction_error"],["All MFCC coefficients","Log-mel error after coefficient truncation"]):
            a=np.array(d[key]);im=heat(ax,a,title,list(range(a.shape[1])),None,True,False);fig.colorbar(im,ax=ax)
        save(fig,"custom-features",f"目前保留 {d['retained_coefficients']} 個 MFCC 係數；所有圖直接使用此輪的訊號、FFT 與濾波器設定。")
        d=g["custom_dtw"];fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
        a=np.array(d["accumulated_cost"]);heat(ax,a,"Current DTW accumulated cost",list(range(a.shape[1])),list(range(a.shape[0])))
        p=np.array(d["path"]);ax.plot(p[:,1],p[:,0],"o-",color=COLORS[3])
        for label in ax.texts:
            x,y=label.get_position();label.set_position((x,y-.22));label.set_color("#18313a")
            label.set_bbox(dict(facecolor="white",alpha=.85,edgecolor="none",pad=1))
        ax.set(xlabel="Target frame",ylabel="Source frame")
        save(fig,"custom-dtw","來源或目標座標改變後，DTW 會重算所有格子與配對路徑。")
    (out/"figures.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return records

def prepare_training(directory,config,run_training=True):
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    if run_training:
        import speech_train
        with (out/"training-stdout.log").open("w",encoding="utf8") as log,contextlib.redirect_stdout(log):
            result=speech_train.run_training(out,config)
    else:
        result=json.loads((out/"results.json").read_text(encoding="utf8"))
    return result

def training_frames(result):
    rows=[]
    for name,model in result["models"].items():
        for stage,splits in model["evaluations"].items():
            for split,record in splits.items():
                rows.append({"model":name,"stage":stage,"split":split,"best_step":model["best_step"],**record["metrics"]})
    return pd.DataFrame(rows)

def parameter_labels(metadata):
    labels=[]
    for key in metadata["trainable_order"]:
        shape=metadata["trainable_shapes"][key]
        labels.extend(key+"["+",".join(map(str,idx))+"]" for idx in np.ndindex(tuple(shape)))
    return labels

def training_exports(result,training_dir,output_dir,models):
    directory=Path(training_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    inventory=[];all_metrics=training_frames(result)
    def emit(name,frame):
        frame.to_csv(out/(name+".csv"),index=False,float_format="%.17g")
        inventory.append({"file":name+".csv","rows":len(frame),"columns":list(frame.columns)})
    emit("all-model-metrics",all_metrics)
    history=pd.read_csv(directory/"history.csv");emit("all-training-history",history)
    config=json.loads((directory/"config.json").read_text(encoding="utf8"));meta=np.load(directory/"data_generation.npz",allow_pickle=False)
    data=np.load(directory/"data.npz",allow_pickle=False);splits=sorted({s.split("__")[0] for s in data.files})
    split_rows=[]
    for split in splits:
        lengths=data[split+"__lengths"];target_lengths=data[split+"__target_lengths"]
        split_rows.append(dict(split=split,utterances=len(lengths),frames=int(lengths.sum()),
            reference_symbols=int(target_lengths.sum()),min_frames=int(lengths.min()),max_frames=int(lengths.max()),
            speaker_ids=json.dumps(sorted(set(map(int,data[split+"__speaker_ids"])))) ))
    emit("dataset-splits",pd.DataFrame(split_rows))
    emit("speaker-calibration",pd.DataFrame(meta["speaker_vectors"],columns=["speaker_vector_0","speaker_vector_1"]).assign(speaker=range(len(meta["speaker_vectors"]))))
    model_rows=[];trace_rows=[];decoded=[]
    for name in models:
        record=result["models"][name];metadata=record["metadata"];labels=parameter_labels(metadata)
        model_rows.append(dict(model=name,parameters=metadata["parameters"],trainable=metadata["trainable_parameters"],
            best_step=record["best_step"],validation_sequence_error=record["best_selection"][0],
            validation_loss=record["best_selection"][1],loss=metadata["loss"]))
        path=directory/"models"/name
        with np.load(path/"first_update.npz",allow_pickle=False) as z:
            columns={"parameter":labels}
            for key in ["before","gradient","clipped_gradient","first_moment","second_moment","after"]:columns[key]=z[key]
            emit("first-update-"+name,pd.DataFrame(columns))
        with np.load(path/"first_twenty_updates.npz",allow_pickle=False) as z:
            for i,step in enumerate(z["step"]):
                trace_rows.append(dict(model=name,step=int(step),loss_before=float(z["objective_before_update"][i]),
                    gradient_norm=float(z["gradient_norm"][i]),clip_factor=float(z["clip_factor"][i]),
                    learning_rate=float(z["learning_rate"][i]),
                    update_norm=float(np.linalg.norm(z["after"][i]-z["before"][i])),
                    batch_indices=json.dumps(z["batch_indices"][i].tolist())))
        for split,ev in record["evaluations"]["best"].items():
            payload=json.loads((directory/ev["json"]).read_text(encoding="utf8"))
            for row in payload["decoded"]:
                decoded.append(dict(model=name,split=split,**{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()}))
    emit("selected-models",pd.DataFrame(model_rows));emit("first-twenty-update-summary",pd.DataFrame(trace_rows))
    emit("all-best-model-decoding",pd.DataFrame(decoded))
    (out/"table-index.json").write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return inventory

def probe_tables(training_dir,model,split,sample=0):
    p=Path(training_dir)/"models"/model/"probes"/f"{split}-{sample:03d}.npz"
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def show_figures(directory,manifest,lesson=None,groups=None):
    for item in manifest:
        if lesson and item.get("lesson") not in [lesson,"both"]:continue
        if groups and not set(groups).intersection(item.get("groups",[])):continue
        display(Image(filename=str(Path(directory)/item["filename"])))
        display(Markdown(item.get("caption",item.get("title",""))))
