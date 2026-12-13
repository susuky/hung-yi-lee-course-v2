"""Reproduce the speech lessons' real codec run and labelled teaching calculations.
Run with .qa/torch-env/Scripts/python.exe experiments/speech_codec_examples.py.
The pre-trained facebook/encodec_24khz weights are acquired separately.
"""
from pathlib import Path
import json, math, subprocess, time, platform
import numpy as np
import torch
import transformers
from scipy.io import wavfile
from transformers import EncodecModel

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/speech-codec"
AUDIO=ROOT/"assets/audio/speech-codec"
OUT.mkdir(parents=True,exist_ok=True)
AUDIO.mkdir(parents=True,exist_ok=True)
SR=24000
START=425.0
DURATION=6.0
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

def relative(path):
    return str(path.relative_to(ROOT)).replace(chr(92),"/")

def teaching_examples():
    target=2.7
    residual=target
    stages=[]
    reconstruction=0.0
    for book in [[0.,2.,4.],[-.5,0.,.5],[-.2,0.,.2]]:
        distances=[(residual-value)**2 for value in book]
        index=int(np.argmin(distances))
        before=residual
        code=book[index]
        reconstruction+=code
        residual-=code
        stages.append(dict(codebook=book,index=index,value=code,residual_before=before,squared_distances=distances,reconstruction=reconstruction,residual_after=residual))
    frames=4
    layers=3
    layerwise=[dict(time=t,layer=q) for q in range(layers) for t in range(frames)]
    interleaved=[dict(time=t,layer=q) for t in range(frames) for q in range(layers)]
    per_code_seconds=.01
    text_frames=[8,27,10,25]
    buffers=[]
    for compute in [.5,1.4,2.2]:
        playable=2.0
        scheduling=.1
        available=playable-compute-scheduling
        buffers.append(dict(playable_seconds=playable,next_audio_compute_seconds=compute,scheduling_seconds=scheduling,reasoning_seconds=max(0,available),stall_without_reasoning_seconds=max(0,-available)))
    return dict(label="Authored teaching examples, not measurements of an LLM.",rvq=dict(target=target,stages=stages),token_budgets=[dict(frame_rate=f,layers=q,seconds=t,codebook_size=c,indices=int(f*q*t),temporal_steps=int(f*t),fixed_bits_per_index=int(math.log2(c)),nominal_bps=f*q*math.log2(c)) for f,q,t,c in [(50,8,2,1024),(12.5,8,300,2048),(25,4,10,1024)]],variable_alignment=dict(frame_rate=50,text_tokens=["A","B","C","D"],frames_per_text=text_frames,durations_seconds=[n/50 for n in text_frames],total_frames=sum(text_frames),total_seconds=sum(text_frames)/50),ordering=dict(frames=frames,layers=layers,seconds_per_code=per_code_seconds,layerwise=layerwise,interleaved=interleaved,first_complete_frame_layerwise_seconds=(frames*(layers-1)+1)*per_code_seconds,first_complete_frame_interleaved_seconds=layers*per_code_seconds),buffer_examples=buffers)

def main():
    ffmpeg=r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"
    source=AUDIO/"source-24k-mono.wav"
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-ss",str(START),"-i",str(ROOT/"sources/video/gkAyqoQkOSk.mp4"),"-t",str(DURATION),"-vn","-ac","1","-ar",str(SR),"-c:a","pcm_s16le","-y",str(source)],check=True)
    sr,pcm=wavfile.read(source)
    if sr!=SR or pcm.ndim!=1 or len(pcm)!=int(SR*DURATION):
        raise ValueError(f"Unexpected source dimensions: {sr}, {pcm.shape}")
    x=pcm.astype(np.float32)/32768.
    values=torch.from_numpy(x)[None,None]
    mask=torch.ones_like(values,dtype=torch.bool)
    print("Loading local pre-trained EnCodec",flush=True)
    model=EncodecModel.from_pretrained(str(ROOT/".qa/models/encodec_24khz"),local_files_only=True).eval()
    samples=int(len(x))
    hop=int(np.prod(model.config.upsampling_ratios))
    frame_rate=SR/hop
    bits=int(math.log2(model.config.codebook_size))
    arrays={"source":x}
    runs=[]
    with torch.inference_mode():
        for bw in [1.5,3.,6.]:
            started=time.perf_counter()
            encoded=model.encode(values,padding_mask=mask,bandwidth=bw)
            encode_seconds=time.perf_counter()-started
            started=time.perf_counter()
            decoded=model.decode(encoded.audio_codes,encoded.audio_scales,padding_mask=mask,last_frame_pad_length=encoded.last_frame_pad_length).audio_values
            decode_seconds=time.perf_counter()-started
            y=decoded[0,0].cpu().numpy()[:samples]
            codes=encoded.audio_codes.cpu().numpy()
            label=str(bw).replace(".","p")
            arrays["reconstruction_"+label]=y
            arrays["codes_"+label]=codes
            error=y.astype(np.float64)-x.astype(np.float64)
            mse=float(np.mean(error**2))
            snr=10*math.log10(float(np.sum(x.astype(np.float64)**2))/float(np.sum(error**2)))
            wav=AUDIO/f"reconstruction-{label}kbps.wav"
            clipped=np.clip(y,-1.,32767/32768.)
            wavfile.write(wav,SR,np.round(clipped*32768).astype(np.int16))
            indices=int(codes.size)
            record=dict(bandwidth_kbps=bw,audio_codes_shape=list(codes.shape),code_min=int(codes.min()),code_max=int(codes.max()),codebook_layers=int(codes.shape[2]),temporal_frames=int(codes.shape[-1]),index_count=indices,fixed_width_payload_bits=indices*bits,fixed_width_payload_bytes=indices*bits/8,nominal_bitrate_bps=indices*bits/DURATION,raw_pcm_payload_bytes=samples*2,payload_ratio=(samples*2)/(indices*bits/8),encode_seconds=encode_seconds,decode_seconds=decode_seconds,total_real_time_factor=(encode_seconds+decode_seconds)/DURATION,waveform_mse=mse,waveform_snr_db=snr,peak_abs=float(np.abs(y).max()),samples_clipped_for_pcm=int(np.count_nonzero(y!=clipped)),reconstruction_audio=relative(wav),wav_container_bytes=wav.stat().st_size,first_16_codes_per_layer=codes[0,0,:,:16].tolist())
            runs.append(record)
            print(json.dumps(record,ensure_ascii=False),flush=True)
    np.savez(OUT/"arrays.npz",**arrays)
    result=dict(status="completed",experiment_type="Actual inference with frozen pre-trained codec weights; no LLM generation or weight updates.",model=dict(repository="facebook/encodec_24khz",local_directory=".qa/models/encodec_24khz",parameter_count=sum(p.numel() for p in model.parameters()),sampling_rate=SR,channels=1,upsampling_ratios=model.config.upsampling_ratios,hop_samples=hop,frame_rate_hz=frame_rate,codebook_size=model.config.codebook_size,fixed_bits_per_index=bits,chunk_length=model.config.chunk_length),source=dict(video_id="gkAyqoQkOSk",start_seconds=START,end_seconds=START+DURATION,sample_count=samples,duration_seconds=DURATION,audio_file=relative(source),waveform_min=float(x.min()),waveform_max=float(x.max()),pcm_bits=16,raw_pcm_payload_bytes=samples*2,wav_container_bytes=source.stat().st_size),environment=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,device="CPU",threads=2),metrics_note="Waveform MSE and SNR compare input and decoded float samples at identical sample positions, before saving 16-bit WAV; no lag compensation or perceptual quality score. Payload counts assume fixed-width indices and exclude any container metadata, optional entropy coding, model weights, or streaming overhead.",runs=runs,teaching_examples=teaching_examples())
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Wrote",relative(OUT/"results.json"),flush=True)
if __name__=="__main__":
    main()
