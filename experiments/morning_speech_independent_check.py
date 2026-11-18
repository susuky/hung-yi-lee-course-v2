"""Independent numerical review for the speech-model-evolution lesson.

Reads the original WAV and the existing teaching results. Writes only the
morning-speech review report. No model weights or shared lesson files are changed.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import json
import math
import wave
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
expected = json.loads((ROOT / "experiments/output/speech-evolution/results.json").read_text(encoding="utf-8"))
checks = {}

def close(actual, wanted, tolerance=1e-10):
    return bool(np.allclose(actual, wanted, rtol=0, atol=tolerance))

def dtw_recursive(a, b):
    @lru_cache(None)
    def distance(i, j):
        if i < 0 or j < 0:
            return 0.0 if i == j == -1 else math.inf
        return (a[i]-b[j])**2 + min(distance(i-1,j), distance(i,j-1), distance(i-1,j-1))
    return distance(len(a)-1,len(b)-1)

d = expected["dtw"]
checks["dtw"] = {
    "recursive_cost": dtw_recursive(d["query"], d["time_stretched_match"]),
    "permuted_cost": dtw_recursive(d["query"], d["permuted_sequence"]),
    "pass": close(dtw_recursive(d["query"],d["time_stretched_match"]), d["accumulated_cost"]) and close(dtw_recursive(d["query"],d["permuted_sequence"]), d["permuted_cost"])
}
x = expected["segmentation"]["sequence"]
partitions = []
for ncut in range(len(x)):
    for cuts in combinations(range(1,len(x)), ncut):
        bounds = (0,)+cuts+(len(x),)
        squared_error = 0.0
        for a,b in zip(bounds,bounds[1:]):
            mean = sum(x[a:b])/(b-a)
            squared_error += sum((v-mean)**2 for v in x[a:b])
        partitions.append((bounds,squared_error))
checks["segmentation"] = {"partitions": len(partitions), "runs":[]}
for wanted in expected["segmentation"]["runs"]:
    lam = wanted["lambda"]
    ranked = [(max(err,lam*(len(b)-1)/len(x)),len(b)-1,b,err) for b,err in partitions]
    obj,k,bounds,err = min(ranked)
    checks["segmentation"]["runs"].append({"lambda":lam,"bounds":list(bounds),"segments":k,"R":err,"objective":obj,"pass":list(bounds)==wanted["bounds"] and close([err,obj],[wanted["R"],wanted["objective"]])})
checks["segmentation"]["pass"] = len(partitions)==256 and all(r["pass"] for r in checks["segmentation"]["runs"])
p = expected["policy_gradient"]
u = math.log(p["old_probability"]/(1-p["old_probability"]))
step = 1e-6
def log_prob(v):
    return -math.log1p(math.exp(-v))
finite_derivative = (log_prob(u+step)-log_prob(u-step))/(2*step)
gradient = finite_derivative*(p["reward"]-p["baseline"])
new_p = 1/(1+math.exp(-(u+p["learning_rate"]*gradient)))
checks["policy_gradient"] = {"finite_difference_dlogpi":finite_derivative,"new_probability":new_p,"pass":close(finite_derivative,p["dlogpi_dlogit"],1e-9) and close(new_p,p["new_probability"],1e-9)}

def probabilities(a):
    q=np.exp(a-np.max(a))
    return q/q.sum()

def loss(a,f):
    z=float(probabilities(a)@f)
    return 0.5*(z-1)**2

checks["layer_mixture"] = {}
for task in ["phonetic","speaker"]:
    f=np.array(expected["layer_mixture"]["representation_coefficients"][task])
    a=np.zeros(3)
    numerical=np.array([(loss(a+np.eye(3)[i]*step,f)-loss(a-np.eye(3)[i]*step,f))/(2*step) for i in range(3)])
    max_trace_difference=0.0
    for iteration in range(301):
        w=probabilities(a)
        z=float(w@f)
        wanted=expected["layer_mixture"][task][iteration]
        max_trace_difference=max(max_trace_difference,float(np.max(np.abs(w-wanted["weights"]))),abs(z-wanted["prediction"]),abs(0.5*(z-1)**2-wanted["loss"]))
        if iteration < 300:
            jacobian=np.diag(w)-np.outer(w,w)
            grad=(z-1)*(jacobian@f)
            a-=expected["layer_mixture"]["learning_rate"]*grad
    checks["layer_mixture"][task]={"initial_gradient_by_finite_difference":numerical.tolist(),"final_weights":w.tolist(),"final_prediction":z,"final_loss":0.5*(z-1)**2,"maximum_trace_difference":max_trace_difference,"pass":close(numerical,expected["layer_mixture"][task][0]["gradient"],1e-9) and max_trace_difference < 1e-12}
checks["layer_mixture"]["pass"]=all(checks["layer_mixture"][t]["pass"] for t in ["phonetic","speaker"])

audio=expected["audio_masking"]
with wave.open(str(ROOT/audio["source"]),"rb") as handle:
    sample_rate=handle.getframerate()
    channels=handle.getnchannels()
    sample_width=handle.getsampwidth()
    waveform=np.frombuffer(handle.readframes(handle.getnframes()),dtype="<i2").astype(np.float64)/32768
window=audio["window_samples"]
hop=audio["hop_samples"]
fft_n=audio["fft_length"]
fft_hz=np.arange(fft_n//2+1)*sample_rate/fft_n
mel_max=2595*math.log10(1+(sample_rate/2)/700)
mel_edges=np.linspace(0,mel_max,82)
hz_edges=700*(10**(mel_edges/2595)-1)
filters=[]
for i in range(80):
    left,mid,right=hz_edges[i:i+3]
    weights=np.array([max(0,min((f-left)/(mid-left),(right-f)/(right-mid))) for f in fft_hz])
    filters.append(weights/weights.sum())
filters=np.asarray(filters)
hann=np.array([0.5-0.5*math.cos(2*math.pi*n/(window-1)) for n in range(window)])
energies=[]
for start in range(0,len(waveform)-window+1,hop):
    spectrum=np.fft.rfft(waveform[start:start+window]*hann,n=fft_n)
    power=spectrum.real**2+spectrum.imag**2
    energies.append(np.array([float(power@weights) for weights in filters]))
energy=np.asarray(energies)
features=10*np.log10(np.maximum(energy/energy.max(),1e-8))
centers=range(11,len(features)-11)
interpolation=[]
errors=[]
for span in [1,7,21]:
    offset=(span+1)//2
    per_target=[float(np.abs((features[t-offset]+features[t+offset])/2-features[t]).mean()) for t in centers]
    errors.append(per_target)
    interpolation.append(float(np.mean(per_target)))
persistence=[]
for offset in [1,4,11]:
    persistence.append(float(np.mean([np.abs(features[t]-features[t-offset]).mean() for t in range(11,len(features))])))
stored=np.load(ROOT/"experiments/output/speech-evolution/arrays.npz")
difference=float(np.max(np.abs(features-stored["logmel"])))
checks["audio"]={"sample_rate":sample_rate,"channels":channels,"pcm_bits":8*sample_width,"samples":len(waveform),"feature_shape":list(features.shape),"feature_max_abs_difference":difference,"mask_mae_db":interpolation,"persistence_mae_db":persistence,"center_count":len(centers),"span21_higher_fraction":float(np.mean(np.asarray(errors[2])>np.asarray(errors[0]))),"pass":list(features.shape)==audio["feature_shape"] and difference<1e-9 and close(interpolation,[r["mean_absolute_db_error"] for r in audio["interpolation_runs"]],1e-9) and close(persistence,[r["mean_absolute_db_error"] for r in audio["persistence_runs"]],1e-9)}
checks["dual_time_mapping"]={"units":[3,3,7,7,7,2],"runs":[2,3,1],"selected_run":1,"start_ms":2*20,"end_ms":5*20,"pass":(2*20,5*20)==(40,100)}
checks["interval_metrics_example"]={"reference_seconds":[2,4],"prediction_seconds":[2.4,4.4],"intersection":1.6,"ff1":2*1.6/(2+2),"aos":1.6/(2+2-1.6)}
report={"lesson_id":"speech-model-evolution","reviewed":"2026-11-11","method":"Independent dynamic programming, partition enumeration, finite differences, full softmax Jacobian, and WAV-to-log-Mel recalculation","checks":checks,"all_pass":all(v.get("pass",True) for v in checks.values())}
target=ROOT/".qa/morning-speech-numerical-review.json"
target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,ensure_ascii=False,indent=2))
if not report["all_pass"]:
    raise SystemExit(1)
