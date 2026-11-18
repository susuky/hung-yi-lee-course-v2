"""Small CPU examples for attention-applications.
Run: .qa/torch-env/Scripts/python.exe experiments/morning-attentionapps2026-examples.py
Replot: append --plots-only. Training uses separate generated train/validation/test sets.
"""
from pathlib import Path
import argparse, json, math, platform, time, wave
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-attentionapps2026"
FIG = ROOT / "assets/experiments/morning-attentionapps2026"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
DTYPE = torch.float64

def jsonable(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    return x

def softmax(s, allowed=None):
    if allowed is not None: s = np.where(allowed, s, -np.inf)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def numerical_examples():
    data = {}
    report = {}
    sr, win, hop = 16000, 400, 160
    t = np.arange(sr) / sr
    signal = 0.7 * np.sin(2 * np.pi * np.where(t < 0.5, 320.0, 960.0) * t)
    starts = np.arange(0, len(signal) - win + 1, hop)
    frames = np.stack([signal[s:s+win] for s in starts])
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(win), axis=-1))
    frequencies = np.fft.rfftfreq(win, 1/sr)
    data.update(audio_signal=signal, audio_t=t, audio_spectrum=spectrum,
                audio_frequencies=frequencies, audio_frame_starts=starts)
    with wave.open(str(OUT / "two-tones.wav"), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes(np.rint(signal * 32767).astype("<i2").tobytes())
    short_samples = int(0.6 * sr)
    report["audio"] = {
        "sample_rate":sr, "samples":len(signal), "window_samples":win,
        "hop_samples":hop, "padding":False, "window":f"np.hanning({win})",
        "frame_shape":frames.shape, "spectrum_shape":spectrum.shape,
        "frequencies_Hz":[320,960],
        "frame20_peak_Hz":frequencies[spectrum[20].argmax()],
        "frame70_peak_Hz":frequencies[spectrum[70].argmax()],
        "first_frame_samples":[0,win-1], "second_frame_samples":[hop,hop+win-1],
        "last_frame_samples":[int(starts[-1]),int(starts[-1]+win-1)],
        "frame_counts":{"1_second":len(frames),
                        "0.6_seconds":(short_samples-win)//hop+1,
                        "10_seconds":(10*sr-win)//hop+1},
        "two_item_padded_feature_shape":[2,len(frames),spectrum.shape[-1]],
        "two_item_valid_frames":[len(frames),(short_samples-win)//hop+1],
        "wav":"experiments/output/morning-attentionapps2026/two-tones.wav"
    }

    q = np.array([[1.],[2.],[3.]])
    v = np.array([[2.],[4.],[6.]])
    reference_a = softmax(q @ q.T)
    reference_o = reference_a @ v
    qp = np.pad(q, ((0,2),(0,0)))
    vp = np.pad(v, ((0,2),(0,0)))
    scores = qp @ qp.T
    valid = np.arange(5) < 3
    raw_a = softmax(scores)
    masked_a = softmax(scores, valid[None,:])
    raw_o, masked_o = raw_a @ vp, masked_a @ vp
    report["padding"] = {
        "Q_and_K":q, "V":v, "padded_Q_and_K":qp, "padded_V":vp,
        "valid_mask":valid, "scores":scores,
        "reference_weights":reference_a, "reference_output":reference_o,
        "unmasked_weights":raw_a,"unmasked_output":raw_o,
        "key_masked_weights":masked_a,"key_masked_output":masked_o,
        "reference_pool":reference_o.mean(),
        "raw_all_rows_pool":raw_o.mean(),
        "key_mask_only_all_rows_pool":masked_o.mean(),
        "key_mask_and_valid_query_pool":masked_o[valid].mean(),
        "true_rows_max_error":np.max(np.abs(masked_o[valid]-reference_o)),
        "unmasked_true_rows_max_error":np.max(np.abs(raw_o[valid]-reference_o))
    }

    rng = np.random.default_rng(61101)
    length, width, radius = 64, 8, 2
    q, k, v = [rng.normal(size=(length,width)) for _ in range(3)]
    index = np.arange(length)
    allowed = np.abs(index[:,None] - index[None,:]) <= radius
    dense_a = softmax(q @ k.T / math.sqrt(width), allowed)
    dense_o = dense_a @ v
    local_o = []
    slice_widths = []
    for i in range(length):
        lo, hi = max(0,i-radius), min(length,i+radius+1)
        weights = softmax(q[i:i+1] @ k[lo:hi].T / math.sqrt(width))
        local_o.append((weights @ v[lo:hi])[0])
        slice_widths.append(hi-lo)
    local_o = np.stack(local_o)
    report["local"] = {
        "length":length,"head_width":width,"radius":radius,
        "dense_score_shape":[length,length],
        "dense_scores_computed":length*length,
        "local_scores_computed":sum(slice_widths),
        "local_slice_widths":slice_widths,"maximum_local_score_shape":[1,max(slice_widths)],
        "formula_pairs":length*(2*radius+1)-radius*(radius+1),
        "mask":allowed,"dense_weights":dense_a,
        "first_channel_dense_output":dense_o[:,0],
        "first_channel_local_output":local_o[:,0],
        "max_output_error":np.max(np.abs(dense_o-local_o)),
        "original_1000_radius50_pairs":1000*101-50*51,
        "timing_claim":"Pair counts and output equality; Python-loop speed is not compared."
    }
    data.update(local_Q=q, local_K=k, local_V=v)

    image = np.arange(64).reshape(8,8)
    patches = image.reshape(2,4,2,4).transpose(0,2,1,3).reshape(4,16)
    restored = patches.reshape(2,2,4,4).transpose(0,2,1,3).reshape(8,8)
    tensor_image = torch.tensor(image)[None,None]
    tensor_patches = patchify(tensor_image)
    report["patches"] = {
        "image":image, "correct_patches":patches,
        "naive_reshape":image.reshape(4,16), "restored":restored,
        "restore_max_error":np.max(np.abs(image-restored)),
        "torch_unfold_max_error":np.max(np.abs(patches-tensor_patches.numpy()[0])),
        "torch_unfold_shape":[1,1,2,2,4,4],
        "patch_shape":[1,4,16],
        "rgb224":{"image_shape":[224,224,3],"patch_side":16,"patches":196,
                  "flattened_width":768,"with_cls":197,"score_pairs":38809,
                  "pixel_tokens":50176,"pixel_score_pairs":50176**2,
                  "pixel_score_float32_GiB":50176**2*4/(1024**3)}
    }

    signal = np.array([1.,3.,2.,4.,0.])
    padded = np.pad(signal,(1,1))
    head_masks = np.zeros((3,len(signal),len(padded)),dtype=bool)
    for h, offset in enumerate([-1,0,1]):
        for i in range(len(signal)):
            head_masks[h,i,i+1+offset] = True
    head_weights = softmax(np.zeros_like(head_masks,dtype=float),head_masks)
    head_values = head_weights @ padded
    kernel = np.array([1.,-2.,1.])
    merged = np.einsum("h,hi->i",kernel,head_values)
    direct = np.array([padded[i:i+3]@kernel for i in range(len(signal))])
    torch_result = torch.nn.functional.conv1d(
        torch.tensor(signal)[None,None],torch.tensor(kernel)[None,None],padding=1
    ).numpy().ravel()
    report["convolution"] = {
        "signal":signal,"padded_signal":padded,"offsets":[-1,0,1],
        "head_masks":head_masks,"head_weights":head_weights,
        "head_values":head_values,"output_projection":kernel,
        "merged_output":merged,"direct_filter_output":direct,
        "torch_conv1d_output":torch_result,
        "max_error":max(np.max(np.abs(merged-direct)),np.max(np.abs(merged-torch_result))),
        "boundary":"Explicit zero values at the two padded positions; every head has one key."
    }

    graph_mask = np.array([[1,1,0],[1,1,1],[0,1,1]],dtype=bool)
    a = softmax(np.zeros((3,3)),graph_mask)
    values = np.array([[1.],[2.],[9.]])
    changed = np.array([[1.],[2.],[99.]])
    p = np.array([2,0,1])
    ap = softmax(np.zeros((3,3)),graph_mask[p][:,p])
    perm_correct = ap @ values[p]
    perm_features_only = a @ values[p]
    report["graph"] = {
        "allowed":graph_mask,"weights":a,"two_hop_weights":a@a,
        "values":values,"layer1":a@values,"layer2":a@a@values,
        "changed_values":changed,"changed_layer1":a@changed,
        "changed_layer2":a@a@changed,
        "node1_two_hop_change":float((a@a@(changed-values))[0,0]),
        "permutation":p,"permuted_weights":ap,
        "correct_permuted_output":perm_correct,
        "expected_permuted_output":(a@values)[p],
        "features_only_permuted_output":perm_features_only,
        "equivariance_max_error":np.max(np.abs(perm_correct-(a@values)[p])),
        "features_only_max_error":np.max(np.abs(perm_features_only-(a@values)[p]))
    }
    return report, data

def patchify(images):
    # B,C,H,W -> B,grid_y,grid_x,C,patch_y,patch_x -> B,4,16
    p = images.unfold(2,4,4).unfold(3,4,4)
    return p.permute(0,2,3,1,4,5).reshape(images.shape[0],4,16)

def images_from_values(values):
    x = torch.as_tensor(values,dtype=DTYPE).reshape(-1,2,2)
    return x.repeat_interleave(4,dim=1).repeat_interleave(4,dim=2)[:,None]

def paired_images(base_count, seed):
    rng = np.random.default_rng(seed)
    base = rng.uniform(-1.,1.,(base_count,4))
    swapped = base[:,[3,1,2,0]]
    values = np.stack([base,swapped],axis=1).reshape(-1,4)
    labels = (values[:,0] > values[:,3]).astype(float)
    return images_from_values(values), torch.tensor(labels), values

class TinyPatchAttention(nn.Module):
    def __init__(self, use_positions):
        super().__init__()
        self.use_positions = use_positions
        self.embed = nn.Linear(20,16)  # 16 patch values plus four position-ID channels
        self.cls = nn.Parameter(torch.randn(1,1,16)*0.02)
        self.qkv = nn.Linear(16,48,bias=False)
        self.output = nn.Linear(16,16)
        self.ff = nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
        self.classifier = nn.Linear(16,1)

    def forward(self, images, position_rows=None, return_attention=False):
        patches = patchify(images)
        batch = patches.shape[0]
        if position_rows is None:
            position_rows = torch.eye(4,dtype=images.dtype)
        if not self.use_positions:
            position_rows = torch.zeros_like(position_rows)
        ids = position_rows[None].expand(batch,-1,-1)
        embedded = self.embed(torch.cat([patches,ids],dim=-1))
        x = torch.cat([self.cls.expand(batch,-1,-1),embedded],dim=1)
        qkv = self.qkv(x).reshape(batch,5,3,2,8).permute(2,0,3,1,4)
        q,k,v = qkv.unbind(0)
        a = torch.softmax(q @ k.transpose(-1,-2)/math.sqrt(8),dim=-1)
        attended = (a @ v).transpose(1,2).reshape(batch,5,16)
        hidden = x + self.output(attended)
        hidden = hidden + self.ff(hidden)
        logits = self.classifier(hidden[:,0]).squeeze(-1)
        return (logits,a) if return_attention else logits

def image_training():
    split_configs = {"train":(192,61111),"validation":(64,61112),"test":(128,61113)}
    datasets = {k:paired_images(*v) for k,v in split_configs.items()}
    train_x,train_y,_ = datasets["train"]
    val_x,val_y,_ = datasets["validation"]
    test_x,test_y,test_values = datasets["test"]
    data = {}
    for name,(x,y,values) in datasets.items():
        data["patch_"+name+"_values"] = values
        data["patch_"+name+"_labels"] = y.numpy()
    records = {}
    loss_fn = nn.BCEWithLogitsLoss()
    steps,lr = 600,0.01
    for use_positions in [False,True]:
        torch.manual_seed(61110)
        model = TinyPatchAttention(use_positions)
        optimizer = torch.optim.Adam(model.parameters(),lr=lr)
        trace = []
        started = time.perf_counter()
        for step in range(steps+1):
            if step % 50 == 0:
                model.eval()
                with torch.no_grad():
                    tr = model(train_x)
                    va = model(val_x)
                    trace.append({
                        "update":step,"train_CE":loss_fn(tr,train_y).item(),
                        "validation_CE":loss_fn(va,val_y).item(),
                        "train_accuracy":((tr>=0)==train_y.bool()).double().mean().item(),
                        "validation_accuracy":((va>=0)==val_y.bool()).double().mean().item()
                    })
            if step == steps: break
            model.train()
            optimizer.zero_grad()
            loss = loss_fn(model(train_x),train_y)
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter()-started
        model.eval()
        with torch.no_grad():
            test_logits = model(test_x)
            test_prob = torch.sigmoid(test_logits)
            pair_logits = test_logits.reshape(-1,2)
            probe_values = np.array([[0.9,-0.6,0.1,-0.4]])
            swapped_values = probe_values[:,[3,1,2,0]]
            permutation = [1,3,0,2]
            row_values = probe_values[:,permutation]
            orig_logits,orig_a = model(images_from_values(probe_values),return_attention=True)
            swap_logits,swap_a = model(images_from_values(swapped_values),return_attention=True)
            carried_logits = model(images_from_values(row_values),torch.eye(4)[permutation])
            fixed_ids_logits = model(images_from_values(row_values))
        name = "with_position" if use_positions else "without_position"
        wrong = np.flatnonzero((test_logits.numpy()>=0) != test_y.numpy().astype(bool))
        records[name] = {
            "parameters":sum(p.numel() for p in model.parameters()),
            "updates":steps,"training_seconds":elapsed,
            "trace":trace,
            "test_CE":loss_fn(test_logits,test_y).item(),
            "test_accuracy":((test_logits>=0)==test_y.bool()).double().mean().item(),
            "test_probabilities":test_prob,
            "test_logits":test_logits,
            "swapped_test_pair_max_logit_gap":(pair_logits[:,0]-pair_logits[:,1]).abs().max().item(),
            "test_mistakes":[{"index":int(i),"values":test_values[i].tolist(),
                              "label":test_y[i].item(),"probability":test_prob[i].item()}
                             for i in wrong[:8]],
            "probe":{
                "values":probe_values[0],"label":1,
                "swapped_values":swapped_values[0],"swapped_label":0,
                "original_probability":torch.sigmoid(orig_logits).item(),
                "swapped_probability":torch.sigmoid(swap_logits).item(),
                "permutation":permutation,
                "row_reordered_with_carried_position_probability":torch.sigmoid(carried_logits).item(),
                "row_reordered_with_fixed_position_probability":torch.sigmoid(fixed_ids_logits).item(),
                "carried_position_logit_error":abs((orig_logits-carried_logits).item()),
                "original_attention":orig_a[0],
                "swapped_attention":swap_a[0]
            },
            "model_file":f"experiments/output/morning-attentionapps2026/{name}.pt"
        }
        torch.save({"state_dict":model.state_dict(),"use_positions":use_positions},OUT/f"{name}.pt")
        print("Image",name,"test accuracy",records[name]["test_accuracy"],
              "test CE",records[name]["test_CE"],flush=True)
    return {
        "task":"Label 1 iff the top-left constant-valued 4x4 patch exceeds bottom-right.",
        "splits":{k:{"base_count":v[0],"paired_examples":2*v[0],"seed":v[1]}
                  for k,v in split_configs.items()},
        "paired_construction":"Every base image is accompanied by its top-left/bottom-right swap with the opposite label.",
        "training":{"initialization_seed":61110,"optimizer":"Adam","lr":lr,
                    "betas":[0.9,0.999],"eps":1e-8,"weight_decay":0.,
                    "updates":steps,"batch_size":len(train_x),
                    "selection":"Fixed final checkpoint; validation is logged, test evaluated after training."},
        "architecture":{"image":[1,8,8],"patches":[4,16],
                        "position_channels":4,"concatenated_input":[4,20],
                        "embedding":[4,16],"with_cls":[5,16],"heads":2,"head_width":8,
                        "Q_K_V_each_per_batch":[2,5,8],"attention":[2,5,5],
                        "blocks":1,"FF_hidden":32,"pool":"CLS","dropout":0.,
                        "no_position_control":"The same four position channels are set to zero."},
        "probe_label_after_row_reordering_with_fixed_ids":0,
        "models":records
    },data

def graph_training(a):
    def paired_signals(base_count,seed):
        base = np.random.default_rng(seed).uniform(0.25,2.,base_count)
        return np.stack([base,-base],axis=1).ravel()
    train_y = torch.tensor(paired_signals(64,61121))
    test_y = torch.tensor(paired_signals(64,61122))
    # Only node 3 initially carries the target signal; node 1 is the readout site.
    matrices = {"neighbor_one_layer":a,
                "neighbor_two_layers":a@a,
                "global_one_layer":np.ones((3,3))/3}
    records = {}
    steps,lr = 400,1.
    for name,matrix in matrices.items():
        coefficient = float(matrix[0,2])
        train_h, test_h = coefficient*train_y, coefficient*test_y
        w = nn.Parameter(torch.tensor(0.))
        optimizer = torch.optim.SGD([w],lr=lr)
        trace = []
        initial_gradient = -2*torch.mean(train_h*train_y).item()
        for step in range(steps+1):
            if step % 25 == 0:
                trace.append({"update":step,"weight":w.item(),
                              "train_MSE":torch.mean((w*train_h-train_y)**2).item()})
            if step == steps: break
            optimizer.zero_grad()
            loss = torch.mean((w*train_h-train_y)**2)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            prediction = w*test_h
        variance = torch.mean(train_y**2).item()
        closed_weight = ((1-(1-2*lr*coefficient**2*variance)**steps)/coefficient
                         if coefficient else 0.)
        records[name] = {
            "coefficient_node3_to_node1":coefficient,
            "initial_weight_gradient":initial_gradient,"final_weight":w.item(),
            "closed_form_GD_weight":closed_weight,
            "weight_closed_form_error":abs(w.item()-closed_weight),
            "trace":trace,"test_MSE":torch.mean((prediction-test_y)**2).item(),
            "test_predictions":prediction,"parameters":1,"updates":steps,
            "target_weight":(1/coefficient if coefficient else None)
        }
        print("Graph",name,"weight",w.item(),"test MSE",records[name]["test_MSE"],flush=True)
    return {
        "task":"Read the signed scalar initially stored at node 3 from node 1.",
        "initial_node_features":"[0,0,y] for each independently sampled graph.",
        "training":{"train_examples":len(train_y),"test_examples":len(test_y),
                    "train_seed":61121,"test_seed":61122,"optimizer":"SGD",
                    "learning_rate":lr,"updates":steps,"initial_weight":0.,
                    "bias":False,"loss":"mean((w*h-y)^2)","attention":"fixed uniform allowed-neighbor weights"},
        "train_y":train_y,"test_y":test_y,
        "train_target_second_moment":torch.mean(train_y**2).item(),
        "test_zero_prediction_MSE":torch.mean(test_y**2).item(),
        "models":records
    }

def plot_examples(report,data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.unicode_minus":False})
    colors = ["#2878b5","#e57b25","#21966f"]
    paths = []
    def save(fig,name):
        path = FIG/name
        fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        paths.append(path.relative_to(ROOT).as_posix())
    def heat(ax,arr,title,labels_x=None,labels_y=None,vmin=None,vmax=None,cmap="Blues",fmt=".2f"):
        arr=np.asarray(arr)
        im=ax.imshow(arr,aspect="auto",vmin=vmin,vmax=vmax,cmap=cmap)
        ax.set_title(title)
        if labels_x is not None:
            ax.set_xticks(range(arr.shape[1]),labels_x)
        if labels_y is not None:
            ax.set_yticks(range(arr.shape[0]),labels_y)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value=arr[i,j]
                threshold=(vmin+vmax)/2 if vmin is not None and vmax is not None else (arr.max()+arr.min())/2
                ax.text(j,i,format(value,fmt),ha="center",va="center",fontsize=9,
                        color="white" if (abs(value)>.7 if cmap=="coolwarm" else value>threshold) else "#172735")
        return im

    fig,axs=plt.subplots(2,1,figsize=(10,7),gridspec_kw={"height_ratios":[1,1.7]})
    t=data["audio_t"];signal=data["audio_signal"]
    sel=t<.055
    axs[0].plot(t[sel]*1000,signal[sel],lw=1,color="#273c50")
    window_ms=1000*report["audio"]["window_samples"]/report["audio"]["sample_rate"]
    hop_ms=1000*report["audio"]["hop_samples"]/report["audio"]["sample_rate"]
    for j in range(3):
        start_ms=j*hop_ms
        axs[0].axvspan(start_ms,start_ms+window_ms,color=colors[j],alpha=.15,
                      label=f"frame {j}: {start_ms:g}-{start_ms+window_ms:g} ms")
    axs[0].set(xlabel="Time (ms)",ylabel="Amplitude",
               title=f"{window_ms:g} ms windows, shifted by {hop_ms:g} ms")
    axs[0].legend(loc="upper center",ncol=3,bbox_to_anchor=(.5,1.32),fontsize=9)
    spectrum=data["audio_spectrum"];freq=data["audio_frequencies"]
    spec_db=20*np.log10(np.maximum(spectrum,1e-8)/spectrum.max())
    keep=freq<=1600
    centers=(data["audio_frame_starts"]+(report["audio"]["window_samples"]-1)/2)/report["audio"]["sample_rate"]
    im=axs[1].pcolormesh(centers,freq[keep],spec_db[:,keep].T,shading="nearest",vmin=-60,vmax=0,cmap="magma")
    axs[1].axvline(.5,color="white",ls="--",lw=1)
    axs[1].set(xlabel="Window center (s)",ylabel="Frequency (Hz)",
               title=f"{spectrum.shape[0]} frames x {spectrum.shape[1]} frequency bins: synthetic 320 Hz then 960 Hz")
    fig.colorbar(im,ax=axs[1],label="dB relative to the largest magnitude")
    fig.tight_layout()
    save(fig,"audio-frames.png")

    p=report["padding"]
    fig=plt.figure(figsize=(10,8))
    gs=fig.add_gridspec(2,2,height_ratios=[1.2,1])
    for ax,key,title in [(fig.add_subplot(gs[0,0]),"unmasked_weights","No key mask"),
                         (fig.add_subplot(gs[0,1]),"key_masked_weights","Mask the two padded keys")]:
        heat(ax,p[key],title,["1","2","3","pad","pad"],["1","2","3","pad","pad"],0,1)
        ax.set(xlabel="Read from key",ylabel="Query row")
    ax=fig.add_subplot(gs[1,:])
    locations=np.arange(5)
    ax.bar(locations-.16,np.asarray(p["unmasked_output"]).ravel(),.32,label="No mask",color=colors[1])
    ax.bar(locations+.16,np.asarray(p["key_masked_output"]).ravel(),.32,label="Key mask",color=colors[0])
    ax.set_xticks(locations,["1","2","3","padded query 4","padded query 5"])
    ax.set(ylabel="Attention output",title="Padded queries still read valid values; exclude them from pooling")
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.14))
    fig.tight_layout()
    save(fig,"padding-attention.png")

    local=report["local"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    axs[0].imshow(local["mask"],cmap="Blues",vmin=0,vmax=1)
    axs[0].set(xlabel="Key index",ylabel="Query index",title="L=64, radius=2: 314 allowed pairs")
    axs[1].plot(local["first_channel_dense_output"],label="Dense scores + mask",color=colors[0],lw=2)
    axs[1].plot(local["first_channel_local_output"],"o",ms=3,mfc="none",label="314 local scores",color=colors[1])
    axs[1].set(xlabel="Query index",ylabel="Output channel 0",
               title=f"Maximum output difference: {local['max_output_error']:.2e}")
    axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=1)
    fig.tight_layout()
    save(fig,"local-attention.png")

    patch=report["patches"]
    fig,axs=plt.subplots(1,2,figsize=(13,4.8),gridspec_kw={"width_ratios":[1,1.8]})
    heat(axs[0],patch["image"],"8 x 8 image: each value is its pixel index",
         list(range(8)),list(range(8)),0,63,fmt=".0f")
    axs[0].axhline(3.5,color="#e45c2a",lw=3)
    axs[0].axvline(3.5,color="#e45c2a",lw=3)
    heat(axs[1],patch["correct_patches"],"Four rows; each row contains one 4 x 4 patch",
         list(range(16)),["top left","top right","bottom left","bottom right"],0,63,fmt=".0f")
    axs[0].set(xlabel="Column",ylabel="Row")
    axs[1].set(xlabel="Position inside a flattened patch")
    fig.tight_layout()
    save(fig,"patch-layout.png")

    models=report["image_training"]["models"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    for name,color in [("without_position",colors[1]),("with_position",colors[0])]:
        trace=models[name]["trace"]
        steps=[d["update"] for d in trace]
        label=name.replace("_"," ")
        axs[0].plot(steps,[d["train_CE"] for d in trace],color=color,label=label+" / train")
        axs[0].plot(steps,[d["validation_CE"] for d in trace],color=color,ls="--",label=label+" / validation")
        axs[1].plot(steps,[100*d["validation_accuracy"] for d in trace],color=color,label=label)
    axs[0].axhline(math.log(2),ls=":",color="#666666",lw=1)
    axs[0].set(xlabel="Optimizer updates",ylabel="Binary cross-entropy",title="Same paired task, different position inputs")
    axs[1].set(xlabel="Optimizer updates",ylabel="Validation accuracy (%)",ylim=(0,102),
               title="384 training images; 128 validation images")
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,bbox_to_anchor=(.5,-.14),fontsize=10)
    fig.tight_layout()
    save(fig,"patch-training.png")

    probe=models["with_position"]["probe"]
    fig=plt.figure(figsize=(10,8))
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.25])
    for ax,values,title in [(fig.add_subplot(gs[0,0]),probe["values"],"Original: top left > bottom right"),
                            (fig.add_subplot(gs[0,1]),probe["swapped_values"],"Swap the contents: label changes to 0")]:
        arr=np.asarray(values).reshape(2,2)
        heat(ax,arr,title,["left","right"],["top","bottom"],-1,1,cmap="coolwarm",fmt=".1f")
    ax=fig.add_subplot(gs[1,:])
    fields=["original_probability","swapped_probability",
            "row_reordered_with_carried_position_probability","row_reordered_with_fixed_position_probability"]
    x=np.arange(4)
    for name,shift,color in [("without_position",-.18,colors[1]),("with_position",.18,colors[0])]:
        values=[models[name]["probe"][key] for key in fields]
        bars=ax.bar(x+shift,values,width=.36,color=color,label=name.replace("_"," "))
        for bar,value in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.02,f"{value:.3f}",
                    ha="center",fontsize=9)
    ax.set_xticks(x,["original\nlabel 1","swap contents\nlabel 0","reorder rows + IDs\nlabel 1","reorder rows only\nlabel 0"])
    ax.set(ylabel="Predicted P(label=1)",ylim=(0,1.15))
    ax.legend(loc="lower center",ncol=2,bbox_to_anchor=(.5,-.35))
    fig.tight_layout()
    save(fig,"patch-position-probes.png")

    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for ax,name in zip(axs,["without_position","with_position"]):
        weights=np.asarray(models[name]["probe"]["original_attention"])[:,0,:]
        heat(ax,weights,name.replace("_"," ")+": CLS reads these keys",
             ["CLS","TL","TR","BL","BR"],["head 1","head 2"],0,1)
        ax.set(xlabel="Key / value position")
    fig.tight_layout()
    save(fig,"patch-cls-heads.png")

    conv=report["convolution"]
    fig=plt.figure(figsize=(12,7))
    gs=fig.add_gridspec(2,3,height_ratios=[1.2,1])
    for h,title in enumerate(["Left neighbor","Current position","Right neighbor"]):
        ax=fig.add_subplot(gs[0,h])
        heat(ax,conv["head_weights"][h],title,["pad","1","2","3","4","5","pad"],
             ["1","2","3","4","5"],0,1,fmt=".0f")
        ax.set(xlabel="Key position",ylabel="Query position")
    ax=fig.add_subplot(gs[1,:])
    x=np.arange(1,6)
    ax.plot(x,conv["signal"],"o-",label="Input [1,3,2,4,0]",color=colors[0])
    ax.plot(x,conv["merged_output"],"s-",label="Three heads + ["+",".join(f"{v:g}" for v in conv["output_projection"])+"]",color=colors[1])
    for xx,y in zip(x,conv["merged_output"]):ax.annotate(f"{y:g}",(xx,y),xytext=(4,6),textcoords="offset points")
    ax.set(xlabel="Position",ylabel="Value",xticks=x)
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.25))
    fig.tight_layout()
    save(fig,"convolution-heads.png")

    graph=report["graph"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.5))
    heat(axs[0],graph["weights"],"One layer: A",["1","2","3"],["1","2","3"],0,.5)
    heat(axs[1],graph["two_hop_weights"],"Two layers: A @ A",["1","2","3"],["1","2","3"],0,.5)
    for ax in axs[:2]:ax.set(xlabel="Source node",ylabel="Readout node")
    bars=axs[2].bar(["1 layer\nv3=9","1 layer\nv3=99","2 layers\nv3=9","2 layers\nv3=99"],
                   [graph["layer1"][0][0],graph["changed_layer1"][0][0],
                    graph["layer2"][0][0],graph["changed_layer2"][0][0]],
                   color=[colors[0],colors[0],colors[1],colors[1]])
    for b in bars:axs[2].text(b.get_x()+b.get_width()/2,b.get_height()+.35,f"{b.get_height():g}",ha="center",fontsize=10)
    axs[2].set(ylabel="Node 1 output",ylim=(0,max(20,max(b.get_height() for b in bars)*1.1)),title="Node 3 changes by +90")
    fig.tight_layout()
    save(fig,"graph-paths.png")

    gm=report["graph_training"]["models"]
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    for (name,model),color in zip(gm.items(),[colors[1],colors[0],colors[2]]):
        trace=model["trace"];x=[v["update"] for v in trace]
        label=name.replace("_"," ")
        axs[0].semilogy(x,[max(v["train_MSE"],1e-32) for v in trace],label=label,color=color)
        axs[1].plot(x,[v["weight"] for v in trace],label=label,color=color)
    axs[0].set(xlabel="SGD updates",ylabel="Training MSE",title="Read the signal at node 3 from node 1")
    axs[1].set(xlabel="SGD updates",ylabel="Scalar readout weight",title="Same one-parameter readout and update budget")
    handles,labels=axs[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.08),ncol=3,fontsize=9)
    fig.tight_layout()
    save(fig,"graph-training.png")
    return paths

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--plots-only",action="store_true")
    args=parser.parse_args()
    if args.plots_only:
        report=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
        with np.load(OUT/"data.npz") as f: data={k:f[k] for k in f.files}
        paths=plot_examples(report,data)
        report["figures"]=paths
        (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"replotted":len(paths)}),flush=True)
        return
    started=time.perf_counter()
    report,data=numerical_examples()
    image_report,image_data=image_training()
    data.update(image_data)
    report["image_training"]=image_report
    report["graph_training"]=graph_training(np.asarray(report["graph"]["weights"]))
    report["runtime"]={"python":platform.python_version(),"numpy":np.__version__,
                       "torch":torch.__version__,"device":"cpu","dtype":"float64","threads":2,
                       "training_and_examples_seconds":time.perf_counter()-started}
    report=jsonable(report)
    np.savez(OUT/"data.npz",**data)
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report["figures"]=plot_examples(report,data)
    report["runtime"]["total_seconds_with_plots"]=time.perf_counter()-started
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"results.json"),"figures":len(report["figures"]),
                      "seconds":report["runtime"]["total_seconds_with_plots"]}),flush=True)

if __name__=="__main__":
    main()
