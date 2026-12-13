"""Speaker verification: real VoxCeleb features, new speakers, and reproducible scores.

Run the accompanying notebook from the project root. The public 2023 HW4 feature
archive supplies Mel tensors. Training speakers, threshold-calibration speakers,
and evaluation speakers are disjoint. All training here uses the CPU.
"""
from pathlib import Path
import copy, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/speaker-verification-2020"
FIG = ROOT / "assets/diagrams/speaker-verification-2020"
DATA = ROOT / "sources/data/root-ml2023-hw4/Dataset"
SEED = 20261114
CONFIG = dict(train_speakers=120, calibration_speakers=40, test_speakers=40,
              train_utterances=24, enrollment_reserve=5, queries=8,
              cached_frames=256, training_frames=128, width=48, embedding_dim=32,
              batch_speakers=8, utterances_per_speaker=4,
              shared_ce_steps=800, branch_steps=400, shared_lr=0.001,
              branch_lr=0.0005, threads=4)

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return x.relative_to(ROOT).as_posix()
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(plain(data), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

def prepare_data(config=None, data_dir=DATA):
    c = dict(CONFIG if config is None else config)
    meta = json.loads((Path(data_dir) / "metadata.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED + 1)
    speakers = np.array(sorted(meta["speakers"]))
    speakers = speakers[rng.permutation(len(speakers))].tolist()
    sizes = [c["train_speakers"], c["calibration_speakers"], c["test_speakers"]]
    records, split_indices, speaker_lists = [], {}, {}
    offset = 0
    for split, count in zip(["train", "calibration", "test"], sizes):
        chosen = speakers[offset:offset + count]; offset += count
        speaker_lists[split] = chosen
        split_indices[split] = []
        per = c["train_utterances"] if split == "train" else c["enrollment_reserve"] + c["queries"]
        for label, speaker in enumerate(chosen):
            candidates = sorted(meta["speakers"][speaker], key=lambda r: r["feature_path"])
            positions = rng.choice(len(candidates), size=per, replace=False)
            for slot, position in enumerate(positions):
                row = candidates[int(position)]
                i = len(records)
                records.append(dict(index=i, split=split, speaker=speaker,
                                    label=label, slot=slot, feature_path=row["feature_path"],
                                    metadata_frames=row["mel_len"]))
                split_indices[split].append(i)
    raw = torch.zeros(len(records), meta["n_mels"], c["cached_frames"])
    lengths = torch.empty(len(records), dtype=torch.long)
    for i, row in enumerate(records):
        mel = torch.load(Path(data_dir) / row["feature_path"], map_location="cpu", weights_only=True).float()
        n = min(len(mel), c["cached_frames"]); start = (len(mel) - n) // 2
        raw[i, :, :n] = mel[start:start + n].T
        lengths[i] = n
        row.update(original_frames=len(mel), crop_start=start, crop_end=start+n, cached_frames=n)
        if (i + 1) % 1000 == 0: print("loaded", i + 1, "utterances", flush=True)
    train = torch.tensor(split_indices["train"])
    mask = torch.arange(c["cached_frames"])[None] < lengths[train, None]
    values = raw[train].double()
    frame_count = int(mask.sum())
    mean = (values * mask[:, None]).sum((0, 2)) / frame_count
    var = ((values - mean[None, :, None]) ** 2 * mask[:, None]).sum((0, 2)) / frame_count
    std = var.sqrt()
    tensors = dict(raw=raw, lengths=lengths, mean=mean.float(), std=std.float(),
                   train_indices=train,
                   calibration_indices=torch.tensor(split_indices["calibration"]),
                   test_indices=torch.tensor(split_indices["test"]),
                   labels=torch.tensor([r["label"] for r in records]))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, OUT / "features.pt")
    manifest = dict(seed=SEED+1, data_dir=Path(data_dir).relative_to(ROOT).as_posix(),
                    source="2023 HW4 VoxCeleb2-derived 40-bin Mel features",
                    source_metadata_speakers=len(meta["speakers"]),
                    source_metadata_utterances=sum(len(v) for v in meta["speakers"].values()),
                    config=c, speakers=speaker_lists, split_indices=split_indices,
                    records=records, training_normalization_frames=frame_count,
                    mean=mean, std=std,
                    protocol="Split by speaker first; reserve five enrollment utterances, then eight separate queries per calibration/test speaker. Main K=3 uses the first three reserved utterances.",
                    session_information="The provided metadata has speaker IDs and scrambled feature filenames; original recording/session IDs are not provided.",
                    training_input="Central 256-frame cache; random 128-frame crop at each update. Short inputs retain their valid length.",
                    evaluation_input="The same fixed central cache for every method; no crop search.")
    save("dataset.json", manifest)
    save("config.json", c)
    return tensors, plain(manifest)

def load_data():
    t = torch.load(OUT / "features.pt", map_location="cpu", weights_only=True)
    m = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    return t, m

def normalized_features(data):
    x = (data["raw"] - data["mean"][None, :, None]) / data["std"][None, :, None]
    mask = torch.arange(x.shape[-1])[None] < data["lengths"][:, None]
    return x * mask[:, None]

class TinyXVector(nn.Module):
    """Three shared TDNN layers (context 15); statistics pooling; affine embedding."""
    def __init__(self, n_speakers=120, width=48, embedding_dim=32, n_mels=40):
        super().__init__()
        self.config = dict(n_speakers=n_speakers, width=width,
                           embedding_dim=embedding_dim, n_mels=n_mels)
        self.frames = nn.ModuleList([
            nn.Conv1d(n_mels, width, 5, padding=2),
            nn.Conv1d(width, width, 3, dilation=2, padding=2),
            nn.Conv1d(width, width, 3, dilation=3, padding=3)])
        self.segment6 = nn.Linear(2 * width, embedding_dim)
        self.segment7 = nn.Linear(embedding_dim, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, n_speakers)

    def embedding(self, x, lengths, return_stats=False):
        mask = (torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None])[:, None]
        h = x * mask
        for layer in self.frames:
            h = F.relu(layer(h)) * mask
        n = lengths[:, None].to(h.dtype)
        mean = h.sum(-1) / n
        var = ((h - mean[:, :, None]) ** 2 * mask).sum(-1) / n
        std = torch.sqrt(var + 1e-5)
        stats = torch.cat([mean, std], dim=1)
        raw = self.segment6(stats)
        return (raw, stats) if return_stats else raw

    def forward(self, x, lengths):
        raw = self.embedding(x, lengths)
        logits = self.classifier(F.relu(self.segment7(F.relu(raw))))
        return logits, F.normalize(raw, dim=-1)

    def embedding_parameters(self):
        return [*self.frames.parameters(), *self.segment6.parameters()]

def ge2e_scores(e, weight, bias):
    """e has shape [speakers, utterances, dimension]; same-speaker centroid excludes query."""
    n, m, _ = e.shape
    e = F.normalize(e, dim=-1)
    centroids = e.mean(dim=1)
    all_cosines = torch.einsum("jmd,kd->jmk", e, F.normalize(centroids, dim=-1))
    excluded = (e.sum(dim=1, keepdim=True) - e) / (m - 1)
    own = (e * F.normalize(excluded, dim=-1)).sum(dim=-1)
    diagonal = F.one_hot(torch.arange(n, device=e.device), n).to(e.dtype)[:, None, :]
    cosines = all_cosines * (1 - diagonal) + own[:, :, None] * diagonal
    return weight * cosines + bias, cosines, centroids, excluded

def ge2e_loss(e, weight, bias):
    scores, _, _, _ = ge2e_scores(e, weight, bias)
    n, m, _ = scores.shape
    labels = torch.arange(n, device=e.device)[:, None].expand(n, m).reshape(-1)
    return F.cross_entropy(scores.reshape(-1, n), labels)

def grouped_batch(data, manifest, x, rng, config):
    n, m = config["batch_speakers"], config["utterances_per_speaker"]
    speakers = rng.choice(config["train_speakers"], n, replace=False)
    per = config["train_utterances"]
    indices = np.array([int(s)*per + int(j)
                        for s in speakers for j in rng.choice(per, m, replace=False)])
    ids = torch.tensor(indices)
    length = data["lengths"][ids]
    width = config["training_frames"]
    starts = torch.tensor([rng.integers(0, max(1, int(v)-width+1)) for v in length])
    positions = starts[:, None] + torch.arange(width)[None]
    positions = positions.clamp_max(x.shape[-1]-1)
    batch = x[ids].gather(2, positions[:, None].expand(-1, x.shape[1], -1))
    valid = length.clamp_max(width)
    batch *= (torch.arange(width)[None] < valid[:, None])[:, None]
    labels = data["labels"][ids]
    return batch, valid, labels, indices

def checkpoint(name, model, extra=None):
    record = dict(model=model.state_dict(), model_config=model.config)
    if extra: record.update(extra)
    torch.save(record, OUT / name)

def restore(name):
    saved = torch.load(OUT / name, map_location="cpu", weights_only=True)
    model = TinyXVector(**saved["model_config"])
    model.load_state_dict(saved["model"])
    return model.eval(), saved

def train_models(data, manifest, config=None):
    c = dict(manifest["config"] if config is None else config)
    torch.set_num_threads(c["threads"]); torch.manual_seed(SEED+2)
    model = TinyXVector(c["train_speakers"], c["width"], c["embedding_dim"], data["raw"].shape[1])
    x = normalized_features(data); trace = []; started = time.monotonic()
    checkpoint("initial-model.pt", model)
    def phase(net, mode, steps, seed, lr, offset):
        rng = np.random.default_rng(seed)
        raw_w = nn.Parameter(torch.tensor(math.log(math.expm1(10.0))))
        bias = nn.Parameter(torch.tensor(-5.0))
        params = list(net.parameters()) if mode == "ce" else net.embedding_parameters()+[raw_w,bias]
        opt = torch.optim.Adam(params, lr=lr)
        losses = []; accuracies = []
        for step in range(1, steps+1):
            batch, lengths, labels, _ = grouped_batch(data, manifest, x, rng, c)
            net.train(); opt.zero_grad(set_to_none=True)
            if mode == "ce":
                logits, _ = net(batch, lengths)
                loss = F.cross_entropy(logits, labels)
                acc = float((logits.argmax(-1) == labels).float().mean())
            else:
                raw = net.embedding(batch, lengths)
                e = F.normalize(raw, dim=-1).reshape(c["batch_speakers"],c["utterances_per_speaker"],-1)
                weight = F.softplus(raw_w)
                loss = ge2e_loss(e, weight, bias)
                scores, _, _, _ = ge2e_scores(e, weight, bias)
                acc = float((scores.argmax(-1) == torch.arange(c["batch_speakers"])[:, None]).float().mean())
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            losses.append(float(loss.detach())); accuracies.append(acc)
            if step % 100 == 0 or step == steps:
                row = dict(phase=mode, local_step=step, total_step=offset+step,
                           mean_training_loss=float(np.mean(losses[-100:])),
                           mean_training_accuracy=float(np.mean(accuracies[-100:])),
                           elapsed_seconds=time.monotonic()-started)
                if mode == "ge2e": row.update(weight=float(F.softplus(raw_w).detach()), bias=float(bias.detach()))
                trace.append(row); print("TRAIN",json.dumps(row),flush=True)
        return dict(weight=float(F.softplus(raw_w).detach()), bias=float(bias.detach()))
    phase(model, "ce", c["shared_ce_steps"], SEED+3, c["shared_lr"], 0)
    checkpoint("shared-ce-model.pt", model, dict(steps=c["shared_ce_steps"]))
    ce = copy.deepcopy(model)
    ge = copy.deepcopy(model)
    # Both branches see exactly the same grouped examples and crop starts.
    phase(ce, "ce", c["branch_steps"], SEED+4, c["branch_lr"], c["shared_ce_steps"])
    ge_scale = phase(ge, "ge2e", c["branch_steps"], SEED+4, c["branch_lr"], c["shared_ce_steps"])
    checkpoint("final-ce-model.pt", ce, dict(steps=c["shared_ce_steps"]+c["branch_steps"]))
    checkpoint("final-ge2e-model.pt", ge, dict(steps=c["shared_ce_steps"]+c["branch_steps"], **ge_scale))
    report = dict(config=c, parameter_count=sum(p.numel() for p in model.parameters()),
                  embedding_parameter_count=sum(p.numel() for p in model.embedding_parameters()),
                  original_xvector_comparison="Smaller three-TDNN variant, 40-bin provided features, 32-dimensional affine segment6; original paper has five frame layers, 24-bin features, 512-dimensional segment6 and PLDA.",
                  shared_optimizer="Adam", branch_optimizers="Both start fresh Adam at the same learning rate",
                  branch_data="Identical 8-speaker x 4-utterance batches and random crop starts",
                  monitoring="Training minibatches only; fixed update budgets; calibration/test inspected after training.",
                  loss_reduction="Mean per utterance; GE2E paper writes the summed loss.",
                  ge2e_scale=ge_scale, trace=trace, elapsed_seconds=time.monotonic()-started,
                  torch_version=torch.__version__)
    save("training.json", report)
    return report

@torch.no_grad()
def encode(model, x, lengths, batch_size=64):
    model.eval(); out=[]
    for start in range(0, len(x), batch_size):
        raw = model.embedding(x[start:start+batch_size], lengths[start:start+batch_size])
        out.append(F.normalize(raw, dim=-1))
    return torch.cat(out).numpy()

def score_trials(embeddings, manifest, split, enrollment_count=3):
    ids = manifest["split_indices"][split]
    per = manifest["config"]["enrollment_reserve"]+manifest["config"]["queries"]
    all_e = embeddings[ids].reshape(len(manifest["speakers"][split]),per,-1)
    centers = all_e[:,:enrollment_count].mean(axis=1)
    centers /= np.linalg.norm(centers,axis=1,keepdims=True)
    query_slot = manifest["config"]["enrollment_reserve"]
    queries = all_e[:,query_slot:].reshape(-1,all_e.shape[-1])
    qlabels = np.repeat(np.arange(len(centers)),manifest["config"]["queries"])
    scores = queries @ centers.T
    target = qlabels[:,None] == np.arange(len(centers))[None]
    query_indices = np.asarray(ids).reshape(len(centers),per)[:,query_slot:].reshape(-1)
    return dict(scores=scores, target=target, query_indices=query_indices,
                query_labels=qlabels, centroids=centers)

def error_curve(scores, target):
    scores=np.asarray(scores,dtype=np.float64).reshape(-1);target=np.asarray(target,dtype=bool).reshape(-1)
    order=np.argsort(-scores,kind="stable");s=scores[order];y=target[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.r_[0,np.cumsum(y)[ends]]
    fp=np.r_[0,np.cumsum(~y)[ends]]
    thresholds=np.r_[np.nextafter(float(s[0]),np.inf),s[ends]]
    positives=int(target.sum());negatives=int((~target).sum())
    fn=positives-tp;tn=negatives-fp
    return dict(threshold=thresholds,tp=tp,fp=fp,fn=fn,tn=tn,
                fnr=fn/positives,fpr=fp/negatives,positives=positives,negatives=negatives)

def describe_eer(curve):
    fpr=np.asarray(curve["fpr"]);fnr=np.asarray(curve["fnr"]);diff=fnr-fpr
    right=int(np.flatnonzero(diff<=0)[0])
    if diff[right]==0: left=right;mix=0.0;eer=float(fpr[right])
    else:
        left=right-1;mix=float(diff[left]/(diff[left]-diff[right]))
        eer=float(fpr[left]+mix*(fpr[right]-fpr[left]))
    actual=min(range(len(fpr)),key=lambda i:(abs(float(diff[i])),float(fpr[i]+fnr[i]),-float(curve["threshold"][i])))
    return dict(eer=eer,interpolation_left=left,interpolation_right=right,mixing_weight=mix,
                selected_actual_index=actual,selected_actual_threshold=float(curve["threshold"][actual]),
                selected_actual_fpr=float(fpr[actual]),selected_actual_fnr=float(fnr[actual]),
                threshold_rule="accept score >= threshold; all tied scores move together",
                interpretation="EER interpolates adjacent error-rate points; the selected operating threshold is a real score boundary.")

def rates_at(scores,target,threshold):
    s=np.asarray(scores,dtype=np.float64);y=np.asarray(target,dtype=bool);accepted=s>=threshold
    tp=int((accepted&y).sum());fp=int((accepted&~y).sum());fn=int((~accepted&y).sum());tn=int((~accepted&~y).sum())
    return dict(threshold=float(threshold),tp=tp,fp=fp,fn=fn,tn=tn,
                fpr=fp/(fp+tn),fnr=fn/(fn+tp),balanced_error=0.5*(fp/(fp+tn)+fn/(fn+tp)))

def evaluate_models(data, manifest):
    x=normalized_features(data);mask=torch.arange(x.shape[-1])[None]<data["lengths"][:,None]
    mean=x.sum(-1)/data["lengths"][:,None]
    std=torch.sqrt(((x-mean[:,:,None])**2*mask[:,None]).sum(-1)/data["lengths"][:,None])
    embeddings={"mel_statistics":F.normalize(torch.cat([mean,std],1),dim=-1).numpy()}
    checkpoints={"initial":"initial-model.pt","shared_ce":"shared-ce-model.pt",
                 "final_ce":"final-ce-model.pt","final_ge2e":"final-ge2e-model.pt"}
    for key,name in checkpoints.items():
        model,_=restore(name);embeddings[key]=encode(model,x,data["lengths"])
    np.savez_compressed(OUT/"embeddings.npz",**embeddings)
    results={};all_curves={};trial_arrays={}
    for name,e in embeddings.items():
        results[name]={}
        for k in [1,3,5]:
            cal=score_trials(e,manifest,"calibration",k);test=score_trials(e,manifest,"test",k)
            cc=error_curve(cal["scores"],cal["target"]);tc=error_curve(test["scores"],test["target"])
            ce=describe_eer(cc);te=describe_eer(tc)
            threshold=ce["selected_actual_threshold"]
            valid=np.flatnonzero(cc["fpr"]<=0.01);strict=int(valid[-1])
            strict_threshold=float(cc["threshold"][strict])
            results[name][str(k)]=dict(calibration_eer=ce,test_eer=te,
                 calibration_operating=rates_at(cal["scores"],cal["target"],threshold),
                 test_at_calibration_threshold=rates_at(test["scores"],test["target"],threshold),
                 calibration_strict=rates_at(cal["scores"],cal["target"],strict_threshold),
                 test_at_calibration_strict=rates_at(test["scores"],test["target"],strict_threshold),
                 enrollment_count=k,queries_per_speaker=manifest["config"]["queries"],
                 test_score_min=float(test["scores"].min()),test_score_max=float(test["scores"].max()))
            if k==3:
                all_curves[name]={"calibration":cc,"test":tc}
                trial_arrays[name+"_test_scores"]=test["scores"]
                trial_arrays[name+"_calibration_scores"]=cal["scores"]
                trial_arrays[name+"_test_centroids"]=test["centroids"]
                with (OUT/(name+"-test-trials.csv")).open("w",newline="",encoding="utf-8") as f:
                    writer=csv.writer(f);writer.writerow(["query_index","query_file","actual_speaker","claimed_speaker","same_speaker","score","accept_at_calibration_threshold"])
                    for qi,index in enumerate(test["query_indices"]):
                        row=manifest["records"][int(index)]
                        for si,speaker in enumerate(manifest["speakers"]["test"]):
                            score=float(test["scores"][qi,si])
                            writer.writerow([int(index),row["feature_path"],row["speaker"],speaker,int(test["target"][qi,si]),repr(score),int(score>=threshold)])
        print("EVALUATION",name,json.dumps(plain(results[name]["3"])),flush=True)
    common=score_trials(embeddings["final_ge2e"],manifest,"test",3)
    trial_arrays.update(test_targets=common["target"],test_query_indices=common["query_indices"],
                        test_query_labels=common["query_labels"])
    np.savez_compressed(OUT/"trials.npz",**trial_arrays)
    save("evaluation.json",results);save("curves.json",all_curves)
    # Show the highest-scoring impostor and its true enrollment under the fixed calibration threshold.
    scores=common["scores"];negative=np.where(common["target"],-np.inf,scores)
    qi,claimed=np.unravel_index(np.argmax(negative),negative.shape)
    query_index=int(common["query_indices"][qi]);actual=int(common["query_labels"][qi])
    k=3;per=manifest["config"]["enrollment_reserve"]+manifest["config"]["queries"]
    idx=np.asarray(manifest["split_indices"]["test"]).reshape(-1,per)
    case=dict(selection="Highest-scoring impostor trial in the fixed test set",
              query_index=query_index,query=manifest["records"][query_index],
              claimed_speaker=manifest["speakers"]["test"][claimed],actual_speaker=manifest["speakers"]["test"][actual],
              impostor_score=float(scores[qi,claimed]),genuine_score=float(scores[qi,actual]),
              threshold=results["final_ge2e"]["3"]["test_at_calibration_threshold"]["threshold"],
              claimed_enrollment_indices=idx[claimed,:k],true_enrollment_indices=idx[actual,:k],
              individual_claimed_cosines=embeddings["final_ge2e"][idx[claimed,:k]]@embeddings["final_ge2e"][query_index],
              individual_true_cosines=embeddings["final_ge2e"][idx[actual,:k]]@embeddings["final_ge2e"][query_index])
    save("case-study.json",case)
    return plain(results),plain(case)
