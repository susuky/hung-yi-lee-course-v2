"""BERT-family lab: real UD English text, MLM and replaced-token detection.

Run from the project root. Model settings are intentionally small and recorded.
The original treebank split is preserved; POS tags are read only by frozen probes.
"""
from pathlib import Path
from collections import Counter
import copy, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/bert-family-2020"
DATA_ROOT = ROOT / "sources/datasets/multibert2020-ud25/en"
SEED = 2020
PRETRAIN_STEPS = 1200
PROBE_STEPS = 400
BATCH = 24
VOCAB_SIZE = 1536
MAX_WORDS = 46
DIM = 32
GEN_DIM = 16
LAYERS = 2
MASK_RATE = .15
DISC_WEIGHT = 5.
PROBE_SENTENCES = 128
THREADS = 2
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
TAGS = ["ADJ","ADP","ADV","AUX","CCONJ","DET","INTJ","NOUN","NUM",
        "PART","PRON","PROPN","PUNCT","SCONJ","SYM","VERB","X"]

def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def read_ud(split):
    path = DATA_ROOT / ("en_ewt-ud-" + split + ".conllu")
    rows = []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        forms, tags, sent_id, text = [], [], "", ""
        for line in block.splitlines():
            if line.startswith("# sent_id = "):
                sent_id = line.split(" = ", 1)[1]
            elif line.startswith("# text = "):
                text = line.split(" = ", 1)[1]
            elif line and not line.startswith("#"):
                cols = line.split("\t")
                if cols[0].isdigit():
                    forms.append(cols[1].lower())
                    tags.append(cols[3])
        if 6 <= len(forms) <= MAX_WORDS:
            rows.append(dict(sent_id=sent_id, text=text, words=forms, tags=tags,
                             original_split=split))
    return rows

def make_data():
    rng = np.random.default_rng(SEED)
    selected = {}
    for split, n in [("train", 3072), ("dev", 256), ("test", 256)]:
        rows = read_ud(split)
        order = rng.permutation(len(rows))[:n]
        selected[split] = [rows[int(i)] for i in order]
    counts = Counter(w for row in selected["train"] for w in row["words"])
    vocabulary = SPECIAL + sorted(counts, key=lambda w: (-counts[w], w))[:VOCAB_SIZE-len(SPECIAL)]
    word2id = {w:i for i,w in enumerate(vocabulary)}
    tag2id = {w:i for i,w in enumerate(TAGS)}
    data, totals = {}, {}
    for split, rows in selected.items():
        ids = torch.zeros((len(rows), MAX_WORDS+2), dtype=torch.long)
        labels = torch.full_like(ids, -100)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        content = torch.zeros_like(ids, dtype=torch.bool)
        for i,row in enumerate(rows):
            n = len(row["words"])
            ids[i,:n+2] = torch.tensor([2]+[word2id.get(w,1) for w in row["words"]]+[3])
            labels[i,1:n+1] = torch.tensor([tag2id[t] for t in row["tags"]])
            valid[i,:n+2] = True
            content[i,1:n+1] = True
        data[split] = dict(ids=ids, labels=labels, valid=valid, content=content)
        totals[split] = dict(sentences=len(rows), words=int(content.sum()),
                            unknown=int(((ids==1)&content).sum()),
                            eligible_source_sentences=len(read_ud(split)))
    unigram = torch.zeros(len(vocabulary))
    for w,n in counts.items():
        unigram[word2id.get(w,1)] += n
    unigram /= unigram.sum()
    data["unigram"] = unigram
    data["vocabulary"] = vocabulary
    data["tags"] = TAGS
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(data, OUT/"data.pt")
    dump(OUT/"dataset.json", dict(source="UD English EWT r2.5",
        url="https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.5",
        root=DATA_ROOT.relative_to(ROOT).as_posix(), selection_seed=SEED,
        selection="Seeded sampling without replacement within each original split; 6–46 words.",
        vocabulary_rule="Training subset only; lowercase original integer-ID CoNLL-U FORM fields; frequency then lexical tie-break.",
        vocabulary=vocabulary, tags=TAGS, counts=totals, records=selected))
    return data

def corruption_plan(part, rng, unigram):
    ids, content = part["ids"], part["content"]
    chosen = torch.zeros_like(content)
    branches = torch.full_like(ids, -1)
    replacements = ids.clone()
    bert = ids.clone()
    for i in range(len(ids)):
        positions = torch.where(content[i])[0].numpy()
        k = max(1, math.ceil(MASK_RATE*len(positions)))
        pos = rng.choice(positions, size=k, replace=False)
        u = rng.random(k)
        branch = np.where(u<.8,0,np.where(u<.9,1,2))
        random_ids = rng.integers(len(SPECIAL), VOCAB_SIZE, size=k)
        chosen[i,pos] = True
        branches[i,pos] = torch.tensor(branch)
        replacements[i,pos] = torch.tensor(random_ids)
        bert[i,pos] = torch.tensor(np.where(branch==0,4,np.where(branch==1,random_ids,ids[i,pos].numpy())))
    generator_input = ids.masked_fill(chosen,4)
    fixed_ids = ids.clone()
    n = int(chosen.sum())
    prob = unigram.numpy().astype(float)
    prob /= prob.sum()
    samples = rng.choice(len(unigram), size=n, p=prob)
    fixed_ids[chosen] = torch.tensor(samples)
    return dict(chosen=chosen, branches=branches, random_ids=replacements,
                bert_input=bert, generator_input=generator_input,
                fixed_corrupt=fixed_ids, real=(fixed_ids==ids).float())

class Bank(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE):
        super().__init__()
        self.token = nn.Embedding(vocab,DIM)
        self.position = nn.Embedding(MAX_WORDS+2,DIM)
        nn.init.normal_(self.token.weight, std=.02)
        nn.init.normal_(self.position.weight, std=.02)
    def forward(self, ids):
        return self.token(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))[None]

class Block(nn.Module):
    def __init__(self, dim, heads=2):
        super().__init__()
        self.dim,self.heads=dim,heads
        self.qkv=nn.Linear(dim,3*dim)
        self.out=nn.Linear(dim,dim)
        self.ln1=nn.LayerNorm(dim,eps=1e-5)
        self.ff1=nn.Linear(dim,2*dim)
        self.ff2=nn.Linear(2*dim,dim)
        self.ln2=nn.LayerNorm(dim,eps=1e-5)
    def forward(self, x, valid, allowed=None):
        b,t,d=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        score=q@k.transpose(-1,-2)/math.sqrt(d//self.heads)
        mask=valid[:,None,None,:]
        if allowed is not None:
            mask=mask & allowed[None,None,:,:]
        att=score.masked_fill(~mask,float("-inf")).softmax(-1)
        z=(att@v).transpose(1,2).reshape(b,t,d)
        x=self.ln1(x+self.out(z))
        return self.ln2(x+self.ff2(F.gelu(self.ff1(x))))

class Encoder(nn.Module):
    def __init__(self, bank=None, dim=DIM, layers=LAYERS):
        super().__init__()
        self.bank=Bank() if bank is None else bank
        self.projection=nn.Identity() if dim==DIM else nn.Linear(DIM,dim)
        self.input_norm=nn.LayerNorm(dim,eps=1e-5)
        self.blocks=nn.ModuleList([Block(dim) for _ in range(layers)])
    def forward(self, ids, valid, allowed=None):
        x=self.input_norm(self.projection(self.bank(ids)))
        for block in self.blocks:x=block(x,valid,allowed)
        return x

class MLM(nn.Module):
    def __init__(self, encoder=None, dim=DIM):
        super().__init__()
        self.encoder=Encoder() if encoder is None else encoder
        self.transform=nn.Linear(dim,DIM)
        self.norm=nn.LayerNorm(DIM,eps=1e-5)
        self.bias=nn.Parameter(torch.zeros(VOCAB_SIZE))
    def forward(self, ids, valid):
        h=self.encoder(ids,valid)
        z=self.norm(F.gelu(self.transform(h)))
        return F.linear(z,self.encoder.bank.token.weight,self.bias)

class Electra(nn.Module):
    def __init__(self, encoder=None):
        super().__init__()
        self.discriminator=Encoder() if encoder is None else encoder
        self.generator=MLM(Encoder(self.discriminator.bank,GEN_DIM,1),GEN_DIM)
        self.head=nn.Linear(DIM,1)
    def discriminate(self, ids, valid):
        return self.head(self.discriminator(ids,valid)).squeeze(-1)

def count(model):
    return sum(p.numel() for p in model.parameters())

def setup_models():
    torch.manual_seed(SEED)
    base=Encoder()
    mlm=MLM(copy.deepcopy(base))
    electra=Electra(copy.deepcopy(base))
    return mlm,electra

def sample_generator(logits, chosen, original, rng):
    # The four structural symbols are excluded from candidate replacements.
    probs=logits[chosen].detach().clone()
    probs[:,[0,2,3,4]]=float("-inf")
    sampled=torch.multinomial(probs.softmax(-1),1,generator=rng).squeeze(-1)
    ids=original.clone()
    ids[chosen]=sampled
    return ids

@torch.no_grad()
def evaluate_mlm(model, part, plan, kind="bert_input", save_path=None):
    total,n,correct,known_n,known_correct=0.,0,0,0,0
    all_logits=[]
    for st in range(0,len(part["ids"]),64):
        sl=slice(st,st+64);chosen=plan["chosen"][sl]
        logits=model(plan[kind][sl],part["valid"][sl])
        target=part["ids"][sl][chosen]
        values=logits[chosen]
        total+=float(F.cross_entropy(values,target,reduction="sum"))
        pred=values.argmax(-1)
        n+=len(target);correct+=int((pred==target).sum())
        known=target!=1;known_n+=int(known.sum());known_correct+=int(((pred==target)&known).sum())
        all_logits.append(values.cpu())
    if save_path is not None:
        torch.save(dict(logits=torch.cat(all_logits),chosen=plan["chosen"],target=part["ids"][plan["chosen"]]),save_path)
    return dict(nll=total/n,correct=correct,count=n,accuracy=correct/n,
                known_correct=known_correct,known_count=known_n,known_accuracy=known_correct/known_n)

@torch.no_grad()
def evaluate_rtd(model, part, plan, save_path=None):
    logits=[]
    for st in range(0,len(part["ids"]),64):
        sl=slice(st,st+64)
        logits.append(model.discriminate(plan["fixed_corrupt"][sl],part["valid"][sl]))
    values=torch.cat(logits);mask=part["content"];truth=plan["real"].bool()
    pred=values>=0
    correct=int((pred[mask]==truth[mask]).sum());n=int(mask.sum())
    tp=int(((~pred)&(~truth)&mask).sum())
    fp=int(((~pred)&truth&mask).sum())
    fn=int((pred&(~truth)&mask).sum())
    tn=int((pred&truth&mask).sum())
    changed=tp+fn;original=tn+fp
    if save_path is not None:torch.save(dict(logits=values,real=truth,content=mask),save_path)
    return dict(bce=float(F.binary_cross_entropy_with_logits(values[mask],truth[mask].float())),
                count=n,correct=correct,accuracy=correct/n,changed=changed,original=original,
                all_original_accuracy=original/n,tp_changed=tp,fp_changed=fp,fn_changed=fn,tn_original=tn,
                changed_recall=tp/changed if changed else 0,
                changed_precision=tp/(tp+fp) if tp+fp else 0,
                balanced_accuracy=.5*(tp/changed+tn/original))

def save_config(mlm,electra):
    config=dict(seed=SEED,pretrain_steps=PRETRAIN_STEPS,probe_steps=PROBE_STEPS,
        batch_size=BATCH,vocabulary_size=VOCAB_SIZE,max_words=MAX_WORDS,embedding_dim=DIM,
        discriminator_dim=DIM,discriminator_layers=LAYERS,generator_dim=GEN_DIM,generator_layers=1,
        heads=2,ffn_multiplier=2,mask_rate=MASK_RATE,mask_count="ceil(rate*n), at least one",
        rtd_label="1 if sampled token equals original token, otherwise 0",
        discriminator_loss_positions="all content tokens; CLS/SEP/PAD excluded",
        generator_input="selected tokens all MASK",mlm_input="80% MASK, 10% random content ID, 10% unchanged",
        generator_sample_excludes=[0,2,3,4],generator_sample="multinomial, detached IDs; UNK is eligible",
        discriminator_weight=DISC_WEIGHT,reductions="generator CE mean over chosen tokens + 5*BCE mean over content tokens",
        optimizer=dict(name="AdamW",lr=.001,weight_decay=.01,betas=[.9,.999],eps=1e-8),
        norm_eps=1e-5,dropout=0,threads=THREADS,
        dev_rtd="Fixed replacements from the training unigram; exact same corrupted input at every checkpoint.",
        test_schedule="Initial and fixed final update only; no test-based model selection.",
        shared_parameters="Generator and discriminator share token and position embedding banks only.",
        parameter_counts=dict(mlm=count(mlm),mlm_encoder=count(mlm.encoder),electra_joint=count(electra),
            discriminator_encoder=count(electra.discriminator),discriminator_with_head=count(electra.discriminator)+count(electra.head),
            generator=count(electra.generator),shared_embedding_bank=count(electra.discriminator.bank)),
        dataset=dict(train_sentences=3072,dev_sentences=256,test_sentences=256),
        pos_probe=dict(train_sentences=PROBE_SENTENCES,update_count=PROBE_STEPS,head="32->17 linear",lr=.01,
                       normalize="train probe feature mean/std, population std, clamp minimum 0.1"))
    dump(OUT/"config.json",config)
    return config

def run_pretraining(data=None):
    torch.set_num_threads(THREADS)
    OUT.mkdir(parents=True,exist_ok=True)
    if data is None:data=make_data()
    mlm,electra=setup_models()
    config=save_config(mlm,electra)
    torch.save(mlm.state_dict(),OUT/"initial-mlm.pt")
    torch.save(electra.state_dict(),OUT/"initial-electra.pt")
    plans={}
    for j,split in enumerate(["train","dev","test"]):
        plans[split]=corruption_plan(data[split],np.random.default_rng(SEED+100+j),data["unigram"])
    torch.save(plans,OUT/"fixed-plans.pt")
    initial=dict(mlm=evaluate_mlm(mlm,data["test"],plans["test"],save_path=OUT/"initial-test-mlm.pt"),
                 rtd=evaluate_rtd(electra,data["test"],plans["test"],save_path=OUT/"initial-test-rtd.pt"))
    history=[]
    opt_m=torch.optim.AdamW(mlm.parameters(),lr=.001,weight_decay=.01)
    opt_e=torch.optim.AdamW(electra.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(SEED+200)
    sample_rng=torch.Generator().manual_seed(SEED+300)
    train=data["train"];start=time.perf_counter()
    batch_indices=[];traces=[]
    for step in range(PRETRAIN_STEPS+1):
        if step%100==0 or step==PRETRAIN_STEPS:
            row=dict(step=step,mlm=evaluate_mlm(mlm,data["dev"],plans["dev"]),
                     generator=evaluate_mlm(electra.generator,data["dev"],plans["dev"],"generator_input"),
                     rtd=evaluate_rtd(electra,data["dev"],plans["dev"]),
                     elapsed_seconds=time.perf_counter()-start)
            history.append(row);dump(OUT/"training-history.json",history)
            print(json.dumps(dict(stage="pretraining",step=step,mlm_nll=row["mlm"]["nll"],
                                 generator_nll=row["generator"]["nll"],rtd_balanced=row["rtd"]["balanced_accuracy"])),flush=True)
        if step==PRETRAIN_STEPS:break
        idx=rng.integers(len(train["ids"]),size=BATCH);batch_indices.append(idx.tolist())
        part={k:v[idx] for k,v in train.items()}
        plan=corruption_plan(part,rng,data["unigram"])
        chosen=plan["chosen"];target=part["ids"][chosen]
        mlm.train();opt_m.zero_grad()
        mlogits=mlm(plan["bert_input"],part["valid"])
        loss_m=F.cross_entropy(mlogits[chosen],target)
        loss_m.backward();torch.nn.utils.clip_grad_norm_(mlm.parameters(),1.);opt_m.step()
        electra.train();opt_e.zero_grad()
        glogits=electra.generator(plan["generator_input"],part["valid"])
        loss_g=F.cross_entropy(glogits[chosen],target)
        corrupt=sample_generator(glogits,chosen,part["ids"],sample_rng)
        real=(corrupt==part["ids"]).float()
        dlogits=electra.discriminate(corrupt,part["valid"])
        loss_d=F.binary_cross_entropy_with_logits(dlogits[part["content"]],real[part["content"]])
        loss=loss_g+DISC_WEIGHT*loss_d
        loss.backward();torch.nn.utils.clip_grad_norm_(electra.parameters(),1.);opt_e.step()
        if step in [0,99,299,599,PRETRAIN_STEPS-1]:
            traces.append(dict(update=step+1,indices=idx.tolist(),ids=part["ids"].tolist(),
                chosen=chosen.tolist(),bert_input=plan["bert_input"].tolist(),generator_input=plan["generator_input"].tolist(),
                sampled_ids=corrupt.tolist(),real=real.tolist(),loss_m=float(loss_m.detach()),
                loss_g=float(loss_g.detach()),loss_d=float(loss_d.detach())))
        mlm.eval();electra.eval()
    torch.save(mlm.state_dict(),OUT/"final-mlm.pt")
    torch.save(electra.state_dict(),OUT/"final-electra.pt")
    dump(OUT/"batch-indices.json",batch_indices);dump(OUT/"training-traces.json",traces)
    final=dict(mlm=evaluate_mlm(mlm,data["test"],plans["test"],save_path=OUT/"final-test-mlm.pt"),
               generator=evaluate_mlm(electra.generator,data["test"],plans["test"],"generator_input",OUT/"final-test-generator.pt"),
               rtd=evaluate_rtd(electra,data["test"],plans["test"],save_path=OUT/"final-test-rtd.pt"))
    with torch.no_grad():
        g=evaluate_generator_samples(electra,data["test"],plans["test"])
    summary=dict(config=config,initial_test=initial,final_test=final,final_generator_corruption=g,
                 elapsed_seconds=time.perf_counter()-start,steps_completed=PRETRAIN_STEPS)
    dump(OUT/"pretraining.json",summary)
    return summary

@torch.no_grad()
def evaluate_generator_samples(electra,part,plan):
    logits=torch.cat([electra.generator(plan["generator_input"][i:i+64],part["valid"][i:i+64])
                      for i in range(0,len(part["ids"]),64)])
    corrupted=sample_generator(logits,plan["chosen"],part["ids"],torch.Generator().manual_seed(SEED+400))
    own=dict(fixed_corrupt=corrupted,real=(corrupted==part["ids"]).float())
    torch.save(dict(**own,chosen=plan["chosen"],original=part["ids"]),OUT/"final-generator-corruption.pt")
    out=evaluate_rtd(electra,part,own,OUT/"final-generator-rtd.pt")
    out.update(selected=int(plan["chosen"].sum()),sampled_original=int(((corrupted==part["ids"])&plan["chosen"]).sum()))
    return out

def restore():
    mlm,electra=setup_models()
    mlm.load_state_dict(torch.load(OUT/"final-mlm.pt",weights_only=True))
    electra.load_state_dict(torch.load(OUT/"final-electra.pt",weights_only=True))
    mlm.eval();electra.eval()
    return mlm,electra

@torch.no_grad()
def encode_all(encoder,part):
    return torch.cat([encoder(part["ids"][i:i+64],part["valid"][i:i+64])
                      for i in range(0,len(part["ids"]),64)])

def run_probes(data=None):
    torch.set_num_threads(THREADS)
    if data is None:data=torch.load(OUT/"data.pt",weights_only=False)
    final_m,final_e=restore();initial_m,_=setup_models()
    initial_m.load_state_dict(torch.load(OUT/"initial-mlm.pt",weights_only=True))
    encoders={"initial":initial_m.encoder,"mlm":final_m.encoder,"rtd":final_e.discriminator}
    reports={}
    meta=json.loads((OUT/"dataset.json").read_text(encoding="utf-8"))
    for route,encoder in encoders.items():
        encoder.eval();feat={s:encode_all(encoder,data[s]) for s in ["train","dev","test"]}
        torch.save(feat,OUT/("features-"+route+".pt"))
        mask=data["train"]["content"][:PROBE_SENTENCES]
        raw=feat["train"][:PROBE_SENTENCES][mask]
        labels=data["train"]["labels"][:PROBE_SENTENCES][mask]
        mean=raw.mean(0);scale=raw.std(0,unbiased=False).clamp_min(.1)
        x=(raw-mean)/scale
        torch.manual_seed(SEED+500)
        head=nn.Linear(DIM,len(TAGS));initial=copy.deepcopy(head.state_dict())
        optimizer=torch.optim.Adam(head.parameters(),lr=.01)
        trace=[]
        for step in range(PROBE_STEPS):
            optimizer.zero_grad();loss=F.cross_entropy(head(x),labels)
            loss.backward();optimizer.step()
            if (step+1)%100==0:trace.append(dict(step=step+1,loss=float(loss.detach())))
        torch.save(dict(state_dict=head.state_dict(),initial_state_dict=initial,mean=mean,scale=scale),OUT/("probe-"+route+".pt"))
        report=dict(train_sentences=PROBE_SENTENCES,train_words=len(labels),history=trace,parameters=count(head),scores={})
        for split in ["train","dev","test"]:
            mask=data[split]["content"]
            if split=="train":
                mask=mask.clone();mask[PROBE_SENTENCES:]=False
            raw=feat[split][mask];truth=data[split]["labels"][mask]
            with torch.no_grad():logits=head((raw-mean)/scale);pred=logits.argmax(-1)
            cm=torch.zeros((len(TAGS),len(TAGS)),dtype=torch.long)
            for a,b in zip(truth,pred):cm[a,b]+=1
            report["scores"][split]=dict(correct=int((truth==pred).sum()),count=len(truth),
                accuracy=float((truth==pred).float().mean()),confusion=cm.tolist(),
                nll=float(F.cross_entropy(logits,truth)))
            torch.save(dict(logits=logits,truth=truth,pred=pred,mask=mask),OUT/(route+"-"+split+"-probe-output.pt"))
            if split=="test":
                with (OUT/(route+"-test-predictions.csv")).open("w",newline="",encoding="utf-8") as f:
                    writer=csv.writer(f);writer.writerow(["sent_id","word_index","word","token_id","gold","prediction"])
                    cursor=0
                    for i,row in enumerate(meta["records"][split]):
                        for j,(word,tag) in enumerate(zip(row["words"],row["tags"]),1):
                            writer.writerow([row["sent_id"],j,word,int(data[split]["ids"][i,j]),tag,TAGS[int(pred[cursor])]])
                            cursor+=1
        reports[route]=report;print(json.dumps(dict(stage="probe",route=route,test=report["scores"]["test"]["accuracy"])),flush=True)
    dump(OUT/"probes.json",reports)
    return reports

def run():
    data=make_data()
    pretraining=run_pretraining(data)
    probes=run_probes(data)
    result=dict(pretraining=pretraining,probes=probes)
    dump(OUT/"results.json",result)
    return result

if __name__=="__main__":run()
