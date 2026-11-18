"""Small, fresh PyTorch Transformer training on actual 2023 TED pairs."""
from __future__ import annotations
import argparse, copy, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sacrebleu.metrics import BLEU
from ml2023_hw05_mechanics import (PAD, EOS, BOS, UNK, OriginalCriterion, OriginalNoamOpt,
    position_table, make_positions, collate, save_json, default_settings, prepare_data, run_mechanics)

class TinyTransformer(nn.Module):
    def __init__(self, vocab, settings):
        super().__init__()
        d=settings["d_model"]; self.d=d; self.pad=PAD
        self.source_embedding=nn.Embedding(vocab,d,padding_idx=PAD)
        self.target_embedding=nn.Embedding(vocab,d,padding_idx=PAD)
        nn.init.normal_(self.source_embedding.weight,0,d**-.5)
        nn.init.normal_(self.target_embedding.weight,0,d**-.5)
        with torch.no_grad():
            self.source_embedding.weight[PAD].zero_();self.target_embedding.weight[PAD].zero_()
        self.register_buffer("positions",position_table(1026,d,PAD))
        self.embed_dropout=nn.Dropout(settings["dropout"])
        enc=nn.TransformerEncoderLayer(d,settings["heads"],settings["ffn_dim"],
            settings["dropout"],batch_first=True,norm_first=True)
        dec=nn.TransformerDecoderLayer(d,settings["heads"],settings["ffn_dim"],
            settings["dropout"],batch_first=True,norm_first=True)
        # Separate attention and activation dropout from residual dropout, as in the source configuration.
        enc.self_attn.dropout=0.0;enc.dropout.p=0.0
        dec.self_attn.dropout=0.0;dec.multihead_attn.dropout=0.0;dec.dropout.p=0.0
        self.encoder=nn.TransformerEncoder(enc,settings["layers"],norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.decoder=nn.TransformerDecoder(dec,settings["layers"],norm=nn.LayerNorm(d))
        self.output=nn.Linear(d,vocab,bias=False)
        self.output.weight=self.target_embedding.weight

    def embed(self,tokens,target=False):
        emb=self.target_embedding if target else self.source_embedding
        x=emb(tokens)*math.sqrt(self.d)+self.positions[make_positions(tokens,PAD)]
        x=self.embed_dropout(x)
        if not target: x=x.masked_fill(tokens.eq(PAD).unsqueeze(-1),0.0)
        return x

    def encode(self,src,padding=True):
        mask=src.eq(PAD) if padding else None
        return self.encoder(self.embed(src),src_key_padding_mask=mask)

    def decode(self,prev,memory,src,causal=True,padding=True):
        mask=torch.triu(torch.ones(prev.size(1),prev.size(1),dtype=torch.bool),diagonal=1) if causal else None
        x=self.decoder(self.embed(prev,True),memory,tgt_mask=mask,
            tgt_key_padding_mask=prev.eq(PAD),memory_key_padding_mask=src.eq(PAD) if padding else None)
        return self.output(x)

    def forward(self,src,prev,causal=True,padding=True):
        return self.decode(prev,self.encode(src,padding),src,causal,padding)

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def update_batches(count,settings):
    rng=np.random.default_rng(settings["seed"]+1)
    required=settings["updates"]*settings["micro_batch"]*settings["accum_steps"]
    values=[]
    while len(values)<required: values.extend(rng.permutation(count).tolist())
    width=settings["micro_batch"]*settings["accum_steps"]
    return [values[i:i+width] for i in range(0,required,width)]

@torch.no_grad()
def token_loss(model,rows,criterion,batch=16):
    model.eval();losses=[];tokens=0
    for offset in range(0,len(rows),batch):
        src,prev,target=collate(rows[offset:offset+batch])
        logits=model(src,prev)
        loss=criterion(F.log_softmax(logits,dim=-1),target)
        count=int(target.ne(PAD).sum())
        losses.append({"loss_sum":float(loss),"tokens":count});tokens+=count
    return {"loss":sum(r["loss_sum"] for r in losses)/tokens,"tokens":tokens,"batches":losses}

@torch.no_grad()
def generate(model,rows,sp,max_tokens=64,batch=16):
    model.eval(); records=[]
    for offset in range(0,len(rows),batch):
        chunk=rows[offset:offset+batch]
        src,_,_=collate(chunk);memory=model.encode(src)
        prev=torch.full((len(chunk),1),EOS,dtype=torch.long)
        done=torch.zeros(len(chunk),dtype=torch.bool)
        sequences=[[] for _ in chunk];ends=[None]*len(chunk)
        for step in range(max_tokens):
            logits=model.decode(prev,memory,src)[:,-1,:]
            logits[:,PAD]=-float("inf");logits[:,BOS]=-float("inf")
            token=logits.argmax(-1)
            for i,value in enumerate(token.tolist()):
                if not done[i]:
                    sequences[i].append(value)
                    if value==EOS: ends[i]="eos"
            done|=token.eq(EOS)
            token=torch.where(done,torch.full_like(token,EOS),token)
            prev=torch.cat([prev,token[:,None]],dim=1)
            if bool(done.all()): break
        for i,row in enumerate(chunk):
            ids=sequences[i]; text=sp.decode([v for v in ids if v!=EOS])
            records.append({"raw_id":row["raw_id"],"source":row["en"],"clean_reference":row["zh"],
                "reference":row["zh"],"tokenized_reference":row["normalized_reference"],"hypothesis":text,"generated_ids":ids,
                "generated_tokens":len(ids),"stop":ends[i] or "length_limit"})
    return records

def bleu_score(records):
    metric=BLEU(tokenize="zh",smooth_method="exp",effective_order=False)
    score=metric.corpus_score([r["hypothesis"] for r in records],[[r["reference"] for r in records]])
    return {"score":score.score,"counts":score.counts,"totals":score.totals,
        "precisions":score.precisions,"bp":score.bp,"sys_len":score.sys_len,"ref_len":score.ref_len,
        "signature":str(metric.get_signature())}

@torch.no_grad()
def diagnostics(model,rows,sp,output):
    model.eval()
    row=next(r for r in rows if len(r["tgt"])>=8)
    src,prev,_=collate([row]);prev=prev[:,:8]
    changed=prev.clone();changed[0,5]=(int(changed[0,5])+1)%model.output.out_features
    if changed[0,5] in (PAD,BOS,EOS): changed[0,5]=UNK+1
    original=model(src,prev);perturbed=model(src,changed)
    open_original=model(src,prev,causal=False);open_changed=model(src,changed,causal=False)
    padded=F.pad(src,(0,3),value=PAD)
    padded_logits=model(padded,prev)
    no_pad_original=model(src,prev,padding=False)
    no_pad_changed=model(padded,prev,padding=False)
    layer=model.decoder.layers[0]
    x=layer.norm1(model.embed(prev,True))
    causal=torch.triu(torch.ones(prev.size(1),prev.size(1),dtype=torch.bool),diagonal=1)
    _,weights=layer.self_attn(x,x,x,attn_mask=causal,key_padding_mask=prev.eq(PAD),
                            need_weights=True,average_attn_weights=False)
    result={"raw_id":row["raw_id"],"prefix_ids":prev[0].tolist(),
        "prefix_pieces":[sp.id_to_piece(int(i)) for i in prev[0]],
        "changed_position_zero_based":5,"replacement_token_id":int(changed[0,5]),
        "causal_earlier_max_abs_delta":float((original[:,:5]-perturbed[:,:5]).abs().max()),
        "unmasked_earlier_max_abs_delta":float((open_original[:,:5]-open_changed[:,:5]).abs().max()),
        "source_pad_masked_max_abs_delta":float((original-padded_logits).abs().max()),
        "source_pad_unmasked_max_abs_delta":float((no_pad_original-no_pad_changed).abs().max()),
        "attention_future_max":float(weights[0][:,causal].max()),
        "attention_row_sums":weights[0].sum(-1).tolist()}
    np.savez(Path(output)/"diagnostic-arrays.npz",attention=weights[0].numpy(),causal_mask=causal.numpy())
    save_json(Path(output)/"diagnostics.json",result)
    return result

def train_arm(name,initial_state,rows,sp,settings,output,batches):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    set_seed(settings["seed"]+2)
    model=TinyTransformer(sp.get_piece_size(),settings);model.load_state_dict(initial_state)
    # Identical dropout random stream for both arms.
    torch.manual_seed(settings["seed"]+3)
    criterion=OriginalCriterion(settings["smoothing"],ignore_index=PAD)
    adam=torch.optim.AdamW(model.parameters(),lr=settings["constant_rate"],betas=(.9,.98),
                          eps=1e-9,weight_decay=.0001)
    noam=OriginalNoamOpt(settings["d_model"],settings["factor"],settings["warmup"],adam)
    validation=[{"step":0,**token_loss(model,rows["valid"],criterion)}]
    trace=[];start=time.time()
    for step,indices in enumerate(batches,1):
        model.train();adam.zero_grad(set_to_none=True)
        total_tokens=0;total_loss=0.0;micro_counts=[]
        for micro in range(settings["accum_steps"]):
            ids=indices[micro*settings["micro_batch"]:(micro+1)*settings["micro_batch"]]
            src,prev,target=collate([rows["train"][i] for i in ids])
            logits=model(src,prev)
            loss=criterion(F.log_softmax(logits,dim=-1),target)
            loss.backward()
            n=int(target.ne(PAD).sum());total_tokens+=n;total_loss+=float(loss.detach());micro_counts.append(n)
        noam.multiply_grads(1/total_tokens)
        before=float(nn.utils.clip_grad_norm_(model.parameters(),settings["clip_norm"]))
        after=float(torch.sqrt(sum((p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None))))
        if name=="noam": noam.step()
        else: adam.step()
        trace.append({"step":step,"loss":total_loss/total_tokens,"target_tokens":total_tokens,
                      "micro_tokens":micro_counts,"preclip_norm":before,"postclip_norm":after,
                      "lr":float(adam.param_groups[0]["lr"])})
        if step%settings["validation_every"]==0 or step==settings["updates"]:
            val={"step":step,**token_loss(model,rows["valid"],criterion)};validation.append(val)
            print(json.dumps({"arm":name,"step":step,"train_loss":trace[-1]["loss"],
                              "valid_loss":val["loss"],"seconds":round(time.time()-start,1)}),flush=True)
    valid_predictions=generate(model,rows["valid"],sp,settings["max_generated_tokens"])
    train_probe=generate(model,rows["train"][:8],sp,settings["max_generated_tokens"])
    score=bleu_score(valid_predictions)
    diag=diagnostics(model,rows["valid"],sp,output)
    final_train=token_loss(model,rows["train"],criterion)
    result={"arm":name,"settings":settings,"parameter_count":sum(p.numel() for p in model.parameters()),
            "train_loss_final":final_train,"valid_loss_final":validation[-1],
            "bleu":score,"valid_predictions":valid_predictions,"train_probe_predictions":train_probe,
            "generation_stops":{key:sum(p["stop"]==key for p in valid_predictions) for key in ["eos","length_limit"]},
            "gradient_summary":{"clipped_updates":sum(t["preclip_norm"]>settings["clip_norm"] for t in trace),
                                "updates":len(trace),"max_preclip":max(t["preclip_norm"] for t in trace),
                                "first_two_clipped":[t for t in trace if t["preclip_norm"]>settings["clip_norm"]][:2]},
            "trace":trace,"validation":validation,"diagnostics":diag,"elapsed_seconds":time.time()-start,
            "evaluated_checkpoint":"final fixed update; no validation-selected checkpoint"}
    torch.save({"model":model.state_dict(),"optimizer":adam.state_dict(),"settings":settings,"update":settings["updates"]},output/"final.pt")
    save_json(output/"results.json",result)
    (output/"valid-predictions.txt").write_text("\n".join(p["hypothesis"] for p in valid_predictions)+"\n",encoding="utf-8")
    save_json(output/"valid-prediction-row-ids.json",[p["raw_id"] for p in valid_predictions])
    return result

def run_suite(output,settings=None):
    settings=dict(default_settings() if settings is None else settings)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    # Turn off eval-only Transformer fused paths so mask probes follow the same explicit path.
    torch.backends.mha.set_fastpath_enabled(False)
    run_mechanics(output,settings)
    rows,sp,data=prepare_data(output,settings)
    set_seed(settings["seed"])
    base=TinyTransformer(sp.get_piece_size(),settings)
    initial={k:v.detach().clone() for k,v in base.state_dict().items()}
    torch.save(initial,output/"initial.pt")
    batches=update_batches(len(rows["train"]),settings);save_json(output/"batch-indices.json",batches)
    results={}
    for name in ("constant","noam"):
        results[name]=train_arm(name,initial,rows,sp,settings,output/name,batches)
    compact={"settings":settings,"vocab_size":sp.get_piece_size(),
        "parameter_count":results["noam"]["parameter_count"],
        "source_split":"official seed-33 split; selection within each split",
        "data_counts":data["selected_counts"],"token_counts":data["split_token_counts"],
        "arms":{name:{k:r[k] for k in ["parameter_count","train_loss_final","valid_loss_final","bleu","generation_stops","gradient_summary","diagnostics","elapsed_seconds"]} for name,r in results.items()},
        "fresh_training":True,"data_path":str(output/"data.json")}
    save_json(output/"results.json",compact)
    print(json.dumps({"complete":str(output),"scores":{n:r["bleu"]["score"] for n,r in results.items()}},ensure_ascii=False),flush=True)
    return compact

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--variant",action="store_true")
    a=p.parse_args();s=default_settings()
    if a.variant:s["warmup"]=80
    run_suite(a.output,s)
