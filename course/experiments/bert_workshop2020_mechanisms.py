"""Small numerical mechanisms and the original report's sentence outputs."""
import json, re, sys, itertools, unicodedata, gc
import numpy as np
import torch
from torch.nn import functional as F
from transformers import BertForTokenClassification
import bert_workshop2020 as w
import bert_workshop2020_geometry as g
sys.path.insert(0,str(w.ROOT/'.qa/bert-workshop-deps'))
from opencc import OpenCC
def mechanisms():
    logits=torch.log(torch.tensor([1.,2.,3.],dtype=torch.float64)).requires_grad_()
    ce=F.cross_entropy(logits[None],torch.tensor([2]));ce.backward()
    h=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],dtype=torch.float64)
    B=torch.tensor([[1.,.5],[0.,1.]],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([[0.,1.,2.],[1.,0.,1.],[2.,1.,0.]],dtype=torch.float64)
    dist=((h@B)[:,None,:]-(h@B)[None,:,:]).square().sum(-1);loss=(dist-target).abs().mean();loss.backward()
    projection=dict(h=h.tolist(),B=B.detach().tolist(),predicted_distance=dist.detach().tolist(),target=target.tolist(),loss=float(loss),gradient=B.grad.tolist())
    depth=torch.tensor([0.,1.,1.],dtype=torch.float64);pred=torch.tensor([.4,.1,.6],dtype=torch.float64,requires_grad=True)
    i,j=torch.triu_indices(3,3,1);terms=F.relu(1-torch.sign(depth[i]-depth[j])*(pred[i]-pred[j]));rank=terms.mean();rank.backward()
    emit=np.array([[2.,5.,1.,0.],[1.,0.,4.,2.],[3.,1.,0.,2.],[0.,1.,5.,2.]])
    legal=[p for p in itertools.product(range(4),repeat=4) if w.legal_tags(p)]
    best=max(legal,key=lambda p:sum(emit[i,t] for i,t in enumerate(p)))
    v=w.viterbi(emit);assert v==list(best)
    x=np.array([[10.,1.],[10.,-1.],[10.,0.]])
    raw,centered=g.ratios(x)
    # The original demo uses [-1] on a (1,L) attention mask, zeroing its entire row.
    original_mask=torch.ones(1,6,dtype=torch.long);original_mask[-1]=0
    right_token_mask=torch.ones(1,6,dtype=torch.long);right_token_mask[0,-1]=0
    start=torch.tensor([0.,1.,3.,2.],dtype=torch.float64,requires_grad=True);end=torch.tensor([0.,4.,1.,2.],dtype=torch.float64,requires_grad=True)
    span_loss=(F.cross_entropy(start[None],torch.tensor([2]))+F.cross_entropy(end[None],torch.tensor([3])))/2;span_loss.backward()
    legal_spans=[(i,j,float(start[i]+end[j])) for i in range(1,4) for j in range(i,4)];chosen=max(legal_spans,key=lambda x:x[2])
    result=dict(cross_entropy=dict(logits=logits.detach().tolist(),probabilities=logits.detach().softmax(0).tolist(),target=2,loss=float(ce),gradient=logits.grad.tolist()),projection=projection,ranking=dict(gold=depth.tolist(),predicted=pred.detach().tolist(),terms=terms.detach().tolist(),loss=float(rank),gradient=pred.grad.tolist()),viterbi=dict(emissions=emit.tolist(),argmax=emit.argmax(1).tolist(),legal_sequences=len(legal),best=v,score=sum(emit[i,t] for i,t in enumerate(v))),mev=dict(vectors=x.tolist(),raw_energy_ratio=raw,centered_pca_ratio=centered),mask_indexing=dict(original=original_mask.tolist(),last_token_only=right_token_mask.tolist()),span=dict(start_logits=start.detach().tolist(),end_logits=end.detach().tolist(),loss=float(span_loss),start_gradient=start.grad.tolist(),end_gradient=end.grad.tolist(),independent_argmax=[int(start.argmax()),int(end.argmax())],best_legal=list(chosen)))
    return w.dump('mechanisms.json',result)
def report_sentences():
    s=(w.ROOT/'sources/text/dlhlp2020-hw4-1-report-template.txt').read_text(encoding='utf-8').split('Segment these sentences')[1].split('2. (2%)')[0]
    cws=[m.group(2).strip() for m in re.finditer(r'^\s*(\d+)\.\s+(.+)$',s,re.M)]
    s=(w.ROOT/'sources/code/bertworkshop2020-structural-probes/scripts/example.py').read_text(encoding='utf-8')
    import ast
    tree=ast.parse(s);probe=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='sentences' for y in x.targets))
    return cws,probe
def predict_units(model,tok,original):
    cc=OpenCC('t2s');units=list(original);simplified=[cc.convert(c) for c in units]
    # Per-character conversion keeps a direct mapping to the original written sentence.
    pieces=[(tok.tokenize(c) or ['[UNK]'])[0] for c in simplified]
    ids=tok.convert_tokens_to_ids(['[CLS]']+pieces+['[SEP]'])
    with torch.no_grad():
        e=model(input_ids=torch.tensor([ids]),attention_mask=torch.ones(1,len(ids),dtype=torch.long),token_type_ids=torch.zeros(1,len(ids),dtype=torch.long)).logits[0,1:-1].numpy()
    path=w.viterbi(e);spans=w.spans_from_tags(path);words=[''.join(units[a:b]) for a,b in spans]
    assert ''.join(words)==original
    return dict(original=original,model_characters=''.join(simplified),input_ids=ids,tags=[w.TAGS[x] for x in path],words=words,spans=spans,emissions=e.tolist())
def sentence_outputs():
    tok=w.tokenizer();m=BertForTokenClassification.from_pretrained(w.MODEL,num_labels=4,local_files_only=True,attn_implementation='eager');m.load_state_dict(torch.load(w.OUT/'cws-best.pt',weights_only=True));m.eval()
    cws_sent,probe_sent=report_sentences();cws=[]
    for i,s in enumerate(cws_sent):
        no_punct=''.join(c for c in s if not unicodedata.category(c).startswith('P'))
        cws.append(dict(number=i+1,with_punctuation=predict_units(m,tok,s),without_punctuation=predict_units(m,tok,no_punct)))
    segmented=[predict_units(m,tok,s) for s in probe_sent]
    del m;gc.collect()
    model=g.bert();weights=torch.load(w.OUT/'probe-weights.pt',weights_only=True);layer=w.load('probe-results.json')['selection']['distance_layer_by_dev_uuas_no_pu'];B=weights['distance-'+str(layer)]
    out=[];cc=OpenCC('t2s')
    for r in segmented:
        pieces=['[CLS]'];mapping=[]
        for word in r['words']:
            z=tok.wordpiece_tokenizer.tokenize(cc.convert(word));mapping.append(list(range(len(pieces),len(pieces)+len(z))));pieces+=z
        pieces+=['[SEP]'];ids=tok.convert_tokens_to_ids(pieces)
        with torch.no_grad():
            h=model(input_ids=torch.tensor([ids]),attention_mask=torch.ones(1,len(ids),dtype=torch.long),token_type_ids=torch.zeros(1,len(ids),dtype=torch.long),output_hidden_states=True).hidden_states[layer][0]
            mean=torch.stack([h[ix].mean(0) for ix in mapping]);d=g.probe_values(mean,B,'distance').numpy()
        out.append(dict(**r,probe_layer=layer,probe_input_ids=ids,distances=d.tolist(),edges=g.mst(d)))
    result=dict(cws=cws,probe=out,conversion='OpenCC 0.1.7 t2s, per original character; output boundaries map back to original Traditional Chinese',punctuation_removal='Unicode category starts P')
    w.dump('report-sentences.json',result)
    with (w.OUT/'segmented.csv').open('w',encoding='utf-8',newline='') as f:
        import csv
        writer=csv.writer(f)
        for r in cws:writer.writerow(r['with_punctuation']['words'])
    del model;gc.collect();return result
