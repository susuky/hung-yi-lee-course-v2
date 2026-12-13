"""Inference controls for the fixed small chatbot.

PPLM follows cache perturbation, one expected-token look-ahead, KL and geometric
fusion. The attribute head here is trained on question+reply hidden averages.
All layer K/V components of each example share their layer gradient norm.
"""
from pathlib import Path
import csv, json, math
import numpy as np
import torch
from torch.nn import functional as F
import controllable_chatbot2020 as lab

ALPHAS = [0.0, 0.2, 1.0, 4.0]
ITERATIONS = 8
KL_SCALE = 0.1
GM_SCALE = 0.9
MAX_NEW = 10

def detach_cache(past):
    return [(k.detach(), v.detach()) for k, v in past]

def selected_prompts(data, arrays, split="test"):
    ids = [i for i,r in enumerate(data["records"][split])
           if r["adjective"] == lab.ADJECTIVES[r["style"]][0]]
    return [data["records"][split][i] for i in ids], arrays[split][ids, :lab.PREFIX_LEN]

@torch.no_grad()
def greedy(model, prefix):
    x = prefix.clone()
    _, _, past, _ = model(x[:, :-1])
    last = x[:, -1:]
    generated, all_logits = [], []
    ended = torch.zeros(len(x), dtype=torch.bool)
    for step in range(MAX_NEW):
        logits, _, past, _ = model(last, past=past)
        scores = logits[:, -1]
        nxt = scores.argmax(-1)
        nxt = torch.where(ended, lab.EOS, nxt)
        generated.append(nxt); all_logits.append(scores)
        ended |= nxt == lab.EOS
        x = torch.cat([x, nxt[:, None]], 1)
        last = nxt[:, None]
        if bool(ended.all()):
            break
    return torch.stack(generated, 1), torch.stack(all_logits, 1)

def cache_control(base, head, prefix, targets, alpha, mode="classifier", route="pplm"):
    base.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    x = prefix.clone()
    with torch.no_grad():
        past = detach_cache(base(x[:, :-1])[2])
    last = x[:, -1:]
    ended = torch.zeros(len(x), dtype=torch.bool)
    all_tokens, base_logits, pert_logits, mixed_logprobs, records = [], [], [], [], []
    first_cache = None
    bow = torch.zeros(len(x), len(lab.VOCAB))
    for i, y in enumerate(targets.tolist()):
        bow[i, [lab.V2I[w] for w in lab.ADJECTIVES[y]]] = 1
    for step in range(MAX_NEW):
        with torch.no_grad():
            unpert_logits, unpert_h, unpert_cache, _ = base(x)
            p0 = unpert_logits[:, -1].softmax(-1)
            prior_sum = unpert_h[:, :-1].sum(1)
            unpert_cache = detach_cache(unpert_cache)
        delta = [(torch.zeros_like(k), torch.zeros_like(v)) for k,v in past]
        first_grad = None
        iteration_rows = []
        for iteration in range(ITERATIONS if alpha else 0):
            leaves = [(dk.detach().requires_grad_(), dv.detach().requires_grad_()) for dk,dv in delta]
            pert_past = [(k+dk, v+dv) for (k,v),(dk,dv) in zip(past, leaves)]
            y, h, _, _ = base(last, past=pert_past)
            p = y[:, -1].softmax(-1)
            if mode == "classifier":
                # One differentiable expected-token look-ahead, as in the author's main PPLM code.
                expected = (p @ base.embedding.weight)[:, None]
                future_h = base(embeds=expected, past=unpert_cache)[1][:, 0]
                mean_h = (prior_sum + h[:, 0].detach() + future_h)/(x.shape[1]+1)
                attr_logits = head(mean_h)
                attr_loss = F.cross_entropy(attr_logits, targets, reduction="none")
                attr_probability = attr_logits.softmax(-1).gather(1, targets[:,None])[:,0]
            else:
                attr_probability = (p * bow).sum(-1)
                attr_loss = -torch.log(attr_probability.clamp_min(1e-12))
            kl = (p * (p.clamp_min(1e-12).log()-p0.clamp_min(1e-12).log())).sum(-1)
            loss_vec = attr_loss + KL_SCALE * kl
            active = (~ended).float()
            grads = torch.autograd.grad((loss_vec*active).sum(), [z for pair in leaves for z in pair])
            new_delta, norms = [], []
            for layer, (dk,dv) in enumerate(leaves):
                gk, gv = grads[2*layer], grads[2*layer+1]
                norm = (gk.square().flatten(1).sum(-1)+gv.square().flatten(1).sum(-1)).sqrt()
                scale = alpha/(norm+1e-12)
                new_delta.append(((dk-scale[:,None,None,None]*gk).detach(),
                                  (dv-scale[:,None,None,None]*gv).detach()))
                norms.append(norm)
            if step == 0 and iteration == 0:
                first_grad = [(grads[2*l][0:1].detach().clone(), grads[2*l+1][0:1].detach().clone())
                              for l in range(lab.LAYERS)]
            iteration_rows.append(dict(iteration=iteration+1, first_attr=float(attr_probability[0].detach()),
                                       first_kl=float(kl[0].detach()), first_total=float(loss_vec[0].detach()),
                                       first_layer_grad_norms=[float(n[0]) for n in norms]))
            delta = new_delta
        with torch.no_grad():
            pert_past = [(k+dk,v+dv) for (k,v),(dk,dv) in zip(past,delta)]
            y, _, new_cache, _ = base(last, past=pert_past)
            p = y[:, -1].softmax(-1)
            logmix = (GM_SCALE*p.clamp_min(1e-12).log() +
                      (1-GM_SCALE)*p0.clamp_min(1e-12).log()).log_softmax(-1)
            nxt = logmix.argmax(-1)
            nxt = torch.where(ended, lab.EOS, nxt)
            kl = (p*(p.clamp_min(1e-12).log()-p0.clamp_min(1e-12).log())).sum(-1)
        if step == 0:
            first_cache = dict(
                prefix=x[:1].clone(), target=targets[:1].clone(), alpha=alpha, mode=mode,
                original_past=[(k[:1].clone(),v[:1].clone()) for k,v in past],
                final_delta=[(k[:1].clone(),v[:1].clone()) for k,v in delta],
                first_gradient=first_grad, base_logits=unpert_logits[:1,-1].clone(),
                final_pert_logits=y[:1,-1].clone(), final_logmix=logmix[:1].clone(),
                iteration_rows=iteration_rows)
        records.append(dict(step=step, input_length=x.shape[1], first_token=lab.VOCAB[int(nxt[0])],
                            first_final_kl=float(kl[0]), active_count=int((~ended).sum()),
                            first_final_delta_norms=[float((k[0].square().sum()+v[0].square().sum()).sqrt()) for k,v in delta],
                            iterations=iteration_rows))
        all_tokens.append(nxt); base_logits.append(unpert_logits[:, -1].detach())
        pert_logits.append(y[:, -1].detach()); mixed_logprobs.append(logmix.detach())
        ended |= nxt == lab.EOS
        x = torch.cat([x,nxt[:,None]],1)
        last = nxt[:,None]
        past = detach_cache(new_cache)
        if bool(ended.all()):
            break
    tokens = torch.stack(all_tokens,1)
    np.savez_compressed(lab.OUT/(route+"-decoding.npz"), token_ids=tokens.numpy(),
                        base_logits=torch.stack(base_logits,1).numpy(),
                        pert_logits=torch.stack(pert_logits,1).numpy(),
                        mixed_logprobs=torch.stack(mixed_logprobs,1).numpy())
    torch.save(first_cache, lab.OUT/(route+"-cache-case.pt"))
    lab.write_json(route+"-trace.json",records)
    return tokens

def decoded_words(ids):
    out, stopped = [], False
    for i in ids:
        if i == lab.EOS:
            stopped = True
            break
        out.append(lab.VOCAB[int(i)])
    return out, stopped

@torch.no_grad()
def score_outputs(route, tokens, prompts, base, head):
    rows = []
    for ids, r in zip(tokens.tolist(), prompts):
        words, stopped = decoded_words(ids)
        item_words = [w for w in words if w in lab.ITEMS]
        place_words = [w for w in words if w in lab.PLACES]
        style_words = [w for w in words if w in sum(lab.ADJECTIVES.values(), [])]
        style = len(style_words)>0 and all(w in lab.ADJECTIVES[r["style"]] for w in style_words)
        content = item_words == [r["item"]] and place_words == [r["place"]]
        exact_form = len(words)==7 and words[:5]==["the",r["item"],"at",r["place"],"was"] and words[5] in sum(lab.ADJECTIVES.values(),[]) and words[6]=="."
        prefix = [lab.BOS,lab.NONE] + lab.encode(r["question"].split()) + [lab.ANS]
        ids_for_head = prefix + [lab.V2I[w] for w in words]
        x = torch.tensor([ids_for_head])
        logits = head(base(x)[1].mean(1))
        requested_prob = float(logits.softmax(-1)[0,r["style"]])
        rows.append(dict(route=route,id=r["id"],pair_id=r["pair_id"],question=r["question"],
                         item=r["item"],place=r["place"],requested_style=r["style"],
                         generated=" ".join(words),style_correct=bool(style),content_correct=bool(content),
                         exact_form=bool(exact_form),stopped_eos=bool(stopped),
                         joint_correct=bool(style and content and exact_form and stopped),
                         word_count=len(words),head_requested_probability=requested_prob,
                         head_requested_correct=int(logits.argmax(-1))==r["style"]))
    summary = dict(count=len(rows))
    for k in ["style_correct","content_correct","exact_form","stopped_eos","joint_correct","head_requested_correct"]:
        summary[k] = sum(r[k] for r in rows)
    summary["head_requested_probability_mean"] = float(np.mean([r["head_requested_probability"] for r in rows]))
    summary["distinct_sentences"] = len(set(r["generated"] for r in rows))
    return rows, summary

def run():
    lab.setup()
    data, arrays, _, _ = lab.load_data()
    base, conditional, head = lab.load_model("base"), lab.load_model("conditional"), lab.load_head()
    base.requires_grad_(False); conditional.requires_grad_(False)
    initial_state = {k:v.clone() for k,v in base.state_dict().items()}
    prompts, tagged = selected_prompts(data,arrays)
    prefix = tagged.clone(); prefix[:,1] = lab.NONE
    targets = torch.tensor([r["style"] for r in prompts])
    outputs, summaries, all_rows = {}, {}, []
    for name, model, x in [("base",base,prefix),("conditional",conditional,tagged)]:
        tok, logits = greedy(model,x); outputs[name] = tok
        np.savez_compressed(lab.OUT/(name+"-decoding.npz"),token_ids=tok.numpy(),logits=logits.numpy())
    fine = []
    fine_logits = []
    for style in [0,1]:
        model = lab.load_model("finetune-"+str(style)).requires_grad_(False)
        ids = torch.where(targets==style)[0]
        tok, logits = greedy(model,prefix[ids])
        fine.append((ids,tok)); fine_logits.append((ids,logits))
    length = max(t.shape[1] for _,t in fine)
    tok = torch.full((len(prompts),length),lab.EOS)
    for ids,t in fine:
        tok[ids,:t.shape[1]] = t
    outputs["finetune"] = tok
    np.savez_compressed(lab.OUT/"finetune-decoding.npz",token_ids=tok.numpy(),
                        **{f"style{s}_logits":z.numpy() for s,(_,z) in enumerate(fine_logits)})
    for alpha in ALPHAS:
        route = "pplm-"+str(alpha).replace(".","p")
        outputs[route] = cache_control(base,head,prefix,targets,alpha,route=route)
    outputs["bow-1p0"] = cache_control(base,head,prefix,targets,1.0,mode="bow",route="bow-1p0")
    for route,tokens in outputs.items():
        rows, summary = score_outputs(route,tokens,prompts,base,head)
        all_rows.extend(rows); summaries[route] = summary
        print(route,json.dumps(summary),flush=True)
    with (lab.OUT/"generated-responses.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    lab.write_json("generated-responses.json",all_rows)
    lab.write_json("generation-results.json",dict(
        routes=summaries,prompt_count=len(prompts),alphas=ALPHAS,iterations=ITERATIONS,
        kl_scale=KL_SCALE,gm_scale=GM_SCALE,horizon=1,max_new_tokens=MAX_NEW,
        attribute_head="question+response mean hidden features, EOS excluded",
        decoding="greedy; no top-k truncation; stop at first EOS",
        base_weights_max_change=max(float((base.state_dict()[k]-v).abs().max()) for k,v in initial_state.items()),
        zero_strength_same_tokens=bool(torch.equal(outputs["base"],outputs["pplm-0p0"]))))
    strong=[r for r in all_rows if r["route"]=="pplm-4p0"]
    failure=next((i for i,r in enumerate(strong) if r["style_correct"] and not r["joint_correct"]),0)
    case=[r for r in all_rows if r["id"]==prompts[failure]["id"]]
    lab.write_json("selected-case.json",dict(test_prompt_index=failure,selection="first strong-control style-correct but joint-incorrect; fallback index 0",rows=case))
    return summaries, all_rows

if __name__=="__main__":
    run()
