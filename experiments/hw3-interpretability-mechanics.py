from pathlib import Path
import argparse, json, math
import torch
from transformers import LlamaConfig, LlamaForCausalLM
import transformers

def run():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg=LlamaConfig(vocab_size=13, hidden_size=8, intermediate_size=16,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=None, pad_token_id=0)
    model=LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.tensor([.2,.5,1.,1.5,2.,3.,4.,5.]))
    ids=torch.tensor([[1,4,5,6]])
    captured={}
    handles=[]
    for i,block in enumerate(model.model.layers):
        def capture(module,args,out,index=i):
            captured[index]=out.detach().clone()
        handles.append(block.register_forward_hook(capture))
    with torch.no_grad():
        out=model(ids,attention_mask=torch.ones_like(ids),
            output_hidden_states=True,use_cache=False)
    for handle in handles:handle.remove()
    mapping=[]
    target=[model.model.embed_tokens(ids),captured[0],captured[1],model.model.norm(captured[2])]
    labels=["embedding","block 0 output","block 1 output","norm(block 2 output)"]
    for index,(h,expected,label) in enumerate(zip(out.hidden_states,target,labels)):
        mapping.append({"hidden_states_index":index,"matches":label,
            "max_abs_error":float((h-expected).abs().max()),"shape":list(h.shape)})
    one=model.lm_head(out.hidden_states[-1])
    twice=model.lm_head(model.model.norm(out.hidden_states[-1]))
    norm_comparison={
        "correct_max_abs_logit_error":float((one-out.logits).abs().max()),
        "double_norm_max_abs_logit_error":float((twice-out.logits).abs().max()),
        "correct_top1_ids":one.argmax(-1).tolist(),
        "double_norm_top1_ids":twice.argmax(-1).tolist()}
    calls=[]
    vector=torch.arange(8,dtype=torch.float32).reshape(1,8)*0.001
    def patch(module,args,out):
        calls.append({"input_shape":list(args[0].shape),
            "output_shape":list(out.shape),"vector_shape":list(vector.shape),
            "broadcast_change_per_position":(out+vector-out).detach()[0,:,7].tolist()})
        return out+vector
    handle=model.model.layers[1].register_forward_hook(patch)
    try:
        with torch.no_grad():
            generated=model.generate(ids,attention_mask=torch.ones_like(ids),
                max_new_tokens=3,do_sample=False,use_cache=True,pad_token_id=0)
    finally:handle.remove()
    deny=[[4.,1.],[6.,3.]]
    normal=[[1.,1.],[3.,1.]]
    mean=lambda xs:[sum(x[j] for x in xs)/len(xs) for j in range(len(xs[0]))]
    md,mn=mean(deny),mean(normal)
    fv=[a-b for a,b in zip(md,mn)]
    h=[1.,2.]
    rows=[]
    for alpha in [0.,.5,1.,2.]:
        hh=[x+alpha*v for x,v in zip(h,fv)]
        lr,la=hh
        pr=1/(1+math.exp(la-lr))
        rows.append({"alpha":alpha,"hidden":hh,"refusal_logit":lr,
            "answer_logit":la,"refusal_probability":pr})
    gamma=[1.,3.]; h0=[2.,1.]
    def rms(x):
        scale=math.sqrt(sum(a*a for a in x)/len(x)+1e-6)
        return [g*a/scale for a,g in zip(x,gamma)]
    n1=rms(h0);n2=rms(n1)
    return {"scope":"Numerical teaching examples and randomly initialized 3-block Llama; no pretrained Llama weights or homework question 5 output.",
        "runtime":{"torch":torch.__version__,"transformers":transformers.__version__},
        "hidden_state_mapping":mapping,"final_norm":norm_comparison,
        "generation_hook_calls":calls,"generated_token_ids":generated.tolist(),
        "mean_difference_example":{"deny":deny,"normal":normal,"deny_mean":md,
            "normal_mean":mn,"vector":fv,"input_hidden":h,
            "readout_rows":{"refusal":[1.,0.],"answer":[0.,1.]},"alpha_rows":rows},
        "double_norm_example":{"input":h0,"gamma":gamma,
            "readout_rows":{"A":[1.,0.],"B":[0.,.5]},
            "once_hidden":n1,"twice_hidden":n2,
            "once_logits":[n1[0],.5*n1[1]],"twice_logits":[n2[0],.5*n2[1]]}}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="sources/notes/hw3-author2025-mechanics-results.json")
    args=parser.parse_args()
    result=run();p=Path(args.out);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
