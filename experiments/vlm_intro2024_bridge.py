"""A real tiny frozen Llama decoder: train only its visual projector."""
from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[1]
for rel in reversed([".qa/root-hw6-448site",".qa/morning-transformer2026-python-deps",".qa/finetuning-deps"]):
    p=ROOT/rel
    if p.exists():sys.path.insert(0,str(p))
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
sys.path.insert(0,str(ROOT/"experiments"))
import torch
import transformers
from transformers import LlamaConfig,LlamaForCausalLM
import matplotlib.pyplot as plt
from vlm_intro2024_mechanics import OUTPUT,FIGURES,COLORS,save

def run_bridge(outdir=OUTPUT,figdir=FIGURES,seed=24,steps=40,learning_rate=.2):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    config=LlamaConfig(vocab_size=16,hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
        max_position_embeddings=32,bos_token_id=0,eos_token_id=3,
        attention_dropout=0.,tie_word_embeddings=False)
    config._attn_implementation="eager"
    decoder=LlamaForCausalLM(config).eval()
    for p in decoder.parameters():p.requires_grad_(False)
    vision=torch.nn.Linear(3,8,bias=False).eval()
    for p in vision.parameters():p.requires_grad_(False)
    projector=torch.nn.Linear(8,16)
    # Two 2x2 RGB images, four explicit patches each.
    rgb=torch.tensor([[[1.,0.,0.]]*4,[[0.,0.,1.]]*4])
    with torch.no_grad():features=vision(rgb)
    # Tokens: 1=query, 2='?', 4=red, 5=blue, 3=end.
    ids=torch.tensor([[1,2,4,3],[1,2,5,3]])
    text=decoder.get_input_embeddings()(ids)
    labels=torch.tensor([[-100]*6+[4,3],[-100]*6+[5,3]])
    frozen_before=[p.detach().clone() for p in decoder.parameters()]
    vision_before=vision.weight.detach().clone()
    bridge_before=projector.weight.detach().clone()
    optimizer=torch.optim.Adam(projector.parameters(),lr=learning_rate)

    def forward():
        visual=projector(features)
        embeddings=torch.cat([visual,text],dim=1)
        return decoder(inputs_embeds=embeddings,labels=labels,use_cache=False,output_attentions=True)

    first=forward()
    initial_loss=float(first.loss.detach())
    initial_attention=first.attentions[-1][0].mean(dim=0)[5].detach().tolist()
    initial_target_probs=torch.softmax(first.logits[:,5],dim=-1)[range(2),torch.tensor([4,5])].detach().tolist()
    losses=[];gradient_norms=[]
    for _ in range(steps):
        optimizer.zero_grad()
        output=forward();losses.append(float(output.loss.detach()))
        output.loss.backward()
        gradient_norms.append(float(projector.weight.grad.norm()))
        optimizer.step()
    final=forward();losses.append(float(final.loss.detach()))
    final_attention=final.attentions[-1][0].mean(dim=0)[5].detach().tolist()
    final_target_probs=torch.softmax(final.logits[:,5],dim=-1)[range(2),torch.tensor([4,5])].detach().tolist()
    frozen_delta=max(float((p-old).abs().max()) for p,old in zip(decoder.parameters(),frozen_before))
    # Detaching the visual prefix removes the only trainable path.
    detached=decoder(inputs_embeds=torch.cat([projector(features).detach(),text],dim=1),labels=labels,use_cache=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    axes[0].plot(range(steps+1),losses,color=COLORS[0]);axes[0].set(
        xlabel="投影層更新次數",ylabel="兩筆資料的回答 token 平均 loss",
        title=f"只更新 {sum(p.numel() for p in projector.parameters())} 個投影參數")
    axes[0].grid(alpha=.2)
    a=[initial_attention[:6],final_attention[:6]]
    lo=min(min(x) for x in a);hi=max(max(x) for x in a)
    heat=axes[1].imshow(a,cmap="Blues",vmin=lo,vmax=hi,aspect="auto")
    fig.colorbar(heat,ax=axes[1],fraction=.045,pad=.04,format="%.4f")
    axes[1].set_xticks(range(6),["圖0","圖1","圖2","圖3","問句","?"])
    axes[1].set_yticks([0,1],["更新前","更新後"])
    axes[1].set_title("紅圖：預測第一個答案的 attention",fontsize=10)
    for r,row in enumerate(a):
        for c,v in enumerate(row):axes[1].text(c,r,f"{v:.5f}",ha="center",va="center",fontsize=8,color="white" if v>(lo+hi)/2 else "#222")
    result={"seed":seed,"steps":steps,"learning_rate":learning_rate,
        "torch_version":torch.__version__,"transformers_version":transformers.__version__,
        "model":"randomly initialized LlamaForCausalLM, no downloaded model weights",
        "config":{"vocab":16,"hidden":16,"layers":2,"heads":2,"kv_heads":1},
        "RGB_patches":rgb.tolist(),"feature_shape":list(features.shape),
        "visual_embedding_shape":[2,4,16],"full_sequence_shape":[2,8,16],
        "text_token_ids":ids.tolist(),"labels":labels.tolist(),
        "supervised_positions_per_example":[6,7],"predicting_positions_per_example":[5,6],
        "decoder_parameters":sum(p.numel() for p in decoder.parameters()),
        "vision_parameters":vision.weight.numel(),"trainable_projector_parameters":sum(p.numel() for p in projector.parameters()),
        "initial_loss":initial_loss,"final_loss":losses[-1],"losses":losses,
        "projector_gradient_norms":gradient_norms,
        "initial_first_answer_probabilities":initial_target_probs,"final_first_answer_probabilities":final_target_probs,
        "initial_attention":initial_attention,"final_attention":final_attention,
        "frozen_decoder_max_parameter_change":frozen_delta,
        "frozen_vision_max_parameter_change":float((vision.weight-vision_before).abs().max()),
        "projector_max_weight_change":float((projector.weight-bridge_before).detach().abs().max()),
        "decoder_parameters_with_grad":sum(p.grad is not None for p in decoder.parameters()),
        "loss_requires_grad_after_prefix_detach":detached.loss.requires_grad,
        "figure":save(fig,figdir,"frozen-bridge")}
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"bridge-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    r=run_bridge()
    print(json.dumps({k:r[k] for k in ["initial_loss","final_loss","trainable_projector_parameters",
        "decoder_parameters","frozen_decoder_max_parameter_change","projector_max_weight_change",
        "initial_first_answer_probabilities","final_first_answer_probabilities"]},ensure_ascii=False))
