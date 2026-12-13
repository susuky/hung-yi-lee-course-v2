"""Small actual LoRA update: a random 8x8 conditional UNet and a tiny CLIP text encoder."""
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/".qa/root-hw10-441site"),str(ROOT/".qa/root-hw5-438site"),str(ROOT/"experiments")]
sys.path.append(str(ROOT/".qa/finetuning-deps"))
import torch,numpy as np,transformers,diffusers,peft
from diffusers import UNet2DConditionModel,DDPMScheduler
from transformers import CLIPTextModel,CLIPTextConfig,CLIPTokenizer
from peft import LoraConfig
from root_genai2024_hw10_mechanics import original_functions
def run(out=None,rank=4,gamma=5.0,steps=20,lr=.003,seed=1126):
    out=Path(out or ROOT/"experiments/root_genai2024_hw10/tiny-default");out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(seed);start=time.time()
    unet=UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,layers_per_block=1,block_out_channels=(16,32),down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),up_block_types=("UpBlock2D","CrossAttnUpBlock2D"),norm_num_groups=4,cross_attention_dim=32,attention_head_dim=4)
    unet.add_adapter(LoraConfig(r=rank,lora_alpha=rank/2,lora_dropout=0,target_modules=["to_q","to_k","to_v","to_out.0"]))
    text_encoder=CLIPTextModel(CLIPTextConfig(vocab_size=49408,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,max_position_embeddings=77))
    text_encoder.add_adapter(LoraConfig(r=rank,lora_alpha=rank/2,lora_dropout=0,target_modules=["q_proj","k_proj","v_proj","out_proj"]))
    models={"unet":unet,"text_encoder":text_encoder};parameters={}
    frozen={}
    for group,model in models.items():
        for name,p in model.named_parameters():
            p.requires_grad_("lora" in name)
            if not p.requires_grad:frozen[group+"."+name]=p.detach().clone()
        parameters[group]={"total":sum(p.numel() for p in model.parameters()),"trainable":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    env,_=original_functions();optimizer=env["prepare_optimizer"](unet,text_encoder,lr,lr)
    tokenizer=CLIPTokenizer.from_pretrained(ROOT/"sources/models/root-genai2024-hw10-clip",local_files_only=True)
    prompts=["a man in a black hoodie","a man in a red polo"]
    tokenized=tokenizer(prompts,padding="max_length",max_length=77,return_tensors="pt")
    scheduler=DDPMScheduler(num_train_timesteps=100,beta_start=.00085,beta_end=.012,beta_schedule="scaled_linear",prediction_type="epsilon",clip_sample=False)
    latent=torch.randn(2,4,8,8);noise=torch.randn_like(latent);t=torch.tensor([20,80])
    noisy=scheduler.add_noise(latent,noise,t)
    trace=[];initial=None;step_gradients=[]
    for step in range(steps):
        optimizer.zero_grad()
        hidden=text_encoder(tokenized.input_ids,return_dict=False)[0]
        prediction=unet(noisy,t,hidden,return_dict=False)[0]
        if initial is None:initial=prediction.detach().clone()
        loss=env["original_loss"](prediction,noise,scheduler,t,gamma);loss.backward()
        gradient={}
        for group,model in models.items():
            for factor in ["lora_A","lora_B"]:
                squares=sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if factor in n and p.grad is not None)
                gradient[group+"."+factor]=squares**.5
        optimizer.step()
        trace.append({"step":step+1,"loss_before_update":float(loss.detach()),"lr":lr,"gradients":gradient})
    with torch.inference_mode():
        final=unet(noisy,t,text_encoder(tokenized.input_ids,return_dict=False)[0],return_dict=False)[0]
        final_loss=env["original_loss"](final,noise,scheduler,t,gamma).item()
    change={}
    for group,model in models.items():
        change[group]=max(float((p.detach()-frozen[group+"."+name]).abs().max()) for name,p in model.named_parameters() if not p.requires_grad)
    modules=[]
    for group,model in models.items():
        for name,m in model.named_modules():
            if hasattr(m,"lora_A") and hasattr(m,"r"):
                key=next(iter(m.r))
                modules.append({"model":group,"name":name,"rank":m.r[key],"alpha":m.lora_alpha[key],"scaling":m.scaling[key],"A_shape":list(m.lora_A[key].weight.shape),"B_shape":list(m.lora_B[key].weight.shape)})
    lora_rank=32;lora_alpha=16
    result={"configuration":{"rank":rank,"alpha":rank/2,"gamma":gamma,"steps":steps,"lr":lr,"seed":seed,"initialization":"random; no pretrained image generator","latents":"fixed synthetic Gaussian batch","dtype":"float32","device":"cpu","timesteps":t.tolist(),"prompts":prompts},
        "versions":{"torch":torch.__version__,"transformers":transformers.__version__,"diffusers":diffusers.__version__,"peft":peft.__version__},
        "parameters":parameters,"adapter_modules":modules,"assigned_globals_after_construction":{"lora_rank":lora_rank,"lora_alpha":lora_alpha},"adapter_rank_after_global_assignment":next(m for m in unet.modules() if hasattr(m,"r")).r,
        "trace":trace,"final_loss_after_update":final_loss,"frozen_parameter_max_change":change,"elapsed_seconds":time.time()-start}
    np.savez(out/"arrays.npz",latent=latent.numpy(),noise=noise.numpy(),noisy=noisy.numpy(),initial_prediction=initial.numpy(),final_prediction=final.numpy())
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"out":str(out),"parameters":parameters,"initial_loss":trace[0]["loss_before_update"],"final_loss":final_loss,"frozen_change":change,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--rank",type=int,default=4);p.add_argument("--gamma",type=float,default=5);p.add_argument("--steps",type=int,default=20);p.add_argument("--lr",type=float,default=.003);p.add_argument("--seed",type=int,default=1126)
    a=p.parse_args();run(a.out,a.rank,a.gamma,a.steps,a.lr,a.seed)
