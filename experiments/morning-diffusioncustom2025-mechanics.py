"""CPU tensor traces for the original 2025 HW9 notebook.
Run from the project root with .qa/torch-env/Scripts/python.exe.
The scheduler is Diffusers 0.33.1; no model weights or APIs are used.
"""
from pathlib import Path
import sys, json, inspect
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-diffusioncustom2025-deps"))
import numpy as np
import torch
from PIL import Image
from diffusers import PNDMScheduler
from transformers import CLIPTokenizer

P = "morning-diffusioncustom2025"
SOURCE = ROOT / f"sources/code/{P}/primary"
OUT = ROOT / f"experiments/output/{P}"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

def scheduler_traces():
    result = {}
    for name, steps in [("sd15", 50), ("sd15", 100), ("blip", 10)]:
        cfg = json.loads((SOURCE / f"{name}-scheduler-config.json").read_text())
        scheduler = PNDMScheduler.from_config(cfg)
        scheduler.set_timesteps(steps)
        ts = scheduler.timesteps.tolist()
        snapshots = [{"call_index": i, "timestep": t}
                     for i, t in enumerate(ts) if i % 5 == 0]
        result[f"{name}_{steps}"] = {
            "requested_steps": steps, "unet_calls": len(ts),
            "timesteps": ts, "snapshots_every_five": snapshots,
            "grid_after_drop_last": snapshots[:-1],
            "accepts_eta": "eta" in inspect.signature(scheduler.step).parameters,
            "accepts_generator": "generator" in inspect.signature(scheduler.step).parameters,
            "beta_first": float(scheduler.betas[0]),
            "beta_last": float(scheduler.betas[-1]),
        }
    s = PNDMScheduler.from_config(json.loads((SOURCE / "sd15-scheduler-config.json").read_text()))
    s.set_timesteps(4)
    x = torch.tensor([[[[0.2, -0.4]]]], dtype=torch.float32)
    trace = []
    for i, t in enumerate(s.timesteps):
        eps = 0.1 * x + torch.tensor([[[[0.05, -0.02]]]])
        before = x.clone()
        x = s.step(eps, t, x).prev_sample
        trace.append({"call": i, "t": int(t), "input": before.flatten().tolist(),
                      "epsilon": eps.flatten().tolist(), "output": x.flatten().tolist(),
                      "history_entries": len(s.ets)})
    result["four_requested_step_state_trace"] = trace
    return result

def tokenizer_trace():
    tok = CLIPTokenizer.from_pretrained(SOURCE / "sd15-tokenizer", local_files_only=True)
    before = len(tok)
    initializer = tok.encode(["ktn"], add_special_tokens=False)
    initializer_as_text = tok.encode("ktn", add_special_tokens=False)
    added = tok.add_tokens("<new1>")
    prompt = "photo of a <new1> statue"
    short = tok(prompt, add_special_tokens=True)["input_ids"]
    padded = tok(prompt, padding="max_length", truncation=True,
                 max_length=tok.model_max_length, return_tensors="pt")["input_ids"]
    return {"vocabulary_before": before, "added": added, "new_id": tok.convert_tokens_to_ids("<new1>"),
            "initializer_ids": initializer, "initializer_tokens": tok.convert_ids_to_tokens(initializer),
            "initializer_input": ["ktn"], "initializer_as_text_ids": initializer_as_text,
            "initializer_as_text_tokens": tok.convert_ids_to_tokens(initializer_as_text),
            "prompt": prompt, "active_ids": short, "active_tokens": tok.convert_ids_to_tokens(short),
            "input_shape": list(padded.shape), "input_ids_77": padded[0].tolist(),
            "bos": tok.bos_token_id, "eos": tok.eos_token_id, "pad": tok.pad_token_id}

def mask_and_loss():
    images = []
    for p in sorted((ROOT / f"sources/data/{P}/data/custom_diffusion").glob("*.jpg")):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 127.5 - 1
        images.append({"path": p.relative_to(ROOT).as_posix(), "shape_hwc": list(a.shape),
                       "normalized_min": float(a.min()), "normalized_max": float(a.max()),
                       "normalized_mean": float(a.mean())})
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 1:63, 1:63] = 1
    # Two valid positions; the two other positions must contribute zero.
    err = torch.tensor([[[[1.,0.],[9.,9.]], [[2.,-2.],[9.,9.]],
                         [[0.,1.],[9.,9.]], [[-1.,1.],[9.,9.]]]], requires_grad=True)
    small_mask = torch.tensor([[[[1.,1.],[0.,0.]]]])
    element = err.square()
    masked_sum = (element * small_mask).sum()
    loss = ((element * small_mask).sum((1,2,3)) / small_mask.sum((1,2,3))).mean()
    loss.backward()
    return {"references": images, "default_mask_shape": list(mask.shape),
            "valid_positions": int(mask.sum()), "spatial_positions": 64*64,
            "valid_fraction": float(mask.mean()), "error": err.detach().tolist(),
            "mask": small_mask.tolist(), "squared_error_sum": float(masked_sum),
            "official_loss": float(loss), "per_valid_coordinate_mse": float(masked_sum / (small_mask.sum()*4)),
            "gradient": err.grad.tolist()}

def cfg_arithmetic():
    uncond = torch.tensor([[.1,-.2]]*4, dtype=torch.float64)
    cond = torch.tensor([[.4,.1],[.3,.6],[-.2,.3],[-.2,.3]], dtype=torch.float64)
    direction = cond-uncond
    scale=3.
    guided = uncond+scale*direction
    modified = guided.clone()
    modified[3] += scale*(direction[1]-direction[0])
    return {"unconditional_noise": uncond.tolist(), "conditional_noise": cond.tolist(),
            "directions": direction.tolist(), "scale": scale, "guided_noise": guided.tolist(),
            "arithmetic_noise": modified.tolist(),
            "change_for_row_3": (modified[3]-guided[3]).tolist()}

def attention_update():
    dtype=torch.float64
    q = torch.tensor([[1.,0.],[0.,1.]], dtype=dtype)
    bos = torch.tensor([[1.,0.]], dtype=dtype)
    new = torch.nn.Parameter(torch.tensor([[0.,1.]], dtype=dtype))
    scene = torch.tensor([[1.,1.]], dtype=dtype)
    wk = torch.nn.Parameter(torch.eye(2, dtype=dtype))
    wv = torch.nn.Parameter(torch.diag(torch.tensor([1.,2.], dtype=dtype)))
    target = torch.tensor([[.2,1.5],[.6,1.2]], dtype=dtype)
    def forward():
        c = torch.cat([bos,new,scene])
        k = c@wk.T
        v = c@wv.T
        # Match CustomDiffusionAttnProcessor2_0's first text position.
        k = torch.cat([k[:1].detach(), k[1:]],dim=0)
        v = torch.cat([v[:1].detach(), v[1:]],dim=0)
        scores=q@k.T/(2**.5)
        weights=scores.softmax(-1)
        out=weights@v
        loss=.5*(out-target).square().sum()
        return c,k,v,scores,weights,out,loss
    c,k,v,scores,weights,out,loss=forward()
    loss.backward()
    record={"Q_frozen":q.tolist(),"C":c.detach().tolist(),"K":k.detach().tolist(),
            "V":v.detach().tolist(),"scores":scores.detach().tolist(),
            "weights":weights.detach().tolist(),"output_before":out.detach().tolist(),
            "target":target.tolist(),"loss_before":float(loss),
            "grad_WK":wk.grad.tolist(),"grad_WV":wv.grad.tolist(),"grad_new":new.grad.tolist(),
            "learning_rate":.1,"first_text_KV_detached":True}
    with torch.no_grad():
        for p in [wk,wv,new]:p-=.1*p.grad
    record.update({"WK_after":wk.detach().tolist(),"WV_after":wv.detach().tolist(),
                   "new_after":new.detach().tolist(),"output_after":forward()[-2].detach().tolist(),
                   "loss_after":float(forward()[-1])})
    return record

def adamw_rows():
    out=[]
    for dtype in [torch.float32,torch.float64]:
        for lr in [2e-6,1e-3]:
            p=torch.nn.Parameter(torch.tensor([[1.,2.],[-3.,4.],[.1,-.2]],dtype=dtype))
            before=p.detach().clone()
            opt=torch.optim.AdamW([p],lr=lr,weight_decay=.01,foreach=False)
            for _ in range(250):
                p.grad=torch.zeros_like(p)
                p.grad[2]=torch.tensor([.2,-.1],dtype=dtype)
                opt.step();opt.zero_grad(set_to_none=False)
            out.append({"dtype":str(dtype),"lr":lr,"steps":250,"weight_decay":.01,
                        "factor_in_dtype":torch.tensor(1-lr*.01,dtype=dtype).item(),
                        "old_before":before[:2].tolist(),"old_after":p[:2].detach().tolist(),
                        "max_old_difference":float((p[:2]-before[:2]).abs().max()),
                        "math_factor_power":(1-lr*.01)**250})
    return out

def main():
    result={"torch":torch.__version__,"scheduler_library":"diffusers==0.33.1",
            "scheduler":scheduler_traces(),"tokenizer":tokenizer_trace(),
            "mask_and_loss":mask_and_loss(),"cfg":cfg_arithmetic(),
            "attention":attention_update(),"adamw":adamw_rows()}
    (OUT/"mechanics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=="__main__":main()
