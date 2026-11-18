"""ML2023 HW6: small CPU image training, EMA, DDPM/DDIM and file export.
The U-Net and GaussianDiffusion definitions are the official course cells.
Images here are reproducible 16x16 geometric faces drawn by this script.
Run from the project root with .qa/torch-env/Scripts/python.exe.
"""
from pathlib import Path
import argparse, copy, importlib.util, importlib.metadata, json, math, platform, sys, tarfile, time
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-diffusionhw2023-deps"))
from ema_pytorch import EMA
spec = importlib.util.spec_from_file_location("hw6_course_model", ROOT / "experiments/morning-diffusionhw2023-model.py")
course = importlib.util.module_from_spec(spec)
spec.loader.exec_module(course)
OUT = ROOT / "experiments/output/morning-diffusionhw2023"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261111
CONFIG = dict(image_size=16, channels=3, base_width=8, dim_mults=[1, 2],
              timesteps=32, batch_size=8, updates=800, lr=0.001,
              adam_betas=[0.9, 0.99], grad_clip=1.0,
              ema_beta=0.995, ema_update_every=10, ema_update_after_step=100,
              train_images=64, validation_images=16, seed=SEED, cpu_threads=2)

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def float_image(t):
    a = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(a * 255).astype(np.uint8))

def create_data():
    """Each split draws its own colors and small pose variations from a fixed seed."""
    metadata = {}
    for split, count, seed in [("train", 64, SEED), ("validation", 16, SEED + 1)]:
        folder = OUT / "data" / split
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(count):
            bg = tuple(int(x) for x in rng.integers(190, 241, 3))
            skin = (int(rng.integers(215, 251)), int(rng.integers(150, 206)), int(rng.integers(100, 161)))
            hair = [(45, 30, 25), (90, 45, 20), (40, 45, 85)][int(rng.integers(3))]
            dx = int(rng.integers(-1, 2))
            dy = int(rng.integers(0, 2))
            smile = int(rng.integers(0, 2))
            im = Image.new("RGB", (16, 16), bg)
            d = ImageDraw.Draw(im)
            d.ellipse((3+dx, 2+dy, 12+dx, 13+dy), fill=hair)
            d.ellipse((4+dx, 4+dy, 11+dx, 13+dy), fill=skin)
            d.rectangle((4+dx, 3+dy, 11+dx, 5+dy), fill=hair)
            for ex in [6+dx, 9+dx]:
                d.rectangle((ex, 7+dy, ex, 8+dy), fill=(25, 25, 30))
            if smile:
                d.line([(6+dx, 10+dy), (7+dx, 11+dy), (8+dx, 11+dy), (9+dx, 10+dy)], fill=(110, 35, 40), width=1)
            else:
                d.line((6+dx, 11+dy, 9+dx, 11+dy), fill=(110, 35, 40), width=1)
            path = folder / f"{i:03d}.jpg"
            im.save(path, quality=95, subsampling=0)
            rows.append(dict(file=path.relative_to(ROOT).as_posix(), background=bg,
                             skin=skin, hair=hair, dx=dx, dy=dy, smile=smile))
        metadata[split] = dict(seed=seed, count=count, rows=rows)
    save_json(OUT / "data-plan.json", metadata)
    return metadata

class FaceFolder(Dataset):
    def __init__(self, folder, size):
        self.paths = sorted(Path(folder).glob("*.jpg"))
        self.size = size
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            a = np.array(im.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32)
        return torch.from_numpy(a).permute(2, 0, 1) / 255.0

def make_diffusion(width=8, mults=(1, 2), size=16, steps=32):
    model = course.Unet(dim=width, dim_mults=mults, channels=3)
    return course.GaussianDiffusion(model, image_size=size, timesteps=steps)

def shape_walk(net, size):
    rows, handles = [], []
    wanted = {"init_conv", "time_mlp", "mid_block1", "mid_attn", "mid_block2",
              "final_res_block", "final_conv"}
    for name, module in net.named_modules():
        bits = name.split(".")
        if name in wanted or (len(bits)==3 and bits[0] in {"downs", "ups"}):
            def hook(mod, inputs, output, name=name):
                rows.append(dict(module=name, input_shapes=[list(x.shape) for x in inputs if torch.is_tensor(x)],
                                 output_shape=list(output.shape)))
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        net(torch.zeros(2, 3, size, size), torch.tensor([0, 1]))
    for h in handles:
        h.remove()
    return rows

def schedule_examples():
    rows = []
    for T in [10, 20, 32, 100, 1000]:
        beta = course.linear_beta_schedule(T)
        alpha = 1-beta
        abar = alpha.cumprod(0)
        rows.append(dict(T=T, beta_first=float(beta[0]), beta_last=float(beta[-1]),
                         all_beta_strictly_between_0_and_1=bool(((beta>0)&(beta<1)).all()),
                         final_alpha_bar=float(abar[-1])))
    naive = torch.linspace(0.0001, 0.02, 32, dtype=torch.float64)
    b = course.linear_beta_schedule(32)
    a = (1-b).cumprod(0)
    x0 = torch.tensor([[[[-1., 0.], [0.5, 1.]]], [[[1., 0.5], [0., -1.]]]], dtype=torch.float64)
    eps = torch.tensor([[[[0., 1.], [-1., 0.5]]], [[[-0.5, 0.], [1., -1.]]]], dtype=torch.float64)
    t = torch.tensor([0, 15])
    A = course.extract(a, t, x0.shape)
    xt = A.sqrt()*x0 + (1-A).sqrt()*eps
    pred = 0.25*xt
    per_image = ((pred-eps)**2).flatten(1).mean(1)
    grad_w = float((2*(pred-eps)*xt).mean())
    return dict(scaled_linear=rows, naive_32_final_alpha_bar=float((1-naive).prod()),
                tiny_batch=dict(time_indices=t.tolist(), alpha_bar=A.flatten().tolist(),
                    x0=x0.tolist(), epsilon=eps.tolist(), coefficient_shape=list(A.shape),
                    noisy=xt.tolist(), pred_w=0.25, prediction=pred.tolist(),
                    per_image_mse=per_image.tolist(), mean_mse=float(per_image.mean()),
                    dloss_dw=grad_w, sgd_lr=0.1, new_w=0.25-0.1*grad_w))

@torch.no_grad()
def fixed_loss(diffusion, data, t, eps):
    losses = []
    for first in range(0, len(data), 16):
        last = first+16
        x0 = 2*data[first:last]-1
        noisy = diffusion.q_sample(x0, t[first:last], eps[first:last])
        pred = diffusion.model(noisy, t[first:last])
        losses.extend(((pred-eps[first:last])**2).flatten(1).mean(1).tolist())
    return float(np.mean(losses)), losses

@torch.no_grad()
def ddpm(diffusion, n, seed, retain=False):
    """Same one-step expressions as the course p_sample, with visible state values."""
    diffusion.eval()
    T = diffusion.num_timesteps
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.randn(n, 3, diffusion.image_size, diffusion.image_size)
        states = [x.clone()] if retain else []
        trace = []
        started = time.perf_counter()
        for t in reversed(range(T)):
            bt = torch.full((n,), t, dtype=torch.long)
            noise_pred, x0_raw = diffusion.model_predictions(x, bt)
            x0 = x0_raw.clamp(-1, 1)
            mean, variance, logvar = diffusion.q_posterior(x0, x, bt)
            z = torch.randn_like(x) if t>0 else torch.zeros_like(x)
            next_x = mean+(0.5*logvar).exp()*z
            loc = (0, 0, diffusion.image_size//2, diffusion.image_size//2)
            trace.append(dict(t_index=t, state_before_remaining_steps=t+1, state_after_remaining_steps=t,
                xt=float(x[loc]), noise_prediction=float(noise_pred[loc]),
                x0_estimate_before_clip=float(x0_raw[loc]), x0_estimate_after_clip=float(x0[loc]),
                clip_fraction=float(((x0_raw<-1)|(x0_raw>1)).float().mean()),
                posterior_mean=float(mean[loc]), posterior_variance=float(variance.flatten()[0]),
                standard_deviation=float((0.5*logvar).exp().flatten()[0]),
                new_noise=float(z[loc]), next_x=float(next_x[loc])))
            x = next_x
            if retain:
                states.append(x.clone())
        elapsed = time.perf_counter()-started
    return (x+1)/2, (torch.stack(states, dim=1) if retain else None), trace, elapsed

@torch.no_grad()
def ddim(diffusion, n, seed, calls):
    """Eta=0 DDIM extension: uses the same trained epsilon network and original time indices."""
    T = diffusion.num_timesteps
    schedule = torch.linspace(-1, T-1, calls+1).long().flip(0).tolist()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.randn(n, 3, diffusion.image_size, diffusion.image_size)
        started = time.perf_counter()
        for t, nxt in zip(schedule[:-1], schedule[1:]):
            bt = torch.full((n,), t, dtype=torch.long)
            eps, x0 = diffusion.model_predictions(x, bt, clip_x_start=True, rederive_pred_noise=True)
            if nxt<0:
                x = x0
            else:
                a = diffusion.alphas_cumprod[nxt]
                x = a.sqrt()*x0+(1-a).sqrt()*eps
        elapsed = time.perf_counter()-started
    return (x+1)/2, dict(time_pairs=list(map(list, zip(schedule[:-1], schedule[1:]))),
                        model_calls=calls, elapsed_seconds=elapsed)

def output_demo(diffusion):
    folder = OUT / "generated-11"
    folder.mkdir(parents=True, exist_ok=True)
    generated, batch_rows, count = [], [], 0
    while count<11:
        n = min(4, 11-count)
        imgs, _, _, seconds = ddpm(diffusion, n, SEED+300+count)
        start = count+1
        for image in imgs:
            count += 1
            float_image(image).save(folder/f"{count}.jpg", quality=90)
            generated.append(image)
        batch_rows.append(dict(batch=n, first=start, last=count, seconds=seconds))
    archive = OUT/"images-11.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        for i in range(1, 12):
            tf.add(folder/f"{i}.jpg", arcname=f"{i}.jpg")
    with tarfile.open(archive) as tf:
        names = tf.getnames()
    # The source's 200-item cap/stride is scaled to 3 so the dropped sub-batch is visible.
    legacy_dir = OUT/"legacy-cap3-request11"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    bank = torch.stack(generated)
    cursor, legacy_rows = 0, []
    for i in range(2):
        groups = course.num_to_groups(11//2, 3)
        all_batches = []
        for size in groups:
            all_batches.append(bank[cursor:cursor+size])
            cursor += size
        selected = all_batches[0]
        ids = []
        for j, img in enumerate(selected):
            name = i*3+j+1
            float_image(img).save(legacy_dir/f"{name}.jpg", quality=90)
            ids.append(name)
        legacy_rows.append(dict(iteration=i, groups=groups, made=sum(groups),
                                selected=len(selected), names=ids))
    return dict(correct=dict(requested=11, batches=batch_rows, saved=len(list(folder.glob("*.jpg"))),
                 files=[f"{i}.jpg" for i in range(1,12)], archive=archive.relative_to(ROOT).as_posix(),
                 archive_members=names, archive_bytes=archive.stat().st_size, output_size=[diffusion.image_size,diffusion.image_size], channels=3),
                scaled_legacy=dict(requested=11, n_iter=2, cap_and_stride=3,
                    rows=legacy_rows, generated=cursor, dropped_subbatch_images=4,
                    never_requested_due_to_floor=1, saved=len(list(legacy_dir.glob("*.jpg"))),
                    note="Original cap and stride are 200; here both are 3. The [0] selection and floor division are unchanged."),
                original_arithmetic=[dict(requested=1000,n_iter=5,groups=[200],saved=1000),
                                     dict(requested=1000,n_iter=4,groups=[200,50],saved=800)])

def run():
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.manual_seed(SEED)
    data_plan = create_data()
    train_ds = FaceFolder(OUT/"data/train", CONFIG["image_size"])
    val_ds = FaceFolder(OUT/"data/validation", CONFIG["image_size"])
    train_data = torch.stack([train_ds[i] for i in range(len(train_ds))])
    val_data = torch.stack([val_ds[i] for i in range(len(val_ds))])
    loader_rng = torch.Generator().manual_seed(SEED+2)
    loader = DataLoader(train_ds,batch_size=CONFIG["batch_size"],shuffle=True,num_workers=0,generator=loader_rng)
    diffusion = make_diffusion(width=CONFIG["base_width"],mults=tuple(CONFIG["dim_mults"]),size=CONFIG["image_size"],steps=CONFIG["timesteps"])
    ema = EMA(diffusion,beta=0.995,update_every=10,update_after_step=100)
    optimizer = torch.optim.Adam(diffusion.parameters(),lr=.001,betas=(.9,.99))
    probe_rng = torch.Generator().manual_seed(SEED+3)
    T = CONFIG["timesteps"]
    probe_times = [0,T//8-1,T//4-1,T//2-1,3*T//4-1,T-1]
    fixed_data = val_data.repeat(6,1,1,1)
    fixed_times = torch.tensor(probe_times).repeat_interleave(len(val_data))
    fixed_noise = torch.randn(fixed_data.shape,generator=probe_rng)
    initial, _, initial_trace, initial_seconds = ddpm(diffusion,25,SEED+200)
    small_shapes = shape_walk(diffusion.model,CONFIG["image_size"])
    with torch.random.fork_rng(devices=[]):
        full_model = course.Unet(dim=16,dim_mults=(1,2,4),channels=3)
        full_shapes = shape_walk(full_model,64)
        full_parameters = sum(p.numel() for p in full_model.parameters())
    del full_model
    fixed_start, _ = fixed_loss(diffusion,fixed_data,fixed_times,fixed_noise)
    history = [dict(step=0,online_mse=fixed_start,ema_mse=fixed_start,train_loss=None)]
    ema_rows, first_batch, first_images = [], {}, {}
    started = time.perf_counter()
    iterator = iter(loader)
    for step in range(1,CONFIG["updates"]+1):
        try:
            images = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images = next(iterator)
        diffusion.train()
        optimizer.zero_grad(set_to_none=True)
        t = torch.randint(0,T,(len(images),))
        eps = torch.randn_like(images)
        x0 = 2*images-1
        noisy = diffusion.q_sample(x0,t,eps)
        pred = diffusion.model(noisy,t)
        per_image = ((pred-eps)**2).flatten(1).mean(1)
        loss = per_image.mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(diffusion.parameters(),1.0)
        watched = diffusion.model.final_conv.bias
        before = watched.detach().clone()
        gradient = watched.grad.detach().clone()
        optimizer.step()
        ema_before = ema.ema_model.model.final_conv.bias.detach().clone()
        ema_call_before = int(ema.step)
        ema.update()
        if step in [1,2,10,11,100,101,110,111,121,201,401,800]:
            ema_rows.append(dict(training_step=step,ema_call_before=ema_call_before,
                ema_call_after=int(ema.step),scheduled=(ema_call_before%10==0),
                decay_after_call=ema.get_current_decay(),online=watched.tolist(),
                ema_before=ema_before.tolist(),ema_after=ema.ema_model.model.final_conv.bias.tolist()))
        if step==1:
            first_batch = dict(data_shape=list(images.shape),time_shape=list(t.shape),time_indices=t.tolist(),
                coefficient_shape=list(course.extract(diffusion.sqrt_alphas_cumprod,t,images.shape).shape),
                input_minmax=[float(images.min()),float(images.max())],
                normalized_minmax=[float(x0.min()),float(x0.max())],
                noisy_minmax=[float(noisy.min()),float(noisy.max())],
                prediction_shape=list(pred.shape),epsilon_shape=list(eps.shape),
                per_image_mse=per_image.tolist(),mean_mse=float(loss.detach()),gradient_norm_before_clip=float(grad_norm),
                clip_multiplier=min(1.0,1.0/(float(grad_norm)+1e-6)),
                final_bias_before=before.tolist(),final_bias_gradient_after_clip=gradient.tolist(),
                final_bias_after=watched.tolist())
            for name,value in [("input",images),("normalized",x0),("noisy",noisy),("noise",eps),("prediction",pred)]:
                first_images[name]=value.detach().cpu().numpy()
        if step%100==0:
            diffusion.eval()
            online_loss,_ = fixed_loss(diffusion,fixed_data,fixed_times,fixed_noise)
            ema_loss,_ = fixed_loss(ema.ema_model,fixed_data,fixed_times,fixed_noise)
            row=dict(step=step,online_mse=online_loss,ema_mse=ema_loss,train_loss=float(loss.detach()),
                     elapsed_seconds=time.perf_counter()-started)
            history.append(row)
            save_json(OUT/"training-progress.json",dict(config=CONFIG,history=history))
            print(json.dumps(row),flush=True)
    train_seconds = time.perf_counter()-started
    checkpoint = OUT/f'model-{CONFIG["updates"]}.pt'
    torch.save(dict(config=CONFIG,step=CONFIG["updates"],model=diffusion.state_dict(),opt=optimizer.state_dict(),
        ema=ema.state_dict(),torch_rng=torch.get_rng_state(),loader_rng=loader_rng.get_state()),checkpoint)
    online,_,online_trace,online_seconds = ddpm(diffusion,25,SEED+200)
    averaged,states,ema_trace,ema_seconds = ddpm(ema.ema_model,25,SEED+200,retain=True)
    fast8,fast8_info = ddim(ema.ema_model,25,SEED+200,8)
    fast1,fast1_info = ddim(ema.ema_model,25,SEED+200,1)
    restored = make_diffusion(width=CONFIG["base_width"],mults=tuple(CONFIG["dim_mults"]),size=CONFIG["image_size"],steps=T)
    restored_ema = EMA(restored,beta=.995,update_every=10,update_after_step=100)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    restored.load_state_dict(saved["model"])
    restored_ema.load_state_dict(saved["ema"])
    with torch.no_grad():
        probe_x = diffusion.q_sample(2*fixed_data[:8]-1,fixed_times[:8],fixed_noise[:8])
        a = ema.ema_model.model(probe_x,fixed_times[:8])
        b = restored_ema.ema_model.model(probe_x,fixed_times[:8])
        reload_diff=float((a-b).abs().max())
    del restored,restored_ema
    output = output_demo(ema.ema_model)
    per_time=[]
    _,online_losses = fixed_loss(diffusion,fixed_data,fixed_times,fixed_noise)
    _,ema_losses = fixed_loss(ema.ema_model,fixed_data,fixed_times,fixed_noise)
    for k,t in enumerate(probe_times):
        per_time.append(dict(t_index=t,alpha_bar=float(diffusion.alphas_cumprod[t]),
            online_mse=float(np.mean(online_losses[k*len(val_data):(k+1)*len(val_data)])),
            ema_mse=float(np.mean(ema_losses[k*len(val_data):(k+1)*len(val_data)]))))
    # Fixed mean image as a direct, visible comparison for sample diversity.
    mean_image=train_data.mean(0)
    def sample_stats(images):
        flat=images.flatten(1)
        distances=torch.cdist(flat,train_data.flatten(1)).square()/flat.shape[1]
        return dict(min=float(images.min()),max=float(images.max()),
                    pixel_variance_across_samples=float(images.var(0,unbiased=False).mean()),
                    mean_nearest_train_mse=float(distances.min(1).values.mean()))
    arrays=dict(train=train_data.numpy(),validation=val_data.numpy(),initial=initial.numpy(),
        online=online.numpy(),ema=averaged.numpy(),ddim8=fast8.numpy(),ddim1=fast1.numpy(),
        ddpm_states=states[:5].numpy(),mean_image=mean_image.numpy(),
        **{"first_"+k:v for k,v in first_images.items()})
    np.savez_compressed(OUT/"arrays.npz",**arrays)
    for tag,imgs in [("initial",initial),("online",online),("ema",averaged),("ddim8",fast8),("ddim1",fast1)]:
        folder=OUT/"samples"/tag;folder.mkdir(parents=True,exist_ok=True)
        for i,img in enumerate(imgs):
            float_image(img).save(folder/f"{i+1:02d}.png")
    results=dict(config=CONFIG,runtime=dict(python=platform.python_version(),torch=torch.__version__,
        einops=importlib.metadata.version("einops"),ema_pytorch=importlib.metadata.version("ema-pytorch"),
        train_seconds=train_seconds,device="cpu"),
        data=dict(train_count=64,validation_count=16,train_shape=list(train_data.shape),
                  validation_shape=list(val_data.shape),generation="Geometric faces; full drawing parameters in data-plan.json.",
                  validation="16 independent generated images, six fixed time indices, one fixed noise tensor of 96 images."),
        parameter_counts=dict(small=sum(p.numel() for p in diffusion.model.parameters()),course_original=full_parameters),
        schedule=schedule_examples(),shapes=dict(small=small_shapes,course_original=full_shapes),
        first_batch=first_batch,history=history,per_time=per_time,ema_calls=ema_rows,
        sampling=dict(seed=SEED+200,num_images_each=25,ddpm_calls=T,
            initial=dict(seconds=initial_seconds,stats=sample_stats(initial),trace=initial_trace),
            online=dict(seconds=online_seconds,stats=sample_stats(online),trace=online_trace),
            ema=dict(seconds=ema_seconds,stats=sample_stats(averaged),trace=ema_trace),
            ddim8=dict(**fast8_info,stats=sample_stats(fast8)),
            ddim1=dict(**fast1_info,stats=sample_stats(fast1)),
            state_shape=list(states[:5].shape),state_remaining_steps=list(reversed(range(T+1))),
            display="Images displayed after (x+1)/2 and clipping to [0,1]; ddpm_states retains raw [-infinity,infinity] states."),
        checkpoint=dict(path=checkpoint.relative_to(ROOT).as_posix(),step=saved["step"],
                        keys=list(saved),ema_reload_prediction_max_abs_diff=reload_diff),
        output=output)
    save_json(OUT/"results.json",results)
    print(json.dumps(dict(done=True,results=(OUT/"results.json").relative_to(ROOT).as_posix(),
          final_history=history[-1],parameter_counts=results["parameter_counts"],
          train_seconds=train_seconds,output_saved=output["correct"]["saved"],legacy_saved=output["scaled_legacy"]["saved"])),flush=True)

if __name__=="__main__":
    run()
