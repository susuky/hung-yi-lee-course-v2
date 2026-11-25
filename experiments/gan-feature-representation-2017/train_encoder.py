from pathlib import Path
import argparse,json,time,numpy as np,torch
from core import ROOT,models,tensor,pixel_mse,invert,information_example,joint_example,gradient_example
def main(steps=2000,seed=20170512):
    torch.set_num_threads(2);torch.manual_seed(seed);start=time.perf_counter()
    raw=np.load(ROOT/'data'/'mnist-subset.npz');x=tensor(raw['x_train']);v=tensor(raw['x_valid']);test=tensor(raw['x_test'])
    g,e=models();fixed_before={k:a.detach().clone() for k,a in g.state_dict().items()}
    opt=torch.optim.Adam(e.parameters(),lr=.001,betas=(.9,.999))
    history=[];best=float('inf');best_step=None
    for step in range(steps+1):
        if step%100==0 or step==steps:
            e.eval()
            with torch.no_grad():
                errors=torch.cat([pixel_mse(g,e(v[i:i+100]),v[i:i+100]) for i in range(0,len(v),100)])
            row={'step':step,'validation_mse_01':float(errors.mean())}
            history.append(row)
            if row['validation_mse_01']<best:
                best=row['validation_mse_01'];best_step=step
                torch.save({'encoder':e.state_dict(),'step':step,'validation_mse_01':best},ROOT/'weights'/'encoder-best.pt')
            print(json.dumps({**row,'best_step':best_step,'seconds':round(time.perf_counter()-start,2)}),flush=True)
        if step==steps:break
        e.train();batch=x[torch.randint(len(x),(64,))]
        loss=pixel_mse(g,e(batch),batch).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    torch.save({'encoder':e.state_dict(),'step':steps},ROOT/'weights'/'encoder-last.pt')
    cp=torch.load(ROOT/'weights'/'encoder-best.pt',map_location='cpu',weights_only=True);e.load_state_dict(cp['encoder']);e.eval()
    with torch.no_grad():ze=e(test)
    rng=torch.Generator().manual_seed(seed+1);zr=torch.randn(len(test),100,generator=rng)
    zrandom,hr,ir=invert(g,test,zr,steps=100)
    zhybrid,hh,ih=invert(g,test,ze,steps=100)
    with torch.no_grad():
        train_codes=torch.cat([e(x[i:i+128]) for i in range(0,len(x),128)])
        direction=train_codes[raw['y_train']==8].mean(0)-train_codes[raw['y_train']==3].mean(0)
        rr=torch.randn(100,generator=rng);rr=rr/rr.norm()*direction.norm()
        display=np.arange(0,200,20)
        alpha=torch.tensor([-1.,0.,.5,1.,2.])
        edit_z=zhybrid[display,None,:]+alpha[None,:,None]*direction[None,None,:]
        control_z=zhybrid[display,None,:]+alpha[None,:,None]*rr[None,None,:]
        edits=g(edit_z.flatten(0,1)).reshape(10,5,1,28,28).numpy()
        controls=g(control_z.flatten(0,1)).reshape(10,5,1,28,28).numpy()
        test_before=pixel_mse(g,ze,test);test_hybrid=pixel_mse(g,zhybrid,test);test_random=pixel_mse(g,zrandom,test)
    generated_z=torch.randn(20,100,generator=rng)
    with torch.no_grad():generated_x=g(generated_z);generated_e=e(generated_x)
    generated_fit,hg,ig=invert(g,generated_x,generated_e,steps=100)
    with torch.no_grad():generated_pixel=pixel_mse(g,generated_fit,generated_x)
    np.savez_compressed(ROOT/'results'/'arrays.npz',encoder_z=ze.numpy(),random_start_z=zr.numpy(),random_fit_z=zrandom.numpy(),
      hybrid_fit_z=zhybrid.numpy(),train_codes=train_codes.numpy(),direction_8_minus_3=direction.numpy(),control_direction=rr.numpy(),
      alpha=alpha.numpy(),display_indices=display,edits=edits,random_direction_edits=controls,
      test_encoder_mse=test_before.numpy(),test_random_mse=test_random.numpy(),test_hybrid_mse=test_hybrid.numpy(),
      generated_z=generated_z.numpy(),generated_e=generated_e.numpy(),generated_fit=generated_fit.numpy(),generated_x=generated_x.numpy(),
      **{'random_image_'+k:a for k,a in ir.items()},**{'hybrid_image_'+k:a for k,a in ih.items()},**{'generated_image_'+k:a for k,a in ig.items()})
    delta=max(float((g.state_dict()[k]-a).abs().max()) for k,a in fixed_before.items())
    results={'seed':seed,'threads':2,'encoder_steps':steps,'batch_size':64,'encoder_optimizer':{'name':'Adam','lr':.001,'betas':[.9,.999]},
      'loss':'mean pixel squared error on [0,1]; implemented ((G(E(x))-x)/2)^2 on [-1,1] tensors',
      'encoder_init':'copy matching discriminator conv0,conv2,batchnorm3 and running statistics; new 100-dimensional conv head',
      'encoder_parameters':sum(p.numel() for p in e.parameters()),'generator_parameters':sum(p.numel() for p in g.parameters()),
      'generator_max_parameter_or_buffer_change':delta,'generator_mode':'eval; requires_grad False throughout, including inversion',
      'checkpoint_selection':'lowest validation MSE among steps 0,100,...,2000; official-test values never used for selection',
      'best_step':best_step,'best_validation_mse':best,'history':history,
      'inversion':{'optimizer':'Adam','lr':.05,'steps':100,'objective':'sum of per-image mean pixel errors; no prior penalty, no projection, no restart','random_seed':seed+1},
      'test':{'n':len(test),'encoder_only_mse':float(test_before.mean()),'random_100_mse':float(test_random.mean()),'encoder_plus_100_mse':float(test_hybrid.mean()),
      'hybrid_better_than_encoder_count':int((test_hybrid<test_before).sum()),'hybrid_better_than_random_count':int((test_hybrid<test_random).sum()),
      'mean_encoder_latent_norm':float(ze.norm(dim=1).mean()),'mean_hybrid_latent_norm':float(zhybrid.norm(dim=1).mean()),
      'per_class':[{'digit':i,'n':int((raw['y_test']==i).sum()),'encoder_mse':float(test_before[raw['y_test']==i].mean()),'random_mse':float(test_random[raw['y_test']==i].mean()),'hybrid_mse':float(test_hybrid[raw['y_test']==i].mean())} for i in range(10)]},
      'random_history':hr,'hybrid_history':hh,'generated_history':hg,
      'generated_targets':{'n':20,'pixel_mse':float(generated_pixel.mean()),'latent_mse':float((generated_fit-generated_z).square().mean()),'latent_cosine':float(torch.nn.functional.cosine_similarity(generated_fit,generated_z).mean())},
      'attribute':{'definition':'mean encoder code of train label 8 minus train label 3','count_8':int((raw['y_train']==8).sum()),'count_3':int((raw['y_train']==3).sum()),'direction_norm':float(direction.norm()),'same_norm_random_control':float(rr.norm()),'alpha':alpha.tolist(),'display_selection':'first test source row of each digit; all ten shown'},
      'information':information_example(),'joint':joint_example(),'vae_gradient':gradient_example(),'elapsed_seconds':time.perf_counter()-start}
    (ROOT/'results'/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'completed':True,'test':results['test'],'elapsed_seconds':results['elapsed_seconds']}),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--seed',type=int,default=20170512)
    a=ap.parse_args();main(a.steps,a.seed)
