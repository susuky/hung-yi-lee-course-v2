"""Execute the original 2019 mini-WaveNet graph to inspect its mechanics.

Weights are initialized, not trained. This probe measures parameter count,
causality, context support, and the repository's mu-law convention; it reports
no speech-quality or predictive-accuracy result.
"""
from pathlib import Path
import importlib.util,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/statistical-voice-conversion-2019'
def run():
    torch.set_num_threads(2);torch.manual_seed(20261114)
    p=ROOT/'sources/repos/pytorch-wavenet-vocoder-is19/wavenet_vocoder/nets/wavenet.py'
    spec=importlib.util.spec_from_file_location('original_is19_wavenet',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    model=m.WaveNet(n_quantize=256,n_aux=28,n_resch=32,n_skipch=16,
                   dilation_depth=5,dilation_repeat=1,kernel_size=2,upsampling_factor=80)
    model.apply(m.initialize);model.eval()
    x=torch.randint(0,256,(1,240));h=torch.randn(1,28,3)
    with torch.no_grad():
        base=model(x,h)
        xf=x.clone();xf[:,160:]=(xf[:,160:]+17)%256
        later_x=model(xf,h)
        hf=h.clone();hf[:,:,2]+=1
        later_h=model(x,hf)
    onehot=torch.nn.functional.one_hot(x,256).float().transpose(1,2).requires_grad_(True)
    state=model.causal(onehot);aux=model.upsampling(h);skips=[]
    for k in range(5):
        state,skip=model._residual_forward(state,aux,model.dil_sigmoid[k],model.dil_tanh[k],
            model.aux_1x1_sigmoid[k],model.aux_1x1_tanh[k],model.skip_1x1[k],model.res_1x1[k])
        skips.append(skip)
    out=model._postprocess(sum(skips));out[0,159].sum().backward()
    strength=onehot.grad.abs().sum(dim=1)[0].numpy()
    support=np.flatnonzero(strength>0)
    values=np.array([-1.,-.1,-.01,0.,.01,.1,1.])
    codes=m.encode_mu_law(values);decoded=m.decode_mu_law(codes)
    np.savez_compressed(OUT/'original-wavenet-mechanism.npz',
       inputs=x.numpy(),auxiliary=h.numpy(),base_logits=base.numpy(),
       later_input_logits=later_x.numpy(),later_auxiliary_logits=later_h.numpy(),
       input_gradient_strength=strength,codes=codes,decoded=decoded)
    torch.save(model.state_dict(),OUT/'original-wavenet-initial-mechanism.pt')
    result=dict(initialized_not_trained=True,seed=20261114,
       configuration=dict(n_quantize=256,n_aux=28,n_resch=32,n_skipch=16,
             dilation_depth=5,dilation_repeat=1,kernel_size=2,upsampling_factor=80),
       parameter_count=sum(p.numel() for p in model.parameters()),
       original_receptive_field_property=model.receptive_field,
       target_output_index=159,nonzero_gradient_input_indices=support.tolist(),
       actual_input_support_count=len(support),
       extra_causal_layer_note='The property counts the residual stack; the separate kernel-2 preprocessing convolution contributes one extra input position.',
       past_logits_change_after_future_input_edit=float((base[:,:160]-later_x[:,:160]).abs().max()),
       past_logits_change_after_future_auxiliary_edit=float((base[:,:160]-later_h[:,:160]).abs().max()),
       later_logits_change_after_input_edit=float((base[:,160:]-later_x[:,160:]).abs().max()),
       mu_law_input=values.tolist(),mu_law_codes=codes.tolist(),repository_decoded=decoded.tolist(),
       repository_decoder_equation='f=(code-0.5)/255*2-1; sign(f)/255*((256**abs(f))-1)',
       standard_endpoint_decoder_note='The separate analytic mu-law example uses f=2*code/255-1; this original repository shifts by half a code bin.')
    (OUT/'original-wavenet-mechanism.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':run()
