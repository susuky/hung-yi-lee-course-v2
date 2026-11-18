"""Reproduce CNN lecture numbers and follow one filter through backward.
Run: python experiments/math_cnn_examples.py
Requires NumPy and CPU PyTorch. All examples use float64 and at most 2 threads.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(20211110)
OUT = Path(__file__).resolve().parent / "output" / "math-cnn"
OUT.mkdir(parents=True, exist_ok=True)
checks = []

def array(x):
    return np.asarray(x, dtype=np.float64)

def serial(x):
    if isinstance(x, torch.Tensor):
        return serial(x.detach().cpu().numpy())
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [serial(v) for v in x]
    return x

def check(name, got, expected, atol=1e-10):
    a, b = array(serial(got)), array(serial(expected))
    if a.shape != b.shape:
        raise AssertionError((name, a.shape, b.shape))
    error = float(np.max(np.abs(a-b))) if a.size else 0.0
    if error > atol or not np.isfinite(a).all():
        raise AssertionError((name, error, atol))
    checks.append({"name": name, "max_abs_error": error, "tolerance": atol})

def pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)

def out_length(n, k, stride=1, padding=0, dilation=1):
    effective = dilation*(k-1)+1
    if n+2*padding < effective:
        raise ValueError("No complete window fits")
    return (n+2*padding-effective)//stride+1

def conv_chw(x, w, bias=None, stride=1, padding=0, dilation=1):
    """Manual cross-correlation: x[Cin,H,W], w[Cout,Cin,Kh,Kw]."""
    x, w = array(x), array(w)
    sh, sw = pair(stride); ph, pw = pair(padding); dh, dw = pair(dilation)
    co, ci, kh, kw = w.shape
    assert ci == x.shape[0]
    oh = out_length(x.shape[1], kh, sh, ph, dh)
    ow = out_length(x.shape[2], kw, sw, pw, dw)
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)))
    b = np.zeros(co) if bias is None else array(bias)
    y = np.zeros((co, oh, ow))
    for o in range(co):
        for i in range(oh):
            for j in range(ow):
                patch = xp[:, i*sh:i*sh+dh*(kh-1)+1:dh,
                           j*sw:j*sw+dw*(kw-1)+1:dw]
                y[o, i, j] = (patch*w[o]).sum()+b[o]
    return y

def torch_conv(x, w, bias=None, **kwargs):
    b = None if bias is None else torch.tensor(array(bias))
    return F.conv2d(torch.tensor(array(x))[None],
                    torch.tensor(array(w)), b, **kwargs)[0]

def backward_single(x, w, upstream):
    """One channel, stride 1, valid; sum every use of a shared coefficient."""
    dx = np.zeros_like(x); dw = np.zeros_like(w)
    for i in range(upstream.shape[0]):
        for j in range(upstream.shape[1]):
            dw += upstream[i, j]*x[i:i+w.shape[0], j:j+w.shape[1]]
            dx[i:i+w.shape[0], j:j+w.shape[1]] += upstream[i, j]*w
    return dx, dw, float(upstream.sum())

def central_difference(fn, x, eps=1e-6):
    x = x.copy(); grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old+eps; plus = fn(x)
        x[idx] = old-eps; minus = fn(x)
        x[idx] = old
        grad[idx] = (plus-minus)/(2*eps)
    return grad

def circular_conv1(x, k, stride=1):
    xt = torch.tensor(array(x))[None, None]
    kt = torch.tensor(array(k))[None, None]
    return F.conv1d(F.pad(xt, (1, 1), mode="circular"), kt,
                    stride=stride)[0, 0].numpy()

results = {
    "environment": {"torch": torch.__version__, "numpy": np.__version__,
                    "dtype": "float64", "threads": torch.get_num_threads(),
                    "seed": 20211110},
    "source": {"video_id": "OP5HcXJg2Aw",
               "pdf": "sources/pdf/ml2021-cnn-v4.pdf",
               "lecture_matrix_pages": [18, 19, 20, 28, 29]},
}
# 1. Exact 6x6 image and two filters from the lecture.
image6 = array([[1,0,0,0,0,1], [0,1,0,0,1,0], [0,0,1,1,0,0],
                [1,0,0,0,1,0], [0,1,0,0,1,0], [0,0,1,0,1,0]])
diagonal = 2*np.eye(3)-np.ones((3,3))
vertical = np.tile(array([-1,1,-1]), (3,1))
filters = np.stack([diagonal, vertical])[:, None]
feature = conv_chw(image6[None], filters)
expected = array([[[3,-1,-3,-1],[-3,1,0,-3],[-3,-3,0,1],[3,-2,-2,-1]],
                  [[-1,-1,-1,-1],[-1,-1,-2,1],[-1,-1,-2,1],[-1,0,-4,3]]])
check("lecture two feature maps", feature, expected)
check("lecture manual versus Torch", feature, torch_conv(image6[None], filters))
results["lecture_filters"] = {
    "input": image6, "filters": filters[:,0], "bias": [0,0],
    "output": feature, "first_three_diagonal_outputs": feature[0,0,:3],
    "left_top_patch": image6[:3,:3], "second_patch": image6[:3,1:4],
    "relu_output": np.maximum(feature,0),
}
# 2. An asymmetric filter makes the cross-correlation convention visible.
x = array([[1,2,0],[0,1,3],[2,0,1]])
w = array([[1,-1],[2,0]])
b = 0.5
y = conv_chw(x[None],w[None,None],[b])[0]
y_flipped = conv_chw(x[None],w[::-1,::-1][None,None],[b])[0]
check("asymmetric forward",y,[[-.5,4.5],[3.5,-1.5]])
results["cross_correlation"] = {
    "input":x,"filter":w,"bias":b,"output":y,
    "rotated_filter":w[::-1,::-1],"output_with_180_degree_flip":y_flipped,
}
# 3. Same output grid, three different connection constraints.
h, width, ci, co, k = 32,32,3,16,3
positions = h*width
counts = {
    "lecture_fc_30000_to_1000_weights": 30000*1000,
    "lecture_fc_with_bias": (30000+1)*1000,
    "comparison_input_shape_CHW": [ci,h,width],
    "comparison_output_shape_CHW": [co,h,width],
    "fully_connected_with_bias": (ci*h*width+1)*(co*h*width),
    "local_unshared_with_bias": (ci*k*k+1)*co*positions,
    "convolution_with_bias": (ci*k*k+1)*co,
    "unshared_to_shared_ratio": positions,
    "lecture_3_to_32_3x3_with_bias": (3*3*3+1)*32,
    "first_alpha_go_shaped_weights_only": 48*5*5*192,
}
check("Conv2d parameter count",sum(p.numel() for p in nn.Conv2d(3,16,3,padding=1).parameters()),448)
check("local sharing ratio",counts["local_unshared_with_bias"]/counts["convolution_with_bias"],1024)
results["parameter_counts"] = counts
# 4. Stride, symmetric padding, dilation, and rectangular kernels.
shape_specs = [
    {"input_hw":[6,6],"kernel":[3,3],"stride":[1,1],"padding":[0,0],"dilation":[1,1]},
    {"input_hw":[6,6],"kernel":[3,3],"stride":[1,1],"padding":[1,1],"dilation":[1,1]},
    {"input_hw":[6,6],"kernel":[3,3],"stride":[2,2],"padding":[1,1],"dilation":[1,1]},
    {"input_hw":[7,7],"kernel":[3,3],"stride":[1,1],"padding":[0,0],"dilation":[2,2]},
    {"input_hw":[7,8],"kernel":[3,2],"stride":[2,3],"padding":[1,0],"dilation":[2,1]},
]
for i, spec in enumerate(shape_specs):
    shape = [out_length(n,k,s,p,d) for n,k,s,p,d in zip(
        spec["input_hw"],spec["kernel"],spec["stride"],spec["padding"],spec["dilation"])]
    xx = np.arange(2*math.prod(spec["input_hw"]),dtype=float).reshape(2,*spec["input_hw"])/20
    ww = np.arange(3*2*math.prod(spec["kernel"]),dtype=float).reshape(3,2,*spec["kernel"])/20
    kw = {key:tuple(spec[key]) for key in ["stride","padding","dilation"]}
    manual = conv_chw(xx,ww,**kw)
    actual = torch_conv(xx,ww,**kw)
    check(f"shape setting {i}",list(actual.shape[-2:]),shape)
    check(f"dilated/strided values {i}",manual,actual,atol=1e-9)
    spec["output_hw"] = shape
results["output_shapes"] = shape_specs
# 5. A filter sums over all input channels before adding its one bias.
rgb = array([[[1,2],[3,4]],[[0,1],[0,1]],[[2,0],[0,2]]])
wrgb = array([[[[1,0],[0,1]],[[2,2],[2,2]],[[-1,-1],[-1,-1]]],
              [[[0,0],[0,0]],[[0,1],[0,1]],[[1,0],[0,1]]]])
brgb = array([.5,-1])
channel_contributions = (wrgb*rgb[None]).sum(axis=(2,3))
yrgb = conv_chw(rgb,wrgb,brgb)
check("RGB channel sum",yrgb[:,0,0],[5.5,5])
check("RGB Torch",yrgb,torch_conv(rgb,wrgb,brgb))
results["channels"] = {
    "input":rgb,"weights":wrgb,"bias":brgb,"per_channel_sums":channel_contributions,
    "output":yrgb,"weight_shape":list(wrgb.shape),"parameters_with_bias":wrgb.size+brgb.size,
}
# 6. 1x1 convolution mixes channels independently at every spatial location.
wp = array([[1,2,-1],[0,-1,.5]])
bp = array([.5,-1])
yp = conv_chw(rgb,wp[:,:,None,None],bp)
direct = np.einsum("oc,chw->ohw",wp,rgb)+bp[:,None,None]
check("1x1 is channel projection",yp,direct)
results["pointwise"] = {"input":rgb,"weight_rows":wp,"bias":bp,"output":yp,
                        "parameters":wp.size+bp.size}
# 7. Flatten each patch into a row; one matrix multiply handles all filters.
patch_rows = np.stack([image6[i:i+3,j:j+3].reshape(-1)
                       for i in range(4) for j in range(4)])
w_rows = filters.reshape(2,9)
matrix_out = patch_rows@w_rows.T
check("patch rows multiplication",matrix_out.T.reshape(2,4,4),feature)
unfold = F.unfold(torch.tensor(image6)[None,None],kernel_size=3)[0].T
check("Torch unfold row order",unfold,patch_rows)
results["patch_matrix"] = {
    "patch_rows_shape":list(patch_rows.shape),"first_two_patch_rows":patch_rows[:2],
    "filter_rows":w_rows,"matrix_output_shape":list(matrix_out.shape),
    "matrix_output_first_four":matrix_out[:4],"matches_feature_maps":True,
}
# 8. Receptive-field span and actual nonzero influence.
rf_x = torch.ones((1,1,5,5),requires_grad=True)
ones3 = torch.ones((1,1,3,3))
rf_y = F.conv2d(F.conv2d(rf_x,ones3),ones3)
rf_y.sum().backward()
triangle = array([1,2,3,2,1])
influence = np.outer(triangle,triangle)
check("two 3x3 influence",rf_x.grad[0,0],influence)
r,j = 1,1
rf_steps=[]
for name,k,s,d in [("conv3",3,1,1),("pool2",2,2,1),("conv3",3,1,1)]:
    r += d*(k-1)*j
    j *= s
    rf_steps.append({"layer":name,"kernel":k,"stride":s,"dilation":d,"span":r,"jump":j})
probe = torch.ones((1,1,10,10),requires_grad=True)
out = F.conv2d(F.avg_pool2d(F.conv2d(probe,ones3),2),ones3)[0,0,0,0]
out.backward()
nz = torch.nonzero(probe.grad[0,0])
check("conv pool conv active count",len(nz),64)
check("conv pool conv bounds",torch.stack([nz.min(0).values,nz.max(0).values]),[[0,0],[7,7]])
results["receptive_field"] = {
    "two_conv3_span":5,"two_conv3_input_gradient":influence,
    "gradient_normalized_to_sum_one":influence/influence.sum(),
    "conv_pool_conv":rf_steps,"conv_pool_conv_nonzero_count":len(nz),
    "conv_pool_conv_bounds_inclusive":[[0,0],[7,7]],
    "dilated3_d2_span":5,"dilated3_d2_sample_count":9,
}
# 9. Backprop accumulates all uses of each shared filter coefficient.
g = array([[1,2],[3,4]])
dx,dw,db = backward_single(x,w,g)
xt = torch.tensor(x[None,None],requires_grad=True)
wt = torch.tensor(w[None,None],requires_grad=True)
bt = torch.tensor([b],requires_grad=True)
yt = F.conv2d(xt,wt,bt)
linear_loss = (yt*torch.tensor(g)[None,None]).sum()
linear_loss.backward()
check("shared filter dw hand",dw,[[9,17],[8,11]])
check("overlap input dx hand",dx,[[1,1,-2],[5,5,-4],[6,8,0]])
check("bias db hand",db,10)
check("shared filter dw Torch",dw,wt.grad[0,0])
check("overlap dx Torch",dx,xt.grad[0,0])
check("bias db Torch",db,bt.grad[0])
fn_w = lambda ww: float((conv_chw(x[None],ww[None,None],[b])[0]*g).sum())
fn_x = lambda xx: float((conv_chw(xx[None],w[None,None],[b])[0]*g).sum())
fdw = central_difference(fn_w,w)
fdx = central_difference(fn_x,x)
check("filter central difference",dw,fdw,atol=2e-8)
check("input central difference",dx,fdx,atol=2e-8)
results["shared_gradient"] = {
    "input":x,"filter":w,"bias":b,"output":y,"upstream":g,
    "linear_scalar_loss":float(linear_loss.detach()),"d_filter":dw,"d_input":dx,"d_bias":db,
    "d_w00_terms":[1*1,2*2,3*0,4*1],
    "d_x11_terms":[1*0,2*2,3*(-1),4*1],
    "finite_difference_filter_error":float(abs(dw-fdw).max()),
    "finite_difference_input_error":float(abs(dx-fdx).max()),
}
# 10. One SGD step learns the filter rather than replacing it by a hand-set rule.
target = array([[1,0],[2,-1]])
residual = y-target
_,dw_train,db_train = backward_single(x,w,residual)
before = float(.5*(residual**2).sum())
rate=.01
new_w = w-rate*dw_train; new_b=b-rate*db_train
new_y=conv_chw(x[None],new_w[None,None],[new_b])[0]
after=float(.5*((new_y-target)**2).sum())
check("squared loss initial",before,12.5)
check("squared loss gradient",dw_train,[[7,-3],[7.5,11.5]])
assert after < before
checks.append({"name":"SGD reduces this squared loss","before":before,"after":after})
results["sgd_step"] = {
    "target":target,"loss_definition":"0.5 * sum((output-target)^2)",
    "residual":residual,"d_filter":dw_train,"d_bias":db_train,"learning_rate":rate,
    "updated_filter":new_w,"updated_bias":new_b,"updated_output":new_y,
    "loss_before":before,"loss_after":after,
}
# 11. Pool each feature map separately; compare max and average gradients.
lecture_pool = F.max_pool2d(torch.tensor(feature)[None],2)[0]
check("lecture max pools",lecture_pool,[[[3,0],[3,1]],[[-1,1],[0,3]]])
pool_x = torch.tensor([[[[1.,3.],[2.,0.]]]],requires_grad=True)
max_y = F.max_pool2d(pool_x,2)
(max_y*8).sum().backward()
max_grad = pool_x.grad.detach().clone()
pool_x.grad = None
avg_y = F.avg_pool2d(pool_x,2)
(avg_y*8).sum().backward()
avg_grad = pool_x.grad.detach().clone()
check("unique max gradient",max_grad,[[[[0,8],[0,0]]]])
check("average gradient",avg_grad,[[[[2,2],[2,2]]]])
pool_shifts=[]
for values in [[3,0,0,0],[0,3,0,0],[0,0,3,0]]:
    yy=F.max_pool1d(torch.tensor(array(values))[None,None],2)[0,0]
    pool_shifts.append({"input":values,"pooled":yy})
results["pooling"] = {
    "lecture_raw_feature_pool":lecture_pool,"pool_input":[[1,3],[2,0]],
    "max_output":float(max_y),"average_output":float(avg_y),"upstream":8,
    "max_input_gradient":max_grad[0,0],"average_input_gradient":avg_grad[0,0],
    "max_shift_across_windows":pool_shifts,
}
# 12. Translation with circular boundaries; zero-padding isolates edge effects.
signal = array([0,1,2,4,1,0,3,2])
kernel = array([1,-1,2])
base = circular_conv1(signal,kernel)
translated = circular_conv1(np.roll(signal,1),kernel)
check("circular stride1 shift equivariance",translated,np.roll(base,1))
zx = torch.tensor([[[1.,2.,3.,4.]]])
zk = torch.ones((1,1,3))
zero_base = F.conv1d(zx,zk,padding=1)[0,0]
zero_shifted_x = torch.tensor([[[0.,1.,2.,3.]]])
zero_conv_shift = F.conv1d(zero_shifted_x,zk,padding=1)[0,0]
shift_zero_conv = torch.cat([torch.zeros(1),zero_base[:-1]])
check("zero pad interior agrees",zero_conv_shift[1:3],shift_zero_conv[1:3])
results["translation"] = {
    "circular_input":signal,"kernel":kernel,"base_output":base,
    "shift_input_then_conv":translated,"conv_then_shift":np.roll(base,1),
    "zero_pad_input":[1,2,3,4],"zero_pad_kernel":[1,1,1],
    "zero_pad_base":zero_base,"shift_input_then_zero_conv":zero_conv_shift,
    "zero_conv_then_zero_shift":shift_zero_conv,
    "boundary_difference":zero_conv_shift-shift_zero_conv,
}
# 13. Stride 2 changes the sampling phase for a one-pixel input shift.
strided = circular_conv1(signal,kernel,stride=2)
shift1 = circular_conv1(np.roll(signal,1),kernel,stride=2)
shift2 = circular_conv1(np.roll(signal,2),kernel,stride=2)
check("stride2 shift2 equals one output step",shift2,np.roll(strided,1))
best_shift_error = min(float(abs(shift1-np.roll(strided,j)).max())
                       for j in range(len(strided)))
assert best_shift_error > 0
checks.append({"name":"one input step changes stride2 phase","best_output_roll_max_error":best_shift_error})
results["stride_phase"] = {
    "input":signal,"kernel":kernel,"stride":2,"original":strided,
    "input_shift1":shift1,"input_shift2":shift2,"output_shift1":np.roll(strided,1),
    "best_integer_output_shift_error_for_input_shift1":best_shift_error,
}
# 14. The final aggregation decides whether a shifted feature changes its score.
activated=np.maximum(base,0); activated_shift=np.maximum(translated,0)
readout=np.arange(1,len(base)+1,dtype=float)
check("global average circular invariance",activated.mean(),activated_shift.mean())
results["aggregation"] = {
    "feature":activated,"shifted_feature":activated_shift,
    "global_average":float(activated.mean()),
    "shifted_global_average":float(activated_shift.mean()),
    "flatten_readout_weights":readout,"flatten_score":float(readout@activated),
    "shifted_flatten_score":float(readout@activated_shift),
}
# 15. Fixed filters give different responses to rotation and enlarged strokes.
diag_patch=np.eye(3)
rotated=np.rot90(diag_patch).copy()
original_response=float((diagonal*diag_patch).sum())
rotated_response=float((diagonal*rotated).sum())
joint_rotated_response=float((np.rot90(diagonal)*rotated).sum())
line=np.tile(array([0,1,0]),(3,1))
scaled=np.repeat(np.repeat(line,2,axis=0),2,axis=1)
scaled_map=conv_chw(scaled[None],vertical[None,None])[0]
check("diagonal response",original_response,3)
check("90 degree response",rotated_response,-1)
check("rotate filter too",joint_rotated_response,3)
check("enlarged vertical stroke best response",scaled_map.max(),0)
results["rotation_scale"] = {
    "diagonal_patch":diag_patch,"rotated_patch":rotated,
    "diagonal_filter":diagonal,"original_response":original_response,
    "rotated_patch_response":rotated_response,"rotate_filter_and_patch_response":joint_rotated_response,
    "vertical_patch":line,"vertical_filter":vertical,"vertical_response":float((vertical*line).sum()),
    "enlarged_2x_patch":scaled,"enlarged_response_map":scaled_map,
    "enlarged_max_response":float(scaled_map.max()),
}
# 16. Run a full small classifier and account for every learned parameter.
class SmallCNN(nn.Module):
    def __init__(self, global_average=False):
        super().__init__()
        self.conv1=nn.Conv2d(3,16,3,padding=1)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.global_average=global_average
        self.head=nn.Linear(32 if global_average else 32*8*8,10)
    def forward(self,x):
        first=F.max_pool2d(F.relu(self.conv1(x)),2)
        second=F.max_pool2d(F.relu(self.conv2(first)),2)
        pooled=second.mean(dim=(2,3)) if self.global_average else second.flatten(1)
        return self.head(pooled), first, second, pooled
cnn=SmallCNN()
gap=SmallCNN(global_average=True)
sample=torch.randn(2,3,32,32)
logits, first, second, flat=cnn(sample)
gap_logits,_,_,gap_feature=gap(sample)
per_layer={name:sum(p.numel() for p in module.parameters())
           for name,module in [("conv1",cnn.conv1),("conv2",cnn.conv2),("head",cnn.head)]}
check("classifier parameter total",sum(per_layer.values()),25578)
check("GAP classifier parameter total",sum(p.numel() for p in gap.parameters()),5418)
check("classifier output shape",list(logits.shape),[2,10])
check("GAP classifier output shape",list(gap_logits.shape),[2,10])
classification_loss=F.cross_entropy(logits,torch.tensor([1,7]))
classification_loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in cnn.parameters())
results["classifier"] = {
    "input_shape":list(sample.shape),"after_conv1_relu_pool":list(first.shape),
    "after_conv2_relu_pool":list(second.shape),"flatten_shape":list(flat.shape),
    "logits_shape":list(logits.shape),"per_layer_parameters":per_layer,
    "total_parameters":sum(per_layer.values()),
    "gap_feature_shape":list(gap_feature.shape),"gap_head_parameters":sum(p.numel() for p in gap.head.parameters()),
    "gap_total_parameters":sum(p.numel() for p in gap.parameters()),
    "macs_per_image_no_bias_pool_activation":[32*32*16*27,16*16*32*144,2048*10],
    "one_random_batch_cross_entropy":float(classification_loss.detach()),
    "gradient_norms":{name:float(p.grad.norm()) for name,p in cnn.named_parameters()},
}
results["checks"]=checks
results["group_count"]=16
results["all_checks_passed"]=True
(OUT/"results.json").write_text(json.dumps(serial(results),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"groups":16,"checks":len(checks),"status":"passed",
                  "output":str(OUT/"results.json"),
                  "gradient_fd_max":max(results["shared_gradient"]["finite_difference_filter_error"],
                                        results["shared_gradient"]["finite_difference_input_error"]),
                  "sgd_loss":[before,after]},ensure_ascii=False))
