"""Hand-sized DDPM batch, scaling and a two-component data distribution."""
from pathlib import Path
import json
import math
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-diffusionbase2026"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

# Two examples, two coordinates each. Rows are examples.
x0 = torch.tensor([[1., -1.], [-1., 1.]])
a = torch.tensor([.64, .36])
s, n = a.sqrt().reshape(2, 1), (1-a).sqrt().reshape(2, 1)
epsilon = torch.tensor([[.5, -.5], [1., 0.]])
xt = s*x0 + n*epsilon
W = torch.tensor([[.2, -.1], [.05, .3]], requires_grad=True)
u = torch.tensor([.1, -.2], requires_grad=True)
bias = torch.tensor([.05, .1], requires_grad=True)
prediction = xt@W.T + n*u + bias
error = prediction-epsilon
loss = error.square().mean()
loss.backward()
hand_output_gradient = error.detach()/2
hand_W = hand_output_gradient.T@xt
hand_u = (hand_output_gradient*n).sum(0)
hand_bias = hand_output_gradient.sum(0)
before = {"W": W.detach().tolist(), "u": u.detach().tolist(), "bias": bias.detach().tolist()}
gradients = {"W": W.grad.tolist(), "u": u.grad.tolist(), "bias": bias.grad.tolist()}
gradient_errors = {
    "W": float((W.grad-hand_W).abs().max()),
    "u": float((u.grad-hand_u).abs().max()),
    "bias": float((bias.grad-hand_bias).abs().max()),
}
with torch.no_grad():
    for parameter in (W, u, bias):
        parameter -= .1*parameter.grad
    after_prediction = xt@W.T + n*u + bias
    after_loss = (after_prediction-epsilon).square().mean()
after = {"W": W.tolist(), "u": u.tolist(), "bias": bias.tolist()}
clipped = xt.clamp(-1, 1)
epsilon_after_clip = (clipped-s*x0)/n

# One sample coefficient needs a trailing singleton dimension.
vector = torch.tensor([.8, .6])
wrong_broadcast = vector*x0
right_broadcast = vector[:, None]*x0

# Quantized input values, original 1000-step paper schedule, fixed endpoint pixel.
bytes_ = np.array([0, 64, 128, 255])
scaled = 2*bytes_/255-1
paper_beta = np.linspace(1e-4, .02, 1000)
paper_abar = np.cumprod(1-paper_beta)
terminal_a = float(paper_abar[-1])
data_scale = {
    "bytes": bytes_.tolist(), "scaled": scaled.tolist(),
    "formula": "x = 2*byte/255 - 1",
    "paper_abar_1000": terminal_a,
    "terminal_noise_sd": math.sqrt(1-terminal_a),
    "terminal_mean_for_raw_255": 255*math.sqrt(terminal_a),
    "terminal_mean_for_scaled_1": math.sqrt(terminal_a),
    "reconstruction_error_for_noise_error_point1": -math.sqrt((1-terminal_a)/terminal_a)*.1,
}

# Clean data: c in {-1,+1}, equal weights; x0 | c ~ N(c, 0.25^2).
component_var = .25**2
def mixture_point(x, abar):
    signal, noise = math.sqrt(abar), math.sqrt(1-abar)
    variance = abar*component_var + 1-abar
    log_odds = 2*signal*x/variance
    plus = 1/(1+math.exp(-log_odds))
    mean_class = 2*plus-1
    epsilon_mean = noise/variance*(x-signal*mean_class)
    x0_mean = (x-noise*epsilon_mean)/signal
    component_epsilon = {str(c):noise/variance*(x-signal*c) for c in (-1,1)}
    component_x0 = {str(c):c+signal*component_var/variance*(x-signal*c) for c in (-1,1)}
    return {"x":x,"abar":abar,"component_xt_variance":variance,"log_odds_plus_over_minus":log_odds,
            "probability_plus":plus,"mean_class":mean_class,"epsilon_mean":epsilon_mean,
            "x0_mean":x0_mean,"epsilon_mean_given_class":component_epsilon,
            "x0_mean_given_class":component_x0}

mixture_rows = [mixture_point(.4, a) for a in (.9,.5,.1)]
T = 200
toy_beta = np.linspace(1e-4, .05, T)
toy_abar = np.r_[1., np.cumprod(1-toy_beta)]
schedule = [{"t":t,"beta":float(toy_beta[t-1]),"abar":float(toy_abar[t]),
             "signal_coefficient":math.sqrt(toy_abar[t]),"noise_coefficient":math.sqrt(1-toy_abar[t]),
             "within_component_variance":float(toy_abar[t]*component_var+1-toy_abar[t]),
             "mixture_variance":float(1+component_var*toy_abar[t])}
            for t in (1,20,50,100,150,200)]
result = {
    "settings":{"numpy":np.__version__,"torch":torch.__version__,"dtype":"float64",
                "matrix_convention":"examples in rows; prediction = xt @ W.T + noise_scale * u + bias"},
    "batch":{"x0":x0.tolist(),"abar":a.tolist(),"signal":s.tolist(),"noise":n.tolist(),
             "epsilon":epsilon.tolist(),"xt":xt.tolist(),"prediction":prediction.detach().tolist(),
             "error":error.detach().tolist(),"squared_error":error.detach().square().tolist(),
             "loss_sum":float(error.detach().square().sum()),"loss_mean":float(loss.detach()),
             "output_gradient":hand_output_gradient.tolist(),"parameters_before":before,
             "parameter_gradients":gradients,"gradient_hand_autograd_errors":gradient_errors,
             "learning_rate":.1,"parameters_after":after,"prediction_after":after_prediction.tolist(),
             "loss_after":float(after_loss)},
    "broadcast":{"coefficient_shape":[2],"data_shape":[2,2],"columnwise_product":wrong_broadcast.tolist(),
                 "rowwise_coefficient_shape":[2,1],"rowwise_product":right_broadcast.tolist()},
    "clipping":{"xt":xt.tolist(),"clipped_xt":clipped.tolist(),"epsilon_implied_after_clip":epsilon_after_clip.tolist(),
                "target_difference_mse":float((epsilon_after_clip-epsilon).square().mean())},
    "data_scale":data_scale,
    "mixture":{"means":[-1,1],"weights":[.5,.5],"component_sd":.25,"total_variance":1+component_var,
               "point_examples":mixture_rows,"point_at_zero":mixture_point(0,.5)},
    "toy_schedule":{"T":T,"beta_start":1e-4,"beta_end":.05,"rows":schedule},
}
(OUT/"mechanics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2))
