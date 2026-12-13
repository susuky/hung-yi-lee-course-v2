"""Small, explicit calculations accompanying the 2023 HW8 real-data experiment."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch import nn
from ml2023_hw08_train import FCAutoencoder

class SampleCNN(nn.Module):
    """Architecture visible at 21:08 in Djaq835D4AE."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,12,4,2,1),nn.ReLU(),
            nn.Conv2d(12,24,4,2,1),nn.ReLU(),nn.Conv2d(24,48,4,2,1),nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(48,24,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(24,12,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(12,3,4,2,1),nn.Tanh())
    def forward(self,x):
        return self.decoder(self.encoder(x))

def roc_example():
    scores = np.array([11383,256676,862365,152435,848171],dtype=float)
    labels = np.array([0,1,1,0,0])
    order = np.argsort(-scores)
    fp, tp = 0, 0
    rows, points = [], [[0.0,0.0]]
    for i in order:
        tp += int(labels[i] == 1)
        fp += int(labels[i] == 0)
        points.append([fp/3,tp/2])
        rows.append(dict(id=int(i),score=int(scores[i]),label=int(labels[i]),
                         fp=fp,tp=tp,fpr=fp/3,tpr=tp/2))
    pair_wins = int(sum(a>b for a in scores[labels==1] for b in scores[labels==0]))
    p = np.array(points)
    area = float(np.sum(np.diff(p[:,0])*(p[1:,1]+p[:-1,1])/2))
    return dict(rows=rows,points=points,area=area,positive_negative_pairs=6,
                pair_wins=pair_wins,pair_auc=pair_wins/6,
                source_note="HW08 slide14 reverses ID/score/label columns but retains descending-threshold rates.")

def likelihood_examples():
    residuals = np.array([[.1,1.0],[.5,.2]],dtype=float)
    std = np.array([.1,1.0])
    nll = .5*np.sum(np.log(2*np.pi*std**2)+(residuals/std)**2,axis=1)
    densities = np.array([[.9,.1],[.4,.4]])
    logp = np.log(densities)
    maximum = logp.max(1)
    logmean = maximum + np.log(np.exp(logp-maximum[:,None]).mean(1))
    return dict(residuals=residuals.tolist(),std=std.tolist(),
        mse=np.mean(residuals**2,axis=1).tolist(),
        standardized_squared_sum=np.sum((residuals/std)**2,axis=1).tolist(),
        gaussian_nll=nll.tolist(),gaussian_density=np.exp(-nll).tolist(),
        density_at_mean=float(1/(2*np.pi*np.prod(std))),
        mc_density_values=densities.tolist(),mc_mean_density=densities.mean(1).tolist(),
        mc_negative_log_mean_density=(-logmean).tolist(),
        mc_mean_negative_log_density=(-logp.mean(1)).tolist(),
        paper_definition="Algorithm4 p9 averages density values; p8 expected log likelihood is a distinct aggregation.")

def parameter_and_shape():
    fc, cnn = FCAutoencoder(3), SampleCNN()
    with torch.inference_mode():
        a = cnn.encoder(torch.zeros(2,3,64,64))
        b = cnn.decoder(a)
    dimensions = [12288,128,64,12,3,12,64,128,12288]
    fc_counts = [(i+1)*j for i,j in zip(dimensions,dimensions[1:])]
    return dict(fc_layers=dimensions,fc_layer_parameters=fc_counts,
        fc_total_parameters=sum(p.numel() for p in fc.parameters()),
        cnn_total_parameters=sum(p.numel() for p in cnn.parameters()),
        cnn_encoded_shape=list(a.shape),cnn_decoded_shape=list(b.shape),
        cnn_latent_elements=int(a[0].numel()),
        fc_feature_ratio=12288/3,cnn_feature_ratio=12288/int(a[0].numel()),
        sample_config=dict(epochs=50,batch_size=2000,learning_rate=.001,model_type="vae",
                           source_frame=1339,updates_per_epoch=100000//2000),
        sample_total_updates=50*(100000//2000))

def multi_encoder_example():
    x = np.array([.2,.8])
    e_one = np.array([[1.,0.]])
    e_other = np.array([[0.,1.]])
    duplicate = np.concatenate([e_one,e_one])
    complementary = np.concatenate([e_one,e_other])
    single_reconstruction = np.repeat(e_one@x,2)
    both_reconstruction = complementary@x
    return dict(input=x.tolist(),single_code=(e_one@x).tolist(),
        duplicate_code=(duplicate@x).tolist(),complementary_code=(complementary@x).tolist(),
        duplicate_rank=int(np.linalg.matrix_rank(duplicate)),
        complementary_rank=int(np.linalg.matrix_rank(complementary)),
        single_reconstruction=single_reconstruction.tolist(),
        single_mse=float(np.mean((single_reconstruction-x)**2)),
        complementary_mse=float(np.mean((both_reconstruction-x)**2)),
        concatenating_sample_fc_and_cnn_elements=3+48*8*8)

def palette_example(folder):
    folder = Path(folder)
    palette = np.loadtxt(folder/"colormap.txt",dtype=np.int64)
    codes = np.loadtxt(folder/"pixel_color.txt",dtype=np.int64)
    selected = np.array([0,1,2,20,80,160,240,320,400,480,640,791])
    pictures = palette[codes[selected]].reshape(-1,20,20,3).astype(np.uint8)
    near_red = int(np.argmin(np.sum((palette-np.array([255,0,0]))**2,axis=1)))
    near_blue = int(np.argmin(np.sum((palette-np.array([0,0,255]))**2,axis=1)))
    colors = palette[[near_red,near_blue]].astype(float)
    mean_color = colors.mean(0)
    expected_mse_mean = float(np.mean((colors-mean_color)**2))
    expected_mse_endpoint = float(np.mean((colors-colors[0])**2))
    rng = np.random.default_rng(2016)
    sample_ids = rng.choice([near_red,near_blue],size=1000,p=[.5,.5])
    data = dict(image_count=len(codes),pixels_per_image=codes.shape[1],
        palette_shape=list(palette.shape),code_range=[int(codes.min()),int(codes.max())],
        unique_codes=len(np.unique(codes)),selected_rows=selected.tolist(),
        original_pixels=40*40,cropped_pixels=20*20,
        palette0=palette[0].tolist(),palette2=palette[2].tolist(),
        onehot_elements_per_image=400*len(palette),
        onehot_float32_bytes_per_image=400*len(palette)*4,
        rgb_float32_bytes_per_image=400*3*4,
        index_uint8_bytes_per_image=400,
        color_ids=[near_red,near_blue],colors=colors.tolist(),
        mean_color=mean_color.tolist(),expected_rgb_mse_mean=expected_mse_mean,
        expected_rgb_mse_one_endpoint=expected_mse_endpoint,
        sampled_counts=[int((sample_ids==k).sum()) for k in [near_red,near_blue]])
    return data,pictures,palette.astype(np.uint8)

def run(pokemon_dir,output):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    data = dict(roc=roc_example(),likelihood=likelihood_examples(),
                architecture=parameter_and_shape(),multi_encoder=multi_encoder_example())
    mu, logvar, epsilon = .5, math.log(.25), 2.
    data["vae_parameterization"] = dict(mu=mu,log_variance=logvar,variance=math.exp(logvar),
        std=math.exp(logvar/2),epsilon=epsilon,z=mu+math.exp(logvar/2)*epsilon,
        kl_standard_normal=.5*(mu**2+math.exp(logvar)-1-logvar))
    data["scale"] = dict(image_dimensions=12288,mse=.04,sse=12288*.04,
        l2=math.sqrt(12288*.04),raw_pixel_noise_sigma_at_normalized_015=.15*127.5,
        normalization_of_rgb_34_21_10=(np.array([34.,21.,10.])/127.5-1).tolist(),
        uint8_training_bytes=100000*64*64*3,float32_training_bytes=100000*64*64*3*4,
        batch_example_sizes=[2000,2000,200],batch_example_mse=[.1,.1,.9],
        equal_batch_mean=(.1+.1+.9)/3,per_image_mean=(2000*.1+2000*.1+200*.9)/4200)
    data["palette"],pictures,palette = palette_example(pokemon_dir)
    np.savez_compressed(output/"mechanics-arrays.npz",pokemon=pictures,palette=palette)
    (output/"mechanics.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",
                                        encoding="utf-8")
    return data

if __name__ == "__main__":
    run("sources/data/ml2023-hw08-pokemon2016","experiments/output/ml2023-hw08/default")
