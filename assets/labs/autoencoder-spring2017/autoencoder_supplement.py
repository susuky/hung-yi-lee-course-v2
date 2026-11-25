"""2017 Autoencoder: four small worked examples.

Run: python autoencoder_supplement.py --output OUTPUT_DIRECTORY
The examples use hand-set values; the MNIST training remains in
experiments/autoencoder-2016. All figures read the returned parameters.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def semantic_mapping(matrix=None, tokens=("car", "automobile", "banana")):
    if matrix is None:
        matrix = [[1., .9, 0.], [0., .1, 1.]]
    matrix = np.asarray(matrix, dtype=np.float64)
    bows = np.eye(len(tokens), dtype=np.float64)
    codes = bows @ matrix.T
    def cosine(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {
        "description": "A hand-set linear representation, used to inspect what cosine measures.",
        "tokens": list(tokens), "encoder_matrix": matrix.tolist(),
        "bow_vectors": bows.tolist(), "codes": codes.tolist(),
        "query_index": 0, "candidate_indices": list(range(1, len(tokens))),
        "bow_cosines": [cosine(bows[0], row) for row in bows[1:]],
        "code_cosines": [cosine(codes[0], row) for row in codes[1:]],
    }


def gaussian_denoising(mu=1., signal_variance=4., noise_variance=1., observed=3.,
                       second_mu=-1., second_signal_variance=.25):
    contexts = []
    for name, mean, variance in [("A", mu, signal_variance),
                                  ("B", second_mu, second_signal_variance)]:
        coefficient = variance / (variance + noise_variance)
        posterior_mean = mean + coefficient * (observed - mean)
        posterior_variance = variance * noise_variance / (variance + noise_variance)
        contexts.append({
            "name": name, "prior_mean": float(mean),
            "clean_variance": float(variance), "noise_variance": float(noise_variance),
            "observed_noisy_value": float(observed),
            "regression_coefficient_v": float(coefficient),
            "posterior_mean": float(posterior_mean),
            "posterior_variance": float(posterior_variance),
            "risk_return_observation": float(noise_variance),
            "risk_return_prior_mean": float(variance),
            "risk_posterior_mean": float(coefficient**2 * noise_variance
                                         + (1-coefficient)**2 * variance),
            "derivative_wrt_noisy_value": float(coefficient),
            "derivative_wrt_prior_mean": float(1-coefficient),
        })
    return {
        "assumptions": "z~N(mu, clean_variance); n~N(0, noise_variance); z and n independent; observed=z+n.",
        "risk_scope": "Expected squared error over the joint clean/noise distribution for each fixed prior context.",
        "contexts": contexts,
    }


def normalization_example(clean_pre=(2., 6.), reconstructed_pre=(2.4, 5.2)):
    clean = np.asarray(clean_pre, dtype=np.float64)
    reconstruction = np.asarray(reconstructed_pre, dtype=np.float64)
    mean = clean.mean()
    variance = ((clean-mean)**2).mean()
    std = np.sqrt(variance)
    z = (clean-mean)/std
    zhat_bn = (reconstruction-mean)/std
    raw_squared_errors = (reconstruction-clean)**2
    normalized_squared_errors = (zhat_bn-z)**2
    return {
        "clean_pre": clean.tolist(), "reconstructed_pre": reconstruction.tolist(),
        "batch_size": int(len(clean)), "clean_batch_mean": float(mean),
        "clean_batch_variance": float(variance), "clean_batch_std": float(std),
        "z_clean_normalized": z.tolist(), "zhat_normalized_with_clean_statistics": zhat_bn.tolist(),
        "raw_squared_errors": raw_squared_errors.tolist(),
        "normalized_squared_errors": normalized_squared_errors.tolist(),
        "raw_mse": float(raw_squared_errors.mean()),
        "normalized_mse": float(normalized_squared_errors.mean()),
        "scaled_raw_mse": float(raw_squared_errors.mean()/variance),
        "partial_wrt_reconstructed_pre": (2*(reconstruction-clean)/(len(clean)*variance)).tolist(),
        "gradient_scope": "Local derivative with clean values, mean, and variance held fixed.",
    }


def combined_loss(clean_inputs=((0., 1.), (1., 0.)),
                  reconstructed_inputs=((.1, .8), (.7, .2)),
                  clean_hidden_pre=(2., 6.), reconstructed_hidden_pre=(2.4, 5.2),
                  labeled_class_probabilities=(.8, .2), labeled_index=0, target_class=0,
                  lambda_input=2., lambda_hidden=.5):
    clean = np.asarray(clean_inputs, dtype=np.float64)
    reconstruction = np.asarray(reconstructed_inputs, dtype=np.float64)
    probabilities = np.asarray(labeled_class_probabilities, dtype=np.float64)
    batch_size, input_width = clean.shape
    squared = (reconstruction-clean)**2
    input_mse = squared.mean()
    hidden = normalization_example(clean_hidden_pre, reconstructed_hidden_pre)
    ce = -np.log(probabilities[target_class])
    weights = [float(ce), float(lambda_input*input_mse),
               float(lambda_hidden*hidden['normalized_mse'])]
    logits_gradient = np.zeros((batch_size, len(probabilities)), dtype=np.float64)
    logits_gradient[labeled_index] = probabilities
    logits_gradient[labeled_index, target_class] -= 1.
    return {
        "batch_size": int(batch_size), "labeled_count": 1,
        "input_width": int(input_width), "hidden_width": 1,
        "labeled_index": int(labeled_index), "target_class": int(target_class),
        "labeled_mask": [i == labeled_index for i in range(batch_size)],
        "clean_inputs": clean.tolist(), "reconstructed_inputs": reconstruction.tolist(),
        "input_squared_errors": squared.tolist(), "input_mse": float(input_mse),
        "hidden": hidden,
        "labeled_class_probabilities": probabilities.tolist(),
        "lambda_input": float(lambda_input), "lambda_hidden": float(lambda_hidden),
        "supervised_ce": float(ce), "input_denoising_cost": weights[1],
        "hidden_denoising_cost": weights[2], "total_cost": float(sum(weights)),
        "partial_input_reconstruction": (2*lambda_input*(reconstruction-clean)
                                           /(batch_size*input_width)).tolist(),
        "partial_hidden_reconstruction": (lambda_hidden*np.asarray(
            hidden['partial_wrt_reconstructed_pre'])).tolist(),
        "partial_supervised_logits": logits_gradient.tolist(),
        "gradient_scope": "Reconstruction partials hold all clean targets/statistics fixed; CE logits partials are for the supervised term only. These are not a whole-network parameter gradient.",
    }


def run_examples(config=None):
    config = {} if config is None else config
    return {
        "metadata": {
            "kind": "fixed worked examples", "year": 2017,
            "training": "The four examples do not train a model. Existing MNIST training is preserved separately.",
            "source": "Ladder arXiv:1507.02672v2 PDF pp. 6-10, Eqs. 1-3; lecture auto.pdf pp. 10-11, 28-29.",
        },
        "semantic": semantic_mapping(**config.get('semantic', {})),
        "gaussian": gaussian_denoising(**config.get('gaussian', {})),
        "normalization": normalization_example(**config.get('normalization', {})),
        "combined": combined_loss(**config.get('combined', {})),
    }


def make_figures(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 160})
    filenames = []
    def save(fig, name):
        fig.savefig(output/name, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        filenames.append(name)
    semantic = results['semantic']
    codes = np.asarray(semantic['codes'])
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), constrained_layout=True)
    for i, (code, name) in enumerate(zip(codes, semantic['tokens'])):
        axes[0].arrow(0, 0, code[0], code[1], width=.005, length_includes_head=True,
                      color=['#126d92','#dd7927','#6b9b3c'][i], alpha=.9)
        axes[0].annotate(name, code, xytext=[(12,-18),(8,10),(12,0)][i],
                         textcoords='offset points')
    bounds = np.vstack([codes, np.zeros((1, codes.shape[1]))])
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    span = np.maximum(high-low, .1)
    axes[0].set(xlim=(low[0]-.25*span[0], high[0]+.4*span[0]),
                ylim=(low[1]-.25*span[1], high[1]+.35*span[1]),
                xlabel='Code 1', ylabel='Code 2', title='Hand-set codes')
    axes[0].set_aspect('equal')
    x = np.arange(len(semantic['candidate_indices']))
    for offset, field, label, color in [(-.18,'bow_cosines','Word coordinates','#9aa5b1'),
                                        (.18,'code_cosines','Code coordinates','#126d92')]:
        bars=axes[1].bar(x+offset,semantic[field],.34,label=label,color=color)
        axes[1].bar_label(bars,fmt='%.6f',padding=4,fontsize=9)
    axes[1].set(xticks=x,xticklabels=[semantic['tokens'][i] for i in semantic['candidate_indices']],
                ylabel='Cosine with query',ylim=(0,1.18),title='Query: '+semantic['tokens'][semantic['query_index']])
    axes[1].legend(loc='upper right',bbox_to_anchor=(1.,.82),framealpha=1)
    save(fig,'01-semantic-cosine.png')

    fig,axes=plt.subplots(1,2,figsize=(11.4,4.1),constrained_layout=True)
    for ax, context in zip(axes, results['gaussian']['contexts']):
        mu, var = context['prior_mean'],context['clean_variance']
        post,post_var=context['posterior_mean'],context['posterior_variance']
        observation=context['observed_noisy_value']
        lo=min(mu-3.5*np.sqrt(var),post-3.5*np.sqrt(post_var),observation-.5)
        hi=max(mu+3.5*np.sqrt(var),post+3.5*np.sqrt(post_var),observation+.5)
        xs=np.linspace(lo,hi,600)
        def density(mean,variance):
            return np.exp(-(xs-mean)**2/(2*variance))/np.sqrt(2*np.pi*variance)
        ax.plot(xs,density(mu,var),label=f'Prior mean={mu:g}, var={var:g}',color='#7e8c97')
        ax.plot(xs,density(post,post_var),label=f'Posterior mean={post:g}, var={post_var:g}',color='#126d92')
        ax.axvline(observation,ls='--',color='#dd7927',label=f'Observed={observation:g}')
        ax.set(xlabel='Clean z',ylabel='Density',title=f"Context {context['name']}: v={context['regression_coefficient_v']:g}")
        ax.set_ylim(0, max(density(mu,var).max(), density(post,post_var).max())*1.45)
        ax.legend(loc='upper right',fontsize=8,framealpha=1)
    save(fig,'02-gaussian-denoising.png')

    normal=results['normalization']
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),constrained_layout=True)
    xs=np.arange(normal['batch_size'])
    for ax,target,pred,title,loss in [
        (axes[0],normal['clean_pre'],normal['reconstructed_pre'],'Before normalization',normal['raw_mse']),
        (axes[1],normal['z_clean_normalized'],normal['zhat_normalized_with_clean_statistics'],
         'Using clean batch statistics',normal['normalized_mse'])]:
        for shift,values,label,color in [(-.18,target,'Clean target','#126d92'),(.18,pred,'Reconstruction','#dd7927')]:
            bars=ax.bar(xs+shift,values,.34,label=label,color=color)
            ax.bar_label(bars,fmt='%.3g',padding=4)
        ax.set(xticks=xs,xticklabels=[f'Sample {i+1}' for i in xs],ylabel='Value',
               title=f'{title}\nMSE = {loss:.6g}')
        ax.margins(y=.25)
        ax.legend(loc='upper left',fontsize=8,framealpha=1)
    fig.suptitle(f"Clean mean={normal['clean_batch_mean']:g}; std={normal['clean_batch_std']:g}")
    save(fig,'03-ladder-normalization.png')

    combined=results['combined']
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),constrained_layout=True)
    terms=[combined['supervised_ce'],combined['input_denoising_cost'],combined['hidden_denoising_cost']]
    bars=axes[0].bar(['Label CE','Input denoising','Hidden denoising'],terms,color=['#126d92','#dd7927','#6b9b3c'])
    axes[0].bar_label(bars,fmt='%.6f',padding=5)
    axes[0].set(ylabel='Weighted cost',title=f"Total cost = {combined['total_cost']:.6f}")
    axes[0].set_ylim(0,max(terms)*1.3)
    grads=np.asarray(combined['partial_input_reconstruction'])
    for j in range(grads.shape[1]):
        xs=np.arange(len(grads))+(j-(grads.shape[1]-1)/2)*.32
        bars=axes[1].bar(xs,grads[:,j],.3,label=f'Input coordinate {j+1}')
        axes[1].bar_label(bars,fmt='%.3g',padding=4)
    axes[1].axhline(0,color='.6',lw=.7)
    axes[1].set(xticks=np.arange(combined['batch_size']),
                xticklabels=[f'Sample {i+1}\n'+('labeled' if label else 'unlabeled')
                             for i,label in enumerate(combined['labeled_mask'])],
                ylabel='Partial derivative w.r.t. reconstruction',title='Both examples contribute to denoising')
    axes[1].margins(y=.35)
    axes[1].legend(loc='upper right',fontsize=8,framealpha=1)
    save(fig,'04-ladder-cost.png')
    return filenames


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    results=run_examples()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    figures=make_figures(results,args.output)
    print(json.dumps({'results':str(args.output/'results.json'),'figures':figures,
                      'total_cost':results['combined']['total_cost']},ensure_ascii=False))

if __name__=='__main__':
    main()
