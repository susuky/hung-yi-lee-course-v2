"""Two worked examples for the 2017 Matrix Factorization recording.

Run: python mf_spring2017_supplement.py --output OUTPUT_DIRECTORY
Source ideas: MF.mp4 09:25-09:56 (PCA link), 18:09-18:38 (low-entropy preference).
The numerical examples are authored here. The existing MovieLens training is preserved.
"""
from pathlib import Path
import argparse,json
import numpy as np

def centered_svd_example(matrix=((1.,0.),(1.,2.)), rank=1):
    x=np.asarray(matrix,dtype=np.float64)
    mean=x.mean(axis=0)
    xc=x-mean
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    # Fix a display sign: the largest-magnitude coordinate of each direction is positive.
    for k in range(len(s)):
        j=np.argmax(np.abs(vt[k]))
        if vt[k,j]<0:u[:,k]*=-1;vt[k]*=-1
    scores=u[:,:rank]*s[:rank]
    directions=vt[:rank].T
    centered_approx=scores@directions.T
    reconstruction=mean+centered_approx
    ru,rs,rvt=np.linalg.svd(x,full_matrices=False)
    raw_approx=(ru[:,:rank]*rs[:rank])@rvt[:rank]
    return {
        'matrix':x.tolist(),'rank':int(rank),'column_mean':mean.tolist(),
        'centered_matrix':xc.tolist(),'centered_singular_values':s.tolist(),
        'pca_scores':scores.tolist(),'pca_directions':directions.tolist(),
        'centered_rank_approximation':centered_approx.tolist(),
        'pca_reconstruction_with_mean':reconstruction.tolist(),
        'centered_sse':float(np.sum((x-reconstruction)**2)),
        'raw_singular_values':rs.tolist(),'raw_rank_approximation':raw_approx.tolist(),
        'raw_sse':float(np.sum((x-raw_approx)**2)),
        'note':'PCA factors the centered matrix and adds the mean back. Raw low-rank MF directly approximates the supplied matrix.'
    }

def entropy(p):
    p=np.asarray(p,dtype=np.float64)
    pos=p>0
    return float(-np.sum(p[pos]*np.log(p[pos])))

def softmax(logits):
    e=np.exp(np.asarray(logits,dtype=np.float64)-np.max(logits))
    return e/e.sum()

def entropy_example(initial_probabilities=(.8,.2),lambda_entropy=.1,learning_rate=1.,
                    comparison_probabilities=((.5,.5),(.8,.2),(.99,.01))):
    p=np.asarray(initial_probabilities,dtype=np.float64)
    logits=np.log(p)
    h=entropy(p)
    gradient=-p*(np.log(p)+h)
    weighted_gradient=lambda_entropy*gradient
    next_logits=logits-learning_rate*weighted_gradient
    next_p=softmax(next_logits)
    comparisons=[{'probabilities':list(row),'entropy':entropy(row),
                  'squared_norm':float(np.sum(np.asarray(row)**2))}
                 for row in comparison_probabilities]
    fd=[]
    for i in range(len(p)):
        d=np.zeros_like(logits);d[i]=1e-6
        fd.append((entropy(softmax(logits+d))-entropy(softmax(logits-d)))/(2e-6))
    uniform=np.full(len(p),1/len(p))
    return {
        'initial_probabilities':p.tolist(),'initial_logits':logits.tolist(),
        'lambda_entropy':float(lambda_entropy),'learning_rate':float(learning_rate),
        'entropy_before':h,'penalty_before':float(lambda_entropy*h),
        'entropy_logit_gradient':gradient.tolist(),'central_difference_gradient':fd,
        'weighted_logit_gradient':weighted_gradient.tolist(),'next_logits':next_logits.tolist(),
        'next_probabilities':next_p.tolist(),'entropy_after':entropy(next_p),
        'penalty_after':float(lambda_entropy*entropy(next_p)),
        'uniform_probabilities':uniform.tolist(),'uniform_entropy':entropy(uniform),
        'uniform_logit_gradient':(-uniform*(np.log(uniform)+entropy(uniform))).tolist(),
        'comparisons':comparisons,
        'update_scope':'One gradient-descent step on the entropy penalty only. In a fitted recommender, the observed-entry loss contributes its own gradient.',
        'parameterization':'p=softmax(a); p has positive coordinates summing to one. This is an authored probability-constrained extension of the lecture idea.'
    }

def run_examples(config=None):
    config={} if config is None else config
    return {'metadata':{'course':'2017 Spring Matrix Factorization','source_video_id':'legacy-ml2017-spring-t01-r022-1',
                        'source_url':'https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2017/Lecture/MF.mp4',
                        'kind':'Authored fixed examples for two original oral explanations'},
            'pca':centered_svd_example(**config.get('pca',{})),
            'entropy':entropy_example(**config.get('entropy',{}))}

def make_figures(results,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    p=results['pca']
    mats=[np.asarray(p[k]) for k in ['matrix','centered_matrix','pca_reconstruction_with_mean','raw_rank_approximation']]
    titles=['Original matrix','After column centering',
            f"PCA + mean; SSE={p['centered_sse']:.6g}",
            f"Raw rank-{p['rank']} MF; SSE={p['raw_sse']:.6g}"]
    fig,axes=plt.subplots(1,4,figsize=(12,3.7),constrained_layout=True)
    lim=max(1e-8,max(float(np.max(np.abs(m))) for m in mats))
    for ax,m,title in zip(axes,mats,titles):
        ax.imshow(m,cmap='RdBu_r',vmin=-lim,vmax=lim)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j,i,f'{m[i,j]:.4g}',ha='center',va='center',color='white' if abs(m[i,j])>lim*.6 else 'black')
        ax.set(xticks=range(m.shape[1]),yticks=range(m.shape[0]),
               xticklabels=[f'c{j+1}' for j in range(m.shape[1])],
               yticklabels=[f'r{i+1}' for i in range(m.shape[0])],title=title)
    fig.suptitle('Same data, two fitted forms: rank '+str(p['rank'])+'; mean = '+str(p['column_mean']),fontsize=12)
    one=output/'01-pca-and-mf.png';fig.savefig(one,bbox_inches='tight',facecolor='white');plt.close(fig)

    e=results['entropy']
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.4),constrained_layout=True)
    x=np.linspace(.001,.999,800)
    axes[0].plot(x,-x*np.log(x)-(1-x)*np.log(1-x),color='#126d92',lw=2)
    for row in e['comparisons']:
        if len(row['probabilities'])==2:
            t=row['probabilities'][0];axes[0].scatter([t],[row['entropy']],color='#dd7927',s=35)
            axes[0].annotate(f"p1={t:g}\nH={row['entropy']:.4f}",(t,row['entropy']),
                             xytext=(-52,-36 if t<.65 else 13),textcoords='offset points',fontsize=9)
    axes[0].set(xlabel='p1, with p2 = 1 - p1',ylabel='Entropy (natural log)',title='Two-factor entropy',xlim=(0,1),ylim=(-.03,.83))
    xs=np.arange(len(e['initial_probabilities']))
    for shift,vals,label,color in [(-.18,e['initial_probabilities'],'Before','#7e8c97'),(.18,e['next_probabilities'],'After','#126d92')]:
        bars=axes[1].bar(xs+shift,vals,.34,label=label,color=color)
        axes[1].bar_label(bars,fmt='%.5f',padding=4)
    axes[1].set(xticks=xs,xticklabels=[f'Factor {i+1}' for i in xs],ylabel='Probability',
                title=f"Entropy step: lambda={e['lambda_entropy']:g}, eta={e['learning_rate']:g}",
                ylim=(0,max(e['initial_probabilities']+e['next_probabilities'])*1.23))
    axes[1].legend(loc='upper right',framealpha=1)
    fig.suptitle(f"H: {e['entropy_before']:.6f} -> {e['entropy_after']:.6f}",fontsize=12)
    two=output/'02-entropy-preference.png';fig.savefig(two,bbox_inches='tight',facecolor='white');plt.close(fig)
    return [one,two]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    results=run_examples()
    (args.output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    figs=make_figures(results,args.output)
    print(json.dumps({'output':args.output.as_posix(),'figures':[x.name for x in figs],
                      'pca_centered_sse':results['pca']['centered_sse'],'raw_sse':results['pca']['raw_sse'],
                      'entropy_before':results['entropy']['entropy_before'],'entropy_after':results['entropy']['entropy_after']}))
if __name__=='__main__':main()
