"""Exact small-universe experiment for the 2022 Pokemon learning-theory lesson.
The eight examples below are constructed for this lesson, not the lecture dataset.
"""
from pathlib import Path
import json, math
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
edge=np.arange(1,9,dtype=np.int64)*1000
label=np.array([0,0,0,1,0,1,1,1],dtype=np.int64)
threshold=np.array([1,1500,2500,3500,4500,5500,6500,7500,10000],dtype=np.int64)
pred=(edge[None,:]>=threshold[:,None]).astype(np.int64)
errors=(pred!=label[None,:]).astype(np.int64)
risk=errors.mean(axis=1)
def compositions(n,k,prefix=()):
    if k==1:
        yield prefix+(n,)
    else:
        for first in range(n+1):
            yield from compositions(n-first,k-1,prefix+(first,))
def one_sample(indices):
    counts=np.bincount(indices,minlength=8)
    training=errors@counts/len(indices)
    chosen=int(np.argmin(training))
    return {
        'indices':list(indices),'edge_counts':edge[list(indices)].tolist(),
        'labels':['Digimon' if label[i] else 'Pokemon' for i in indices],
        'training_error_by_threshold':training.tolist(),
        'selected_threshold':int(threshold[chosen]),'training_error':float(training[chosen]),
        'population_error':float(risk[chosen]),
        'max_absolute_training_population_gap':float(np.max(np.abs(training-risk))),
        'excess_population_error':float(risk[chosen]-risk.min())
    }
rows=[]
for n in [1,2,4,8,16]:
    counts=np.array(list(compositions(n,8)),dtype=np.int64)
    denominators=np.array([math.prod(math.factorial(int(x)) for x in row) for row in counts],dtype=np.float64)
    weights=math.factorial(n)/denominators/(8.0**n)
    train=counts@errors.T/n
    chosen=train.argmin(axis=1)
    threshold_new=risk[chosen]
    threshold_train=train[np.arange(len(counts)),chosen]
    positive_counts=counts@label
    constant_train=np.minimum(positive_counts,n-positive_counts)/n
    lookup_new=((counts==0)*label).sum(axis=1)/8
    max_gap=np.abs(train-risk[None,:]).max(axis=1)
    p_bad_125=float(weights[max_gap>.125+1e-12].sum())
    p_bad_25=float(weights[max_gap>.25+1e-12].sum())
    rows.append({
        'N':n,'number_of_count_vectors':len(counts),'number_of_ordered_draws':8**n,
        'probability_sum':float(weights.sum()),
        'constant_expected_training_error':float(weights@constant_train),
        'constant_expected_population_error':0.5,
        'threshold_expected_training_error':float(weights@threshold_train),
        'threshold_expected_population_error':float(weights@threshold_new),
        'lookup_expected_training_error':0.0,
        'lookup_expected_population_error':float(weights@lookup_new),
        'lookup_population_error_formula':float(.5*(7/8)**n),
        'threshold_uniform_gap_gt_0_125_probability':p_bad_125,
        'threshold_uniform_gap_gt_0_25_probability':p_bad_25,
        'threshold_excess_gt_0_25_probability':float(weights[threshold_new-risk.min()>.25+1e-12].sum()),
        'threshold_selected_distribution':[
            {'h':int(h),'probability':float(weights[chosen==j].sum()),'population_error':float(risk[j])}
            for j,h in enumerate(threshold)
        ]
    })
    print(json.dumps({key:rows[-1][key] for key in ['N','threshold_expected_population_error','lookup_expected_population_error']}),flush=True)
hcount=10000; epsilon=.1; beta=.1
required=math.log(2*hcount/beta)/(2*epsilon**2)
bounds=[{'H':hcount,'N':n,'epsilon':epsilon,'raw_bound':2*hcount*math.exp(-2*n*epsilon**2),'probability_upper_bound':min(1.,2*hcount*math.exp(-2*n*epsilon**2))} for n in [100,500,610,611,1000]]
data={
    'origin':'Constructed eight-example universe; labels and edge counts are teaching inputs.',
    'sampling':'N iid uniform draws with replacement; every count vector has its exact multinomial probability.',
    'label_encoding':{'Pokemon':0,'Digimon':1},
    'population':[{'edge_count':int(e),'label':'Digimon' if y else 'Pokemon'} for e,y in zip(edge,label)],
    'threshold_rule':'Digimon if e >= h, Pokemon if e < h',
    'thresholds':threshold.tolist(),'threshold_population_errors':risk.tolist(),
    'threshold_tie_rule':'Select the smallest h among equal training errors.',
    'lookup_class':'All 2^8=256 labelings of the eight known inputs; choose a training minimizer predicting Pokemon at every unseen input.',
    'constant_class':'Always Pokemon or always Digimon; choose Pokemon on a tie.',
    'best_in_class_population_error':{'constant':.5,'threshold':float(risk.min()),'lookup':0.0},
    'rows':rows,
    'samples':{
        'mixed_A':one_sample([0,2,3,4]),
        'all_digimon_B':one_sample([3,5,6,7]),
        'all_eight_once':one_sample(list(range(8)))
    },
    'hoeffding_original_case':bounds,
    'required_sample_size':{'H':hcount,'epsilon':epsilon,'beta':beta,'real_threshold':required,'integer_minimum':math.ceil(required)},
    'original_dataset_constant_errors':{'always_Pokemon':971/1790,'always_Digimon':819/1790},
    'software':{'python':'3.12','numpy':np.__version__}
}
data['error_tolerance_sample_sizes'] = [
    {'epsilon':eps, 'allowed_excess_risk':2*eps,
     'required_N':math.ceil(math.log(2*10000/.1)/(2*eps**2)),
     'population_error_upper_if_best_is_0_28':.28+2*eps}
    for eps in [.1,.05,.01]
]
out=ROOT/'sources/notes/pokemon2022-experiment-20261112.json'
out.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'path':str(out.relative_to(ROOT)).replace('\\','/'),'required_N':math.ceil(required),'samples':data['samples'],'bounds':bounds}),flush=True)
