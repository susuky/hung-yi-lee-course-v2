"""DARTS-ASR teaching examples. Python standard library only."""
from pathlib import Path
import itertools, json, math

def softmax(values):
    m=max(values)
    e=[math.exp(v-m) for v in values]
    return [v/sum(e) for v in e]

def mixture(alpha, values):
    return sum(p*v for p,v in zip(softmax(alpha),values))

def mean(values): return sum(values)/len(values)
def relative_reduction(old,new): return 100*(old-new)/old

alpha=[math.log(2),0.0,0.0]
values=[2.0,0.0,1.0]
target=1.5
p=softmax(alpha)
g=mixture(alpha,values)
residual=g-target
dg=[pj*(fj-g) for pj,fj in zip(p,values)]
grad_alpha=[residual*v for v in dg]
grad_weights=[residual*pj for pj in p] # toy f_j(w_j,x)=w_j*x, x=1
step=.1
new_alpha=[a-step*da for a,da in zip(alpha,grad_alpha)]
new_weights=[w-step*dw for w,dw in zip(values,grad_weights)]
updated_output=mixture(new_alpha,new_weights)

blank="_"
frame_probs=[{"a":.6,blank:.4},{"a":.3,blank:.7}]
def ctc_collapse(path):
    merged=[v for i,v in enumerate(path) if i==0 or v!=path[i-1]]
    return "".join(v for v in merged if v!=blank)
paths=[]
for path in itertools.product(["a",blank], repeat=2):
    prob=math.prod(frame_probs[i][v] for i,v in enumerate(path))
    paths.append({"path":list(path),"collapsed":ctc_collapse(path),"probability":prob})
ctc_probability=sum(row["probability"] for row in paths if row["collapsed"]=="a")

prune_p=[.4,.2,.15,.1,.07,.05,.03]
prune_values=[1,2,3,4,5,6,7]
kept_mass=sum(prune_p[:3])
pruned_p=[v/kept_mass for v in prune_p[:3]]

mono={
 "Vi":{"VGG-Small":46.0,"VGG-Large":48.3,"DARTS-Full":40.9,"Only-Conv3x3":45.7},
 "Sw":{"VGG-Small":39.6,"VGG-Large":38.3,"DARTS-Full":35.9,"Only-Conv3x3":36.8},
 "Ta":{"VGG-Small":57.9,"VGG-Large":60.1,"DARTS-Full":48.0,"Only-Conv3x3":51.6},
 "Ku":{"VGG-Small":57.2,"VGG-Large":56.8,"DARTS-Full":55.5,"Only-Conv3x3":56.5},
}
adapt={
 "Vi":{"parameters":40.9,"both":40.9,"pruned":41.1},
 "Sw":{"parameters":33.2,"both":32.3,"pruned":35.3},
 "Ta":{"parameters":46.4,"both":45.9,"pruned":47.5},
 "Ku":{"parameters":53.6,"both":53.5,"pruned":53.2},
}
multi={
 "Vi":{"VGG-Small":45.3,"VGG-Large":43.2,"DARTS":40.9},
 "Sw":{"VGG-Small":36.3,"VGG-Large":36.1,"DARTS":32.3},
 "Ta":{"VGG-Small":55.7,"VGG-Large":55.0,"DARTS":45.9},
 "Ku":{"VGG-Small":54.5,"VGG-Large":55.1,"DARTS":53.5},
}
def column_means(table):
    return {key:mean([row[key] for row in table.values()]) for key in next(iter(table.values()))}
mono_mean=column_means(mono)
adapt_mean=column_means(adapt)
multi_mean=column_means(multi)
out={
 "source":"Chen et al., Interspeech 2020, Tables 1–3. Toy examples explicitly separated below.",
 "toy_edge":{"alpha":alpha,"candidate_outputs":values,"probabilities":p,
             "output":g,"target":target,"loss":.5*residual**2,
             "d_output_d_alpha":dg,"d_loss_d_alpha":grad_alpha,
             "d_loss_d_weights":grad_weights,"step":step,
             "new_alpha":new_alpha,"new_weights":new_weights,
             "new_probabilities":softmax(new_alpha),
             "new_output":updated_output,"new_loss":.5*(updated_output-target)**2},
 "one_candidate":{"probability":softmax([2.7])[0],"d_output_d_alpha":1.0*(3.0-3.0)},
 "ctc_toy":{"frame_probabilities":frame_probs,"all_paths":paths,
            "target":"a","target_probability":ctc_probability,"negative_log_probability":-math.log(ctc_probability)},
 "pruning_toy":{"probabilities":prune_p,"candidate_outputs":prune_values,
               "full_output":sum(a*b for a,b in zip(prune_p,prune_values)),
               "kept_indices":[0,1,2],"kept_mass":kept_mass,"renormalized_probabilities":pruned_p,
               "pruned_output":sum(a*b for a,b in zip(pruned_p,prune_values[:3])),
               "latent_nodes":5,"edges":sum(range(1,6)),"full_branches":sum(range(1,6))*7,"pruned_branches":sum(range(1,6))*3},
 "paper_table_1":mono,"paper_table_2":adapt,"paper_table_3":multi,
 "means":{"monolingual":mono_mean,"adaptation":adapt_mean,"multilingual":multi_mean},
 "reductions":{
  "monolingual_vs_small_pp":mono_mean["VGG-Small"]-mono_mean["DARTS-Full"],
  "monolingual_vs_small_relative_percent":relative_reduction(mono_mean["VGG-Small"],mono_mean["DARTS-Full"]),
  "multilingual_vs_small_pp":multi_mean["VGG-Small"]-multi_mean["DARTS"],
  "multilingual_vs_small_relative_percent":relative_reduction(multi_mean["VGG-Small"],multi_mean["DARTS"]),
  "multilingual_vs_large_relative_percent":relative_reduction(multi_mean["VGG-Large"],multi_mean["DARTS"]),
  "darts_mono_to_multi_pp":{lang:mono[lang]["DARTS-Full"]-multi[lang]["DARTS"] for lang in mono}
 }
}
destination=Path(__file__).with_name("darts-asr-example-results.json")
destination.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
