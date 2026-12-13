"""Small, explicit calculations for the 2017 Word Embedding recording.
Run from the project root: python assets/labs/wordembedding-spring2017/wordembedding_supplement.py
All numerical examples below are teaching inputs, not measurements from the lecture.
"""
from pathlib import Path
import argparse, copy, json, math
from collections import Counter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"assets/labs/wordembedding-spring2017"
def softmax(z):
    a=max(z); e=[math.exp(x-a) for x in z]; total=sum(e)
    return [x/total for x in e]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def mv(a,x): return [dot(row,x) for row in a]
def windows(tokens,k=2):
    return [{"context":tokens[i-k:i],"target":tokens[i]} for i in range(k,len(tokens))]
def segmentation():
    phrase="潮水退了就知道誰"
    word=["潮水","退了","就","知道","誰"]
    variants=[["我","在","台灣大學","讀書"],["我","在","台灣","大學","讀書"]]
    return {"phrase":phrase,"word_tokens":word,"character_tokens":list(phrase),
      "word_examples":windows(word),"character_examples":windows(list(phrase)),
      "university_variants":[{"tokens":x,"vocabulary":sorted(set(x)),"windows":windows(x)} for x in variants]}
def training_trio():
    vocab=["潮水","退了","就","知道","誰"]
    E=[[.2,-.1],[-.3,.4],[.5,.1],[-.2,-.4],[.1,.3]]
    U=[[.1,.2],[-.2,.1],[.3,-.1],[-.1,.4],[.2,.2]]
    b=[.01,-.02,0.,.03,-.01]
    samples=[([0,1],2),([1,2],3),([2,3],4)]
    def evaluate(E,U,b,grad=False):
        ge=[[0.,0.] for _ in E]; gu=[[0.,0.] for _ in U]; gb=[0.]*5; rows=[]
        for context,target in samples:
            z=[sum(E[i][j] for i in context) for j in range(2)]
            logits=[dot(u,z)+c for u,c in zip(U,b)];p=softmax(logits)
            dy=[v-(k==target) for k,v in enumerate(p)]
            dz=[sum(dy[k]*U[k][j] for k in range(5)) for j in range(2)]
            for i in context:
                for j in range(2):ge[i][j]+=dz[j]/3
            for k in range(5):
                gb[k]+=dy[k]/3
                for j in range(2):gu[k][j]+=dy[k]*z[j]/3
            rows.append({"context_ids":context,"target_id":target,"z":z,"logits":logits,
                         "probabilities":p,"target_probability":p[target],"nll":-math.log(p[target]),
                         "logit_gradient":dy,"context_gradient":dz})
        return sum(r["nll"] for r in rows)/3,rows,{"E":ge,"U":gu,"b":gb}
    loss,rows,g=evaluate(E,U,b)
    eta=.1
    En=[[v-eta*q for v,q in zip(row,gr)] for row,gr in zip(E,g["E"])]
    Un=[[v-eta*q for v,q in zip(row,gr)] for row,gr in zip(U,g["U"])]
    bn=[v-eta*q for v,q in zip(b,g["b"])]
    newloss,newrows,_=evaluate(En,Un,bn)
    fd=[]
    for name,values in [("E",E),("U",U),("b",b)]:
        for i,row in enumerate(values):
            for j in range(len(row) if isinstance(row,list) else 1):
                plus=copy.deepcopy([E,U,b]);minus=copy.deepcopy([E,U,b]);idx={"E":0,"U":1,"b":2}[name];eps=1e-5
                if name=="b":plus[idx][i]+=eps;minus[idx][i]-=eps;analytic=g[name][i]
                else:plus[idx][i][j]+=eps;minus[idx][i][j]-=eps;analytic=g[name][i][j]
                estimate=(evaluate(*plus)[0]-evaluate(*minus)[0])/(2*eps)
                fd.append({"parameter":f"{name}[{i}]"+(f"[{j}]" if name!="b" else ""),"analytic":analytic,"central_difference":estimate})
    return {"vocabulary":vocab,"E":E,"U":U,"bias":b,"reduction":"mean over 3 examples; sum context embeddings",
      "examples":rows,"mean_nll":loss,"gradients":g,"learning_rate":eta,
      "after":{"E":En,"U":Un,"bias":bn,"mean_nll":newloss,"examples":newrows},"finite_differences":fd}
def language_model():
    transitions={
      "START":{"wreck":.2,"recognize":.8},"wreck":{"a":.7,"EOS":.3},
      "a":{"nice":.8,"EOS":.2},"nice":{"beach":.9,"EOS":.1},
      "beach":{"EOS":.6,"beach":.4},"recognize":{"speech":.5,"EOS":.5},
      "speech":{"EOS":.9,"speech":.1}}
    rows=[]
    for words in [["wreck","a","nice","beach"],["recognize","speech"]]:
        prev="START"; factors=[];prefix=1.
        for word in words:
            p=transitions[prev][word];prefix*=p
            factors.append({"previous":prev,"next":word,"probability":p,"prefix_probability":prefix})
            prev=word
        eos=transitions[prev]["EOS"];complete=prefix*eos
        rows.append({"words":words,"factors":factors,"prefix_probability":prefix,
          "eos_probability":eos,"complete_probability":complete,"complete_nll":-math.log(complete)})
    acoustic=[.8,.12]
    scores=[a*r["complete_probability"] for a,r in zip(acoustic,rows)]
    return {"transitions":transitions,"conditional_row_sums":{k:sum(v.values()) for k,v in transitions.items()},
      "sequences":rows,"acoustic_likelihoods":acoustic,"joint_scores":scores,
      "posterior_within_two_candidates":[s/sum(scores) for s in scores],
      "note":"Acoustic numbers are illustrative likelihoods for the same observation; they need not sum to 1 over sentences."}
def concat_and_sum():
    C={"貓":[1.,0.],"狗":[0.,1.]}
    H=[1.,2.,-1.,.5];d=-.25;U=[1.,-.5,.25];b=[.1,0.,-.1]
    W=[[.2,0.,0.,0.],[0.,0.,0.,.2],[0.,0.,.1,0.]]
    rows=[]
    for words in [["貓","狗"],["狗","貓"]]:
        x=C[words[0]]+C[words[1]];pre=dot(H,x)+d;h=math.tanh(pre)
        no_direct=[ui*h+bi for ui,bi in zip(U,b)];direct=mv(W,x)
        with_direct=[a+c for a,c in zip(no_direct,direct)]
        z=[C[words[0]][j]+C[words[1]][j] for j in range(2)]
        sum_pre=dot([.5,-.25],z)+.1;sum_h=math.tanh(sum_pre)
        sum_logits=[ui*sum_h+bi for ui,bi in zip(U,b)]
        rows.append({"words":words,"concat":x,"preactivation":pre,"hidden":h,"no_direct_logits":no_direct,
          "no_direct_probabilities":softmax(no_direct),"direct_contribution":direct,
          "with_direct_logits":with_direct,"with_direct_probabilities":softmax(with_direct),
          "sum":z,"sum_preactivation":sum_pre,"sum_hidden":sum_h,"sum_logits":sum_logits,"sum_probabilities":softmax(sum_logits)})
    return {"C":C,"H":H,"hidden_bias":d,"U":U,"output_bias":b,"W":W,
      "sum_H":[.5,-.25],"sum_hidden_bias":.1,"output_labels":["A","B","C"],"examples":rows}
def parameter_counts():
    V=100000;d=100;h=100;rows=[]
    for k in [2,10,20]:
        shared=V*d;hidden=h*k*d+h;output=V*h+V;shortcut=V*k*d
        rows.append({"context_words":k,"dense_one_hot_input_width":V*k,"shared_lookup":shared,
          "untied_lookup":V*d*k,"sum_representation_width":d,"concat_representation_width":k*d,
          "concat_hidden_parameters":hidden,"output_parameters":output,"optional_shortcut_parameters":shortcut,
          "bengio_without_shortcut_total":shared+hidden+output,
          "bengio_with_shortcut_total":shared+hidden+output+shortcut,
          "sum_then_same_width_hidden_total":shared+h*d+h+output})
    return {"V":V,"embedding_dimensions":d,"hidden_units":h,"rows":rows,
      "note":"Only the lookup count stays constant under concatenation; the downstream position-sensitive matrices grow with context length."}
def bilingual():
    counts=[[3,1],[1,4]];en=[[2.,0.],[0.,2.]];zh=[[1.,1.],[0.,2.]]
    A=[[c/sum(row) for c in row] for row in counts]
    smoothed=[[(c+1)/(sum(row)+len(row)) for c in row] for row in counts]
    def mm(a,b):return [[sum(a[i][k]*b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
    target=mm(A,en);init=mm(smoothed,en)
    residual=[[x-y for x,y in zip(row,t)] for row,t in zip(zh,target)]
    loss=sum(x*x for row in residual for x in row);grad=[[2*x for x in row] for row in residual]
    eta=.25;after=[[x-eta*g for x,g in zip(row,gr)] for row,gr in zip(zh,grad)]
    afterloss=sum((x-y)**2 for row,t in zip(after,target) for x,y in zip(row,t))
    return {"alignment_counts":counts,"English_embeddings":en,"initial_Chinese_embeddings":zh,
      "row_normalized_alignment":A,"Laplace_smoothed_initialization_weights":smoothed,
      "Laplace_initialization":init,"alignment_target":target,"residual":residual,"loss":loss,
      "gradient_Chinese":grad,"learning_rate":eta,"after_Chinese":after,"after_loss":afterloss,
      "held_fixed":"English embeddings and alignment matrix; this step isolates the sum-squared translation-equivalence term."}
def word_order():
    sentences=["white blood cells destroying an infection","an infection destroying white blood cells"]
    vocab=sentences[0].split();rows=[]
    for text in sentences:
        tokens=text.split();c=Counter(tokens)
        rows.append({"sentence":text,"tokens":tokens,"bow":[c[x] for x in vocab],
          "ordered_bigrams":[[a,b] for a,b in zip(tokens,tokens[1:])]})
    a={tuple(x) for x in rows[0]["ordered_bigrams"]};b={tuple(x) for x in rows[1]["ordered_bigrams"]}
    return {"vocabulary":vocab,"examples":rows,"common_bigrams":[list(x) for x in sorted(a&b)],
      "first_only":[list(x) for x in sorted(a-b)],"second_only":[list(x) for x in sorted(b-a)]}
def calculate():
    return {"scope":"Seven new worked examples for the 2017 recording; teaching inputs are explicit; no pretrained empirical performance claims.",
      "groups":{name:fn() for name,fn in [
        ("segmentation",segmentation),("training_trio",training_trio),("language_model",language_model),
        ("concat_and_sum",concat_and_sum),("parameter_counts",parameter_counts),("bilingual",bilingual),("word_order",word_order)]}}
def plots(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=ROOT/"assets/figures/wordembedding-spring2017";dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    g=result["groups"];lm=g["language_model"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    labels=[" ".join(row["words"]) for row in lm["sequences"]]
    probability_max=max(row[key] for row in lm["sequences"] for key in ["prefix_probability","complete_probability"])
    lm_limit=probability_max*1.2
    for ax,key,title in [(axes[0],"prefix_probability","Before EOS"),(axes[1],"complete_probability","Including EOS")]:
        values=[r[key] for r in lm["sequences"]];ax.barh(labels,values,color=["#C75C3C","#246A73"])
        ax.set_xlim(0,lm_limit);ax.set_title(title);ax.set_xlabel("Probability")
        for i,v in enumerate(values):ax.text(v+lm_limit*.018,i,f"{v:.5f}",va="center")
    fig.savefig(dest/"language-model.png",dpi=150);plt.close(fig)
    c=g["concat_and_sum"]["examples"]
    output_labels=g["concat_and_sum"]["output_labels"]
    token_probability_max=max(p for row in c for key in ["no_direct_probabilities","sum_probabilities"] for p in row[key])
    fig,axes=plt.subplots(1,2,figsize=(9,4.2),constrained_layout=True)
    for ax,key,title in [(axes[0],"no_direct_probabilities","Shared lookup + concatenation"),(axes[1],"sum_probabilities","Shared lookup + sum")]:
        for offset,row,label,color in [(-.18,c[0],"cat, dog","#246A73"),(.18,c[1],"dog, cat","#C75C3C")]:
            ax.bar([i+offset for i in range(3)],row[key],width=.35,label=label,color=color)
        ax.set_xticks(range(len(output_labels)),output_labels);ax.set_ylim(0,token_probability_max*1.2);ax.set_title(title);ax.set_ylabel("Next-token probability")
    axes[1].legend(loc="upper right");fig.savefig(dest/"concat-sum.png",dpi=150);plt.close(fig)
    b=g["bilingual"];fig,ax=plt.subplots(figsize=(6.2,5),constrained_layout=True)
    for i,(old,new,target) in enumerate(zip(b["initial_Chinese_embeddings"],b["after_Chinese"],b["alignment_target"])):
        color=["#246A73","#C75C3C"][i]
        ax.scatter(*old,s=70,marker="o",color=color,label=f"Chinese row {i+1}: before")
        ax.scatter(*new,s=80,marker="s",color=color,label=f"Chinese row {i+1}: after")
        ax.scatter(*target,s=140,marker="x",color=color)
        ax.annotate("",xy=new,xytext=old,arrowprops={"arrowstyle":"->","color":color,"lw":2})
        ax.text(target[0]+.035,target[1]+.035,f"target {i+1}",color=color)
    points=b["initial_Chinese_embeddings"]+b["after_Chinese"]+b["alignment_target"]
    xmin,xmax=min(p[0] for p in points),max(p[0] for p in points)
    ymin,ymax=min(p[1] for p in points),max(p[1] for p in points)
    xpad=max(xmax-xmin,.1)*.18;ypad=max(ymax-ymin,.1)*.18
    ax.set(xlim=(xmin-xpad,xmax+xpad),ylim=(ymin-ypad,ymax+ypad),xlabel="Coordinate 1",ylabel="Coordinate 2",title=f"One alignment update: loss {b['loss']:.4g} to {b['after_loss']:.4g}")
    ax.set_aspect("equal");ax.legend(fontsize=9,loc="best")
    fig.savefig(dest/"bilingual-update.png",dpi=150);plt.close(fig)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--no-plots",action="store_true");args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);r=calculate()
    (OUT/"results.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n","utf-8")
    if not args.no_plots:plots(r)
    print(json.dumps({"groups":list(r["groups"]),"trio_loss":r["groups"]["training_trio"]["mean_nll"],
       "trio_after":r["groups"]["training_trio"]["after"]["mean_nll"],
       "results":str(OUT/"results.json")},ensure_ascii=False))
if __name__=="__main__":main()
