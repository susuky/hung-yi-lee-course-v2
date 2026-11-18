"""ASR language-model lesson: counts, neural LMs, decoding, and fusion.
Run from the project root with the CPU PyTorch environment. All data is generated
or explicitly listed below; decoding examples use supplied scores, not recordings.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, copy, json, math, time
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/asr-language-modeling-2020"
FIG=ROOT/"assets/diagrams/asr-language-modeling-2020"
COLORS=["#216d83","#ca5b35","#7f6aa6","#729146","#bd8b21"]
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"})

def lists(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:lists(v)for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [lists(v)for v in value]
    return value

def savefig(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,dpi=160,bbox_inches="tight")
    plt.close(fig)

def softmax(x):
    x=np.asarray(x,dtype=float);e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def count_example(alpha=.5):
    # The twelve entries are the counts on official ASR3 page 9.
    verbs=["ran","jumped","cried","laughed"];subjects=["dog","cat","child"]
    matrix=np.array([[2,3,1],[0,2,1],[0,0,3],[0,0,3]],dtype=float)
    corpus=[]
    for i,v in enumerate(verbs):
        for j,s in enumerate(subjects):corpus += [["the",s,v]]*int(matrix[i,j])
    vocab=sorted({w for sent in corpus for w in sent}|{"<eos>"})
    counts=defaultdict(Counter)
    for sent in corpus:
        seq=["<bos>"]+sent+["<eos>"]
        for h,w in zip(seq,seq[1:]):counts[h][w]+=1
    def prob(w,h,a):
        return (counts[h][w]+a)/(sum(counts[h].values())+a*len(vocab))
    sentence=["the","dog","jumped","<eos>"]
    rows=[]
    for h,w in zip(["<bos>"]+sentence,sentence):
        rows.append({"history":h,"word":w,"count":counts[h][w],
                     "history_count":sum(counts[h].values()),"mle":prob(w,h,0),
                     "smoothed":prob(w,h,alpha)})
    p=float(np.prod([r["smoothed"]for r in rows]))
    nll=-sum(math.log(r["smoothed"])for r in rows)
    dog_mle=[prob(w,"dog",0)for w in vocab]
    dog_smooth=[prob(w,"dog",alpha)for w in vocab]
    fig,ax=plt.subplots(figsize=(7.5,5.4));y=np.arange(len(vocab))
    ax.barh(y-.18,dog_mle,height=.34,label="Counts / total",color=COLORS[0])
    ax.barh(y+.18,dog_smooth,height=.34,label=f"Add alpha={alpha}",color=COLORS[1])
    ax.set_yticks(y,vocab);ax.invert_yaxis();ax.set_xlim(0,1.05)
    ax.set_xlabel("P(next token | dog)");ax.set_title("Two observed 'dog ran' sequences")
    ax.legend(loc="lower right");fig.tight_layout();savefig(fig,"01-bigram-smoothing.png")
    return lists({"source_matrix":matrix,"subjects":subjects,"verbs":verbs,"corpus":corpus,
      "sentence_count":len(corpus),"predicted_token_count":sum(len(s)+1 for s in corpus),
      "vocabulary":vocab,"vocabulary_size":len(vocab),"alpha":alpha,"rows":rows,
      "counts":dict(counts),"dog_mle":dog_mle,"dog_smoothed":dog_smooth,
      "smoothed_row_sums":{h:sum(prob(w,h,alpha)for w in vocab)for h in counts},
      "sentence_probability_mle":0.0,"sentence_probability_smoothed":p,
      "sentence_nll":nll,"sentence_perplexity":math.exp(nll/len(sentence))})

def factor_example(steps=1500):
    torch.manual_seed(13)
    target=torch.tensor([[2.,3.,1.],[0.,2.,1.],[0.,0.,3.],[0.,0.,3.]])
    history=nn.Parameter(torch.randn(3,2)*.25)
    next_word=nn.Parameter(torch.randn(4,2)*.25)
    opt=torch.optim.Adam([history,next_word],lr=.03);trace=[]
    for step in range(steps+1):
        pred=next_word@history.T;loss=(pred-target).square().mean()
        if step%50==0 or step==steps:trace.append({"step":step,"mse":float(loss.detach())})
        if step==steps:break
        opt.zero_grad();loss.backward();opt.step()
    u,s,vh=torch.linalg.svd(target)
    optimum=(u[:,:2]*s[:2])@vh[:2]
    before=target.numpy();after=pred.detach().numpy()
    fig,axs=plt.subplots(2,1,figsize=(6.8,7.8))
    for ax,data,title in zip(axs,[before,after],["Counts from the lecture","Fitted rank-2 scores"]):
        ax.imshow(data,cmap="YlGnBu",vmin=min(0,after.min()),vmax=3)
        ax.set_xticks(range(3),["dog","cat","child"])
        ax.set_yticks(range(4),["ran","jumped","cried","laughed"])
        ax.set_xlabel("History token");ax.set_title(title)
        for (i,j),x in np.ndenumerate(data):
            ax.text(j,i,f"{x:.3f}",ha="center",va="center",color="white"if x>1.8 else"#102633",fontsize=12)
    fig.tight_layout(h_pad=2);savefig(fig,"02-factorized-counts.png")
    return lists({"steps":steps,"loss_definition":"mean squared error over all 12 cells, including zeros",
      "parameter_count":history.numel()+next_word.numel(),"history_vectors":history,
      "next_word_vectors":next_word,"fitted_scores":pred,"target":target,"trace":trace,
      "final_mse":float(loss.detach()),"svd_rank2_mse":float((optimum-target).square().mean()),
      "max_difference_from_svd":float((pred-optimum).abs().max().detach()),
      "dog_jumped_score":float(pred[1,0].detach()),
      "one_hot_equivalence_max":float((next_word@(torch.eye(3)@history).T-pred).abs().max().detach())})

class FixedContextLM(nn.Module):
    def __init__(self,vocab_size):
        super().__init__();self.embedding=nn.Embedding(vocab_size,8)
        self.hidden=nn.Linear(16,16);self.out=nn.Linear(16,vocab_size-1)
    def forward(self,context):
        z=self.embedding(context).reshape(-1,16)
        return self.out(torch.tanh(self.hidden(z)))

class RecurrentLM(nn.Module):
    def __init__(self,vocab_size):
        super().__init__();self.embedding=nn.Embedding(vocab_size,8)
        self.rnn=nn.RNN(8,16,batch_first=True,nonlinearity="tanh")
        self.out=nn.Linear(16,vocab_size-1)
    def forward(self,x):
        h,_=self.rnn(self.embedding(x));return self.out(h)

def neural_example(steps=600):
    # Nine constructed sentences. The verb is set by the first word.
    vocab=["<bos>","<eos>","dog","cat","child","near","the","gate","park","pond","will","run","jump","cry"]
    token={w:i for i,w in enumerate(vocab)}
    pairs=[("dog","run"),("cat","jump"),("child","cry")]
    sentences=[[s,"near","the",place,"will",v]for s,v in pairs for place in ["gate","park","pond"]]
    inputs=torch.tensor([[0]+[token[w]for w in sent]for sent in sentences])
    targets=torch.tensor([[token[w]-1 for w in sent]+[0]for sent in sentences])
    contexts=[]
    for sent in sentences:
        seq=[0,0]+[token[w]for w in sent]
        contexts.extend([seq[t:t+2]for t in range(len(sent)+1)])
    contexts=torch.tensor(contexts);flat_targets=targets.reshape(-1)
    torch.manual_seed(17);fixed=FixedContextLM(len(vocab))
    torch.manual_seed(17);recurrent=RecurrentLM(len(vocab))
    traces={};summary={};models={"fixed_context":fixed,"recurrent":recurrent}
    for name,model in models.items():
        opt=torch.optim.Adam(model.parameters(),lr=.02);trace=[]
        for step in range(steps+1):
            logits=model(contexts if name=="fixed_context"else inputs)
            loss=nn.functional.cross_entropy(logits.reshape(-1,len(vocab)-1),flat_targets)
            if step%20==0 or step==steps:trace.append({"step":step,"mean_nll":float(loss.detach())})
            if step==steps:break
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            all_probs=logits.reshape(9,7,-1).softmax(-1)
            verb_probs=all_probs[:,5,:]
            correct=torch.tensor([token[s[-1]]-1 for s in sentences])
            nlls=-all_probs.gather(2,targets[:,:,None]).squeeze(2).log().sum(1)
        traces[name]=trace
        summary[name]={"parameters":sum(p.numel()for p in model.parameters()),
          "mean_training_nll":float(loss.detach()),"training_perplexity":math.exp(float(loss.detach())),
          "verb_accuracy":float((verb_probs.argmax(-1)==correct).double().mean()),
          "verb_probe_probabilities":verb_probs,"all_token_probabilities":all_probs,
          "sentence_nll_including_eos":nlls}
    fig,ax=plt.subplots(figsize=(7.6,5.2))
    for i,(name,trace)in enumerate(traces.items()):
        ax.plot([d["step"]for d in trace],[d["mean_nll"]for d in trace],label=name.replace("_"," "),color=COLORS[i],lw=2.4)
    ax.axhline(3*math.log(3)/7,color=COLORS[0],ls=":",alpha=.7)
    ax.axhline(2*math.log(3)/7,color=COLORS[1],ls=":",alpha=.7)
    ax.set(xlabel="Full-batch updates",ylabel="Mean training NLL, including EOS",title="Same 9 sentences, different access to history")
    ax.legend();fig.tight_layout();savefig(fig,"03-neural-lm-training.png")
    fig,axs=plt.subplots(3,1,figsize=(7.2,8.3),sharex=True)
    verb_ids=[token[w]-1 for w in ["run","jump","cry"]]
    for i,(sub,verb)in enumerate(pairs):
        for j,(name,res)in enumerate(summary.items()):
            probs=res["verb_probe_probabilities"][3*i:3*i+3,verb_ids].mean(0)
            axs[i].bar(np.arange(3)+(j-.5)*.34,probs,width=.33,label=name.replace("_"," "),color=COLORS[j])
        axs[i].set(ylim=(0,1.06),ylabel="P(next token)",title=f"{sub} near the [place] will ...")
        axs[i].set_xticks(range(3),["run","jump","cry"])
        axs[i].tick_params(labelbottom=True)
    axs[0].legend(fontsize=10);fig.tight_layout(h_pad=1.5);savefig(fig,"04-history-probe.png")
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({"fixed_context":fixed.state_dict(),"recurrent":recurrent.state_dict(),
                "vocab":vocab,"sentences":sentences},OUT/"neural-lm-weights.pt")
    return lists({"steps":steps,"vocabulary_input":vocab,"vocabulary_output":vocab[1:],
      "sentences":sentences,"targets_per_sentence":7,"training_targets":63,
      "fixed_context_tokens":2,"embedding_size":8,"hidden_size":16,
      "evaluation":"Teacher-forced probabilities on the nine listed training sentences; a controlled history-access demonstration",
      "irreducible_nll_for_this_corpus":{"fixed_context":3*math.log(3)/7,"recurrent":2*math.log(3)/7},
      "models":summary,"traces":traces})

def shallow_example():
    labels=["city","code","oranges"]
    las=np.array([.5,.4,.1])
    lms={"general":np.array([.65,.10,.25]),"coding":np.array([.10,.80,.10]),"food":np.array([.15,.05,.80])}
    grid=np.linspace(0,2,161);score=np.log(las)[None,:]+grid[:,None]*np.log(lms["coding"])[None,:]
    threshold=math.log(.5/.4)/math.log(.8/.1)
    fig,ax=plt.subplots(figsize=(7.5,5.3))
    for j,label in enumerate(labels):ax.plot(grid,score[:,j],label=label,color=COLORS[j],lw=2.4)
    ax.axvline(threshold,color="#687b83",ls="--",label=f"switch at {threshold:.4f}")
    ax.set(xlabel="Language-model weight lambda",ylabel="log P(LAS) + lambda log P(LM)",
           title="One supplied candidate list; coding-domain LM")
    ax.legend();fig.tight_layout();savefig(fig,"05-shallow-fusion-weight.png")
    rows=[]
    for domain,p in lms.items():
        for lam in [0,.1,.25,.5,1.,2.]:
            s=np.log(las)+lam*np.log(p)
            rows.append({"domain":domain,"lambda":lam,"scores":s,"winner":labels[int(s.argmax())]})
    return lists({"fixture_type":"Three supplied complete-sequence candidate probabilities, equal token length",
      "labels":labels,"sentences":["我 喜歡 城市","我 喜歡 程式","我 喜歡 橙子"],
      "las":las,"lms":lms,"threshold_city_to_code":threshold,"rows":rows,
      "score_sum_of_exponentials_at_lambda1":float((las*lms["coding"]).sum()),
      "normalized_distribution_at_lambda1":softmax(np.log(las)+np.log(lms["coding"]))})

def beam_example():
    las={"":dict(A=.6,B=.4),"A":dict(x=.9,y=.1),"B":dict(x=.1,y=.9)}
    lm={"":dict(A=.1,B=.9),"A":dict(x=.5,y=.5),"B":dict(x=.1,y=.9)}
    def search(width,weight):
        live=[("",0.,0.,0.)];trace=[]
        for _ in range(2):
            expanded=[]
            for prefix,_,pa,pl in live:
                for w,p in las[prefix].items():
                    a=pa+math.log(p);l=pl+math.log(lm[prefix][w])
                    expanded.append((prefix+w,a+weight*l,a,l))
            live=sorted(expanded,key=lambda x:x[1],reverse=True)[:width]
            trace.append([{"prefix":p,"score":s,"las_logp":a,"lm_logp":l}for p,s,a,l in live])
        return live,trace
    combos=[]
    for p in ["A","B"]:
        for w in ["x","y"]:
            a=las[""][p]*las[p][w];l=lm[""][p]*lm[p][w]
            combos.append({"sequence":p+w,"las":a,"lm":l,"product":a*l})
    root_z=sum(las[""][w]*lm[""][w] for w in ["A","B"])
    local_z={p:sum(las[p][w]*lm[p][w] for w in ["x","y"])for p in ["A","B"]}
    for row in combos:
        row["local_normalized_path_probability"]=row["product"]/(root_z*local_z[row["sequence"][0]])
    asr,t0=search(1,0);fused,t1=search(1,1);nbest,t2=search(2,0)
    reranked=sorted(nbest,key=lambda r:r[2]+r[3],reverse=True)
    fig,axs=plt.subplots(2,1,figsize=(7.3,7.0))
    for ax,key,title in zip(axs,["las","product"],["Complete-sequence ASR scores","Complete-sequence fusion scores (lambda=1)"]):
        bars=ax.bar([r["sequence"]for r in combos],[r[key]for r in combos],color=COLORS[:4])
        ax.bar_label(bars,fmt="%.4f",padding=4);ax.set_ylim(0,max(r[key]for r in combos)*1.22)
        ax.set_title(title);ax.set_ylabel("Score")
    fig.tight_layout(h_pad=2);savefig(fig,"06-beam-search.png")
    return lists({"las_conditionals":las,"lm_conditionals":lm,"eos_probability":1,
      "fusion_local_normalizers":{"root":root_z,**local_z},"full_sequences":combos,"asr_beam1":t0,"fused_beam1":t1,"asr_beam2":t2,
      "rescore_beam1_winner":asr[0][0],"fusion_beam1_winner":fused[0][0],
      "rescore_beam2_winner":reranked[0][0]})

def interface_example():
    h=np.array([1.,2.]);rotation=np.array([[0.,-1.],[1.,0.]])
    out=np.array([[2.,-1.],[.5,1.],[-1.,.3]])
    h2=rotation@h;out2=out@rotation.T;logits=out@h;logits2=out2@h2
    fusion_weight=np.array([1.,-2.])
    centered=logits-logits.max();shifted=(logits+7)-(logits+7).max()
    permutation=np.array([1,0,2]);permuted=logits[permutation]
    restored=permuted[np.argsort(permutation)]
    fig,axs=plt.subplots(2,1,figsize=(6.9,7.4))
    for v,label,color in [(h,"h = (1, 2)",COLORS[0]),(h2,"Rh = (-2, 1)",COLORS[1])]:
        axs[0].arrow(0,0,*v,width=.025,head_width=.14,length_includes_head=True,color=color)
        axs[0].text(v[0],v[1]+.16,label,color=color,ha="center")
    axs[0].axhline(0,color="#b9c7cb",lw=.8);axs[0].axvline(0,color="#b9c7cb",lw=.8)
    axs[0].set(xlim=(-2.8,2),ylim=(-.5,2.8),xlabel="Hidden coordinate 1",ylabel="Hidden coordinate 2",
               title="Same LM function, rotated hidden coordinates");axs[0].set_aspect("equal")
    x=np.arange(3)
    axs[1].bar(x-.18,softmax(logits),.35,label="Original",color=COLORS[0])
    axs[1].bar(x+.18,softmax(logits2),.35,label="Rotated + adjusted output",color=COLORS[1])
    axs[1].set_xticks(x,["city","code","oranges"]);axs[1].set(ylabel="LM probability",ylim=(0,1))
    axs[1].legend(fontsize=9);fig.tight_layout(h_pad=2);savefig(fig,"07-lm-interface.png")
    return lists({"hidden":h,"rotation":rotation,"rotated_hidden":h2,"output_matrix":out,
      "rotated_output_matrix":out2,"logits":logits,"rotated_logits":logits2,
      "probabilities":softmax(logits),"max_probability_difference":np.max(np.abs(softmax(logits)-softmax(logits2))),
      "hidden_fusion_weights":fusion_weight,"hidden_readout_original":fusion_weight@h,
      "hidden_readout_rotated":fusion_weight@h2,"centered_logits":centered,"offset_shift":7,
      "centered_offset_max_difference":np.max(np.abs(centered-shifted)),
      "permuted_token_order":["code","city","oranges"],"permuted_logits":permuted,
      "restored_logits":restored})

class FusionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm=nn.Linear(2,3);self.task=nn.Linear(2,2)
        self.projection=nn.Linear(3,2);self.gate=nn.Linear(4,2);self.readout=nn.Linear(4,3)
        values={
         "lm":([[1.2,-.8],[-.4,.5],[.3,1.7]],[0,0,0]),
         "task":([[.7,-.2],[-.1,.8]],[.1,-.05]),
         "projection":([[.3,-.2,.4],[-.1,.5,.2]],[.05,-.1]),
         "gate":([[.2,-.1,.3,.1],[-.2,.4,.1,-.3]],[-.3,.2]),
         "readout":([[.5,-.4,.3,-.2],[-.2,.1,.5,.4],[.1,.3,-.4,.6]],[.1,-.05,.02])}
        with torch.no_grad():
            for name,(w,b)in values.items():
                module=getattr(self,name);module.weight.copy_(torch.tensor(w));module.bias.copy_(torch.tensor(b))
    def forward(self,x,lm_input):
        s=self.task(x);raw=self.lm(lm_input);centered=raw-raw.max(-1,keepdim=True).values
        h=self.projection(centered);g=torch.sigmoid(self.gate(torch.cat([s,h],-1)))
        joined=torch.cat([s,g*h],-1);logits=self.readout(joined)
        return logits,{"task_state":s,"raw_logits":raw,"centered_logits":centered,
                       "lm_features":h,"gate":g,"gated_lm":g*h,"fused":joined}

def gradient_example():
    x=torch.tensor([[.8,-.4],[-.5,.9]]);lm_input=torch.eye(2);target=torch.tensor([0,2])
    records={}
    for mode in ["deep_schedule","cold_schedule"]:
        model=FusionLayer()
        for p in model.lm.parameters():p.requires_grad_(False)
        if mode=="deep_schedule":
            for p in model.task.parameters():p.requires_grad_(False)
        before={n:p.detach().clone()for n,p in model.named_parameters()}
        logits,mid=model(x,lm_input);individual=nn.functional.cross_entropy(logits,target,reduction="none")
        loss=individual.mean();loss.backward()
        gradients={n:None if p.grad is None else p.grad.detach().clone()for n,p in model.named_parameters()}
        grouped={}
        for name in ["lm","task","projection","gate","readout"]:
            ps=list(getattr(model,name).parameters())
            grouped[name]={"parameters":sum(p.numel()for p in ps),
              "gradient_norm":math.sqrt(sum(float(p.grad.square().sum())for p in ps if p.grad is not None)),
              "all_gradients_none":all(p.grad is None for p in ps)}
        opt=torch.optim.SGD([p for p in model.parameters()if p.requires_grad],lr=.1);opt.step()
        after={n:p.detach().clone()for n,p in model.named_parameters()}
        for group,g in grouped.items():
            g["parameter_change_norm"]=math.sqrt(sum(float((after[n]-before[n]).square().sum())for n in before if n.startswith(group+".")))
        with torch.no_grad():post=nn.functional.cross_entropy(model(x,lm_input)[0],target)
        records[mode]={"loss_before":float(loss.detach()),"loss_after":float(post),"row_losses":individual,
          "intermediates":mid,"output_logits":logits,"output_probabilities":logits.softmax(-1),
          "groups":grouped,"parameter_before":before,"gradients":gradients,"parameter_after":after}
    names=["lm","task","projection","gate","readout"];xx=np.arange(len(names))
    fig,ax=plt.subplots(figsize=(7.8,5.2))
    for i,(mode,r)in enumerate(records.items()):
        vals=[r["groups"][n]["parameter_change_norm"]for n in names]
        bars=ax.bar(xx+(i-.5)*.36,vals,.35,label=mode.replace("_"," "),color=COLORS[i])
        ax.bar_label(bars,fmt="%.4f",padding=3,fontsize=8)
    ax.set_xticks(xx,["Frozen LM","Task state","Projection","Gate","Readout"])
    ax.set(ylabel="Parameter change after one SGD step",title="One fusion-layer update; learning rate 0.1")
    ax.legend();fig.tight_layout();savefig(fig,"08-fusion-gradients.png")
    return lists({"fixture_type":"Two fixed samples through a 48-parameter fusion slice; one update per schedule",
      "x":x,"lm_input":lm_input,"targets":target,"learning_rate":.1,
      "total_parameters":48,"schedules":records})

def run(steps=600,mf_steps=1500):
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    result={"lesson_id":"asr-language-modeling-2020","device":"cpu","torch":torch.__version__,
      "count":count_example(),"factorization":factor_example(mf_steps),
      "neural":neural_example(steps),"shallow":shallow_example(),"beam":beam_example(),
      "interface":interface_example(),"fusion":gradient_example()}
    result["elapsed_seconds"]=time.perf_counter()-start
    result["figures"]=[p.relative_to(ROOT).as_posix()for p in sorted(FIG.glob("*.png"))]
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"elapsed_seconds":result["elapsed_seconds"],"neural":{k:{a:v[a]for a in["parameters","mean_training_nll","training_perplexity","verb_accuracy"]}for k,v in result["neural"]["models"].items()},
      "rank2_mse":result["factorization"]["final_mse"],"dog_jumped_score":result["factorization"]["dog_jumped_score"],
      "bigram_probability":result["count"]["sentence_probability_smoothed"],"figures":len(result["figures"])},ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=600)
    parser.add_argument("--mf-steps",type=int,default=1500);args=parser.parse_args()
    run(args.steps,args.mf_steps)
