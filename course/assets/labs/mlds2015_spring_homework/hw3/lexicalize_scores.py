"""Expand the saved UNK probability using training-only lexical frequencies."""
from pathlib import Path
from collections import Counter
import argparse,csv,json,math,re,time
import numpy as np
from prepare_corpus import body_text,sentences

def lexicalize(data_dir,source_dir,evaluation_dir,out,alpha=.1):
    data_dir=Path(data_dir);source_dir=Path(source_dir);evaluation_dir=Path(evaluation_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data_dir/"corpus-manifest.json").read_text(encoding="utf-8"));vocab=set(json.loads((data_dir/"vocabulary.json").read_text(encoding="utf-8"))["tokens"])
    t0=time.perf_counter();counts=Counter();books=[]
    for b in manifest["books"]:
        if b["split"]!="train":continue
        books.append(b["file"]);body,_=body_text(source_dir/"Holmes_Training_Data"/b["file"])
        for sentence in sentences(body):
            if manifest["config"]["min_sentence_words"]<=len(sentence)<=manifest["config"]["max_sentence_words"]:
                counts.update(w for w in sentence if w not in vocab)
    total=sum(counts.values());size=len(counts)+1;den=total+alpha*size
    def logq(word):return math.log((counts.get(word,0)+alpha)/den)
    model={"origin":"Counted only retained sentences of the same470trainingbooks. Existingmappedmodelandoriginalscorespreserved.","alpha":alpha,"training_books":books,"tail_word_types":len(counts),"tail_word_tokens":total,"output_categories":size,"denominator":den,"unseen_category":"One aggregate <unseen-surface> category with zero observed count; all words absent fromtraininglexiconmaphere.","unseen_probability":alpha/den,"counts":dict(sorted(counts.items()))}
    assert total==manifest["splits"]["train"]["unknown_words"]
    (out/"lexical-model.json").write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding="utf-8")
    correction=np.zeros((1040,5));blankcorrection=np.zeros_like(correction);rows=[];option_index={c:i for i,c in enumerate("abcde")}
    with (evaluation_dir/"token-scores.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            g=int(r["id"])-1;j=option_index[r["option"]];isblank=r["is_candidate_token"]=="True";tail=int(r["target_id"])==3
            lp=logq(r["original_token"]) if tail else 0.
            correction[g,j]+=lp
            if isblank:blankcorrection[g,j]+=lp
            rows.append(r|{"tail_count":counts.get(r["original_token"],0) if tail else "","surface_log_q":lp,"surface_category":"known-base" if not tail else r["original_token"] if r["original_token"] in counts else "<unseen-surface>","surface_unigram_log_probability":float(r["unigram_log_probability"])+lp,"surface_bigram_log_probability":float(r["bigram_log_probability"])+lp,"surface_rnn_log_probability":float(r["rnn_log_probability"])+lp})
    with (out/"token-scores.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    original=np.load(evaluation_dir/"question-scores.npz");scores={}
    for name in original.files:scores[name]=original[name]+(blankcorrection if name=="rnn_blank" else correction)
    np.savez_compressed(out/"question-scores.npz",**scores,surface_correction=correction,blank_surface_correction=blankcorrection)
    candidates=[]
    with (evaluation_dir/"candidate-scores.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            i=int(r["id"])-1;j=option_index[r["option"]];r.update(surface_correction=float(correction[i,j]),blank_surface_correction=float(blankcorrection[i,j]),tail_word_count=counts.get(r["word"].lower(),0))
            for name,a in scores.items():r["surface_"+name]=float(a[i,j])
            candidates.append(r)
    with (out/"candidate-scores.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(candidates[0]));w.writeheader();w.writerows(candidates)
    goldlines=(source_dir/"MSR_Sentence_Completion_Challenge_V1/Data/Holmes.machine_format.answers.txt").read_text(encoding="utf-8").splitlines()
    gold=np.array(["abcde".index(re.match(r"(\d+)([a-e])\)",line).group(2)) for line in goldlines])
    mix=[{"rnn_weight":a,"development_correct":int((scores["mixture_"+str(a)][:520].argmax(1)==gold[:520]).sum())} for a in [0.,.25,.5,.75,1.]]
    selected=max(mix,key=lambda r:r["development_correct"])["rnn_weight"]
    names=["unigram","bigram","rnn_blank","rnn_whole"];pred={k:scores[k].argmax(1) for k in names};pred["mixture_selected"]=scores["mixture_"+str(selected)].argmax(1)
    metrics=[]
    for name,p in pred.items():
        correct=p==gold;metrics.append({"model":name,"development_correct":int(correct[:520].sum()),"development_total":520,"test_correct":int(correct[520:].sum()),"test_total":520,"all_correct":int(correct.sum()),"all_total":1040})
        with (out/(name+"-answers.csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["Id","Answer"]);w.writerows((i+1,"abcde"[int(y)]) for i,y in enumerate(p))
    old=json.loads((evaluation_dir/"evaluation.json").read_text(encoding="utf-8"));unknown_questions={r["question_id"]-1 for r in old["unknown_candidate_rows"]}
    subsets=[]
    for group,indices in [("all_options_in_base_vocabulary",sorted(set(range(1040))-unknown_questions)),("at_least_one_tail_option",sorted(unknown_questions))]:
        ix=np.array(indices,dtype=int)
        for name in names:
            original_p=original[name].argmax(1);newp=pred[name]
            subsets.append({"subset":group,"model":name,"questions":len(ix),"mapped_correct":int((original_p[ix]==gold[ix]).sum()),"surface_correct":int((newp[ix]==gold[ix]).sum())})
    worked=[candidates[i*5:i*5+5] for i in range(5)]
    report={"alpha":alpha,"training_books":len(books),"tail_word_types":len(counts),"tail_word_tokens":total,"output_categories":size,"denominator":den,"q_sum":(total+alpha*size)/den,"unseen_probability":alpha/den,"candidate_rows":len(candidates),"token_rows":len(rows),"mixture_selection":mix,"selected_rnn_weight":selected,"results":metrics,"subsets":subsets,"worked_first_five":worked,"source_saved_scores":evaluation_dir.as_posix(),"seconds":time.perf_counter()-t0}
    (out/"evaluation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k not in ["worked_first_five","subsets"]}),flush=True)
    return report
if __name__=="__main__":
    p=Path(__file__).parent;a=argparse.ArgumentParser();a.add_argument("--data",default=str(p/"data"));a.add_argument("--source",default="sources/data/ml2015-spring-hw3/original");a.add_argument("--evaluation",default=str(p/"evaluation"));a.add_argument("--out",default=str(p/"surface-evaluation"));a.add_argument("--alpha",type=float,default=.1);q=a.parse_args();lexicalize(q.data,q.source,q.evaluation,q.out,q.alpha)
