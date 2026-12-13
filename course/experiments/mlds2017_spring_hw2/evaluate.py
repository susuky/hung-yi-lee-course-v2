"""Evaluate saved models on all 50 original public-test videos."""
from pathlib import Path
from collections import Counter
import json,time,functools
import numpy as np
from core import ROOT,tf,load_data,load_features,restored_model,greedy_captions,beam_caption,encode_caption,scheduled_inputs,tokenize
from metrics import evaluate,single_bleu1,joint_bleu1

def main():
    start=time.time();data=load_data();refs=data["references"];vocab=data["vocab"]
    ids=data["splits"]["test"];features=load_features(ids)
    output={"test_videos":len(ids),"source":"Original Spring 2017 public test set; all 50 videos.",
            "vocabulary":len(vocab),"models":{},"controls":{}}
    stored_predictions={}
    train_phrases=Counter(" ".join(tokenize(s)) for i in data["splits"]["train"] for s in refs[i])
    constant,count=train_phrases.most_common(1)[0]
    output["constant_training_caption"]={"caption":constant,"training_occurrences":count}
    output["controls"]["constant_training_caption"]=evaluate(ids,[constant]*len(ids),refs)
    stored_predictions["constant_training_caption"]=[constant]*len(ids)
    for name in ["s2vt","attention"]:
        model=restored_model(name)
        captions,tokens,weights=greedy_captions(model,features,vocab)
        result=evaluate(ids,captions,refs)
        result["unique_captions"]=len(set(captions))
        result["most_common_caption"]=Counter(captions).most_common(1)[0]
        result["generated_token_ids"]=tokens
        result["empty_captions"]=sum(not x for x in captions)
        output["models"][name]=result;stored_predictions[name]=captions
        for control,changed_features in [
            ("shuffled_videos",np.roll(features,1,axis=0)),
            ("reversed_frames",features[:,::-1,:].copy())]:
            changed,_,_=greedy_captions(model,changed_features,vocab)
            score=evaluate(ids,changed,refs)
            score["changed_caption_count"]=sum(a!=b for a,b in zip(captions,changed))
            score["control"]="Each sorted test video gets the preceding video's features, cyclically." if control=="shuffled_videos" else "Reverse the original 80 feature positions of each video."
            output["controls"][name+"_"+control]=score;stored_predictions[name+"_"+control]=changed
        if name=="attention":
            np.savez_compressed(ROOT/"outputs/attention_weights.npz",ids=np.array(ids),weights=np.array(weights,dtype=np.float32),tokens=np.array(tokens,dtype=np.int32))
            for alpha in [0.,0.6]:
                beam=[beam_caption(model,x,vocab,width=3,alpha=alpha) for x in features]
                key="attention_beam3_alpha"+str(alpha)
                result=evaluate(ids,[x["caption"] for x in beam],refs)
                result["beam_details"]=beam
                output["models"][key]=result;stored_predictions[key]=[x["caption"] for x in beam]
            width1=[beam_caption(model,x,vocab,width=1) for x in features[:3]]
            output["beam_width1_equals_greedy"]=[x["caption"]==y for x,y in zip(width1,captions[:3])]
            assert all(output["beam_width1_equals_greedy"])
            sample_ids=data["splits"]["dev"][:2]
            pairs=[encode_caption(refs[i][0],vocab) for i in sample_ids]
            previous=np.stack([p[0] for p in pairs]);target=np.stack([p[1] for p in pairs])
            output["scheduled_sampling_rollout"]={"ids":sample_ids,"reference_captions":[refs[i][0] for i in sample_ids],
                "target":target.tolist(),"experiments":[scheduled_inputs(model,load_features(sample_ids),previous,target,p) for p in [1.,0.5,0.]],
                "scope":"Fixed trained weights; input-path demonstration only, no scheduled-sampling training updates."}
        print(name,"test",output["models"][name]["caption_average"],"seconds",round(time.time()-start,1),flush=True)
    # Execute the original, unchanged Python-3-compatible function bodies.
    original=(ROOT/"original/bleu_eval.py").read_text(encoding="utf-8")
    namespace={"reduce":functools.reduce}
    exec(original.split("\ndef BLEU():")[0],namespace)
    errors=[];n=0
    for name,predictions in stored_predictions.items():
        for video,prediction in zip(ids,predictions):
            if not prediction:continue
            for reference in refs[video]:
                pr,bp=namespace["count_ngram"]([prediction],[[reference]],1)
                errors.append(abs(single_bleu1(prediction,reference)-pr*bp));n+=1
    output["original_scorer_comparison"]={"nonempty_candidate_reference_pairs":n,"maximum_absolute_difference":max(errors),"empty_candidate_policy":"Companion assigns zero; original divides by zero."}
    assert max(errors)<1e-14
    examples=[
      ("a man is slicing a tomato pieces",["a person is slicing a tomato"]),
      ("a man is riding a man on a woman is riding a motorcycle",["a man is mowing a lawn"]),
      ("a cat",["a cat is sleeping"]),
      ("a cat",["a cat","a dog is sleeping"]),
      ("a man is slicing a tomato",["a man is slicing a tomato."])]
    output["bleu_worked_examples"]=[{"candidate":c,"references":rs,"single_scores":[single_bleu1(c,r) for r in rs],
         "caption_average":float(np.mean([single_bleu1(c,r) for r in rs])),"joint_multireference":joint_bleu1(c,rs)} for c,rs in examples]
    output["seconds"]=round(time.time()-start,3)
    (ROOT/"outputs/evaluation.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"models":{k:{"caption_average":v["caption_average"],"joint_multireference":v["joint_multireference"]} for k,v in output["models"].items()},
     "controls":{k:{"caption_average":v["caption_average"],"changed_caption_count":v.get("changed_caption_count")} for k,v in output["controls"].items()},
     "source_comparison":output["original_scorer_comparison"],"seconds":output["seconds"]},ensure_ascii=False),flush=True)
    return output

if __name__=="__main__":main()
