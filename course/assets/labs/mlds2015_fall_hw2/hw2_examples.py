"""Build all 24 fixed examples from the editable data.json."""
from pathlib import Path
import json, copy
import numpy as np
import hw2_core as c

LAB = Path(__file__).resolve().parent

def default_data():
    phone_map = c.read_phone_map((LAB/"48_idx_chr.map").read_text(encoding="utf-8"))
    posterior = []
    for key,main in [("demoB_u2_1",1),("demoA_u1_10",0),("demoA_u1_2",3)]:
        p = np.full(48,0.1/47)
        p[main] = .9
        posterior.append(key+" "+" ".join(format(v,".17g") for v in p))
    parameters = dict(Wx=[[.2,-.3],[.4,.1]],Wh=[[.3,-.1],[.2,.25]],
                      bh=[.05,-.02],Wo=[[.3,-.2,.1],[-.15,.25,.4]],bo=[.02,-.03,.01])
    return dict(
        conventions=dict(origin="除官方48音素map與原題資料外，所有輸入由本講義新增並明列。",
            dtype="float64",vectors="X[batch,time,input]；所有W[input,output]。",
            hidden="tanh；padding時保留上一個h；每句預設h0=0。",
            ties="argmax按class/index順序取第一個精確最大值。",
            ce="frames：全部有效frame取mean；utterances：每句先mean再對句數mean。",
            rmsprop="v=rho*v+(1-rho)*g²；theta-=eta*g/(sqrt(v)+epsilon)。",
            edit_ties="最優回溯依match/substitution、deletion、insertion優先。",
            truncation="保留完整forward；在每段起點t=k,2k,...之前截斷hidden梯度。"),
        phone_map=phone_map,
        parser=dict(feature_text="demoA_u1_10 1.0 0.5\ndemoB_u2_2 -0.5 1.5\ndemoA_u1_2 0.3 -0.4\ndemoB_u2_1 0.0 1.0\ndemoA_u1_1 0.2 -0.1\n",
            label_text="demoB_u2_1,ae\ndemoA_u1_1,sil\ndemoA_u1_10,ao\ndemoB_u2_2,aa\ndemoA_u1_2,aa\n",
            posterior_text="\n".join(posterior)+"\n"),
        scaling=dict(train=[[1,10,5],[3,14,5],[5,18,5]],validation=[[7,22,5],[9,26,6]]),
        shapes=[dict(D=2,H=2,C=3),dict(D=48,H=8,C=48),dict(D=69,H=128,C=48)],
        sequence=dict(X=[[.6,-.2],[.1,.8],[-.5,.4]],y=[0,2,1],h0=[.1,-.2],
                      classes=["aa","ae","sil"],parameters=parameters),
        second_sequence=dict(X=[[1,-.5],[-.2,.3]],y=[1,0]),
        l2=.07,sgd_learning_rate=.2,
        clip=dict(global_threshold=.18,elementwise_threshold=.05),
        rmsprop=dict(learning_rate=.02,rho=.9,epsilon=1e-8,clip_threshold=.25,steps=2),
        bidirectional=dict(backward=dict(Wx=[[-.1,.25],[.3,-.2]],Wh=[[.2,.1],[-.15,.3]],bh=[-.03,.04]),
            output=dict(Wo=[[.3,-.2,.1],[-.15,.25,.4],[.2,.05,-.3],[-.1,.2,.15]],bo=[.02,-.03,.01])),
        gradient_chain=dict(length=8,recurrences=[.5,1.2],input_weight=1.,target=1.),
        logits=dict(values=[[1000,999,-1000],[7,7,7],[.2,.2,-.3]],targets=[0,1,2]),
        trim_cases=[["sil","sil","aa","aa","ao","ao","sil","sil","b","b","sil"],["sil","sil"],[],["aa","aa"]],
        distance=dict(reference="abacd",hypothesis="bacde"),
        metrics=dict(references=["a","abcd","abcdefghij"],hypotheses=["","abxd","abcefghix"]),
        smoothing=dict(radius=2,min_votes=3,cases=[
            dict(phones=["sil","sil","aa","aa","ae","aa","aa","sil","sil"],gold=["aa"]),
            dict(phones=["sil","sil","b","b","aa","b","b","sil","sil"],gold=["b","aa","b"])]),
        validation_candidates=[
            dict(epoch=0,mean_edit_distance=4.,frame_cross_entropy=1.1,frame_accuracy=.42),
            dict(epoch=10,mean_edit_distance=2.,frame_cross_entropy=.7,frame_accuracy=.69),
            dict(epoch=20,mean_edit_distance=1.5,frame_cross_entropy=.55,frame_accuracy=.78),
            dict(epoch=30,mean_edit_distance=1.75,frame_cross_entropy=.5,frame_accuracy=.82),
            dict(epoch=40,mean_edit_distance=1.5,frame_cross_entropy=.56,frame_accuracy=.8)],
        submission=dict(ids=["demoA_u1","demoB_u2","demoC_u3"],
                        phones=[["aa","ao","sil","b"],["ae"],[]]))

def build_results(data):
    d=copy.deepcopy(data)
    s=d["sequence"];p=c.arrays(s["parameters"]);X=np.asarray(s["X"]);y=np.asarray(s["y"]);h0=np.asarray(s["h0"])
    phone_map=d["phone_map"];p2i={r["phone"]:r["index"] for r in phone_map};p2ch={r["phone"]:r["character"] for r in phone_map}
    groups=[]
    def add(name,title,inputs,outputs):
        groups.append(dict(number=len(groups)+1,id=name,title=title,inputs=c.jsonable(inputs),outputs=c.jsonable(outputs)))
    add("map48","48音素、索引與提交字元",dict(rows=phone_map),
        dict(rows=phone_map,phone_count=len(phone_map),silence=next(r for r in phone_map if r["phone"]=="sil"),
             labels=["aa","ao","ae","sil"],indices=[p2i[k] for k in ["aa","ao","ae","sil"]],
             characters=[p2ch[k] for k in ["aa","ao","ae","sil"]]))
    parsed=c.parse_feature_text(d["parser"]["feature_text"])
    aligned=c.align_label_text(parsed,d["parser"]["label_text"],p2i)
    posterior=c.parse_feature_text(d["parser"]["posterior_text"])
    add("parse-and-align","逐列讀入、數字排序、以ID對齊標籤",d["parser"],
        dict(utterances=aligned,posterior_utterances=posterior,
             posterior_dimensions=posterior[0]["X"].shape[1],
             posterior_row_sums=[u["X"].sum(axis=1) for u in posterior]))
    tr=np.asarray(d["scaling"]["train"]);va=np.asarray(d["scaling"]["validation"])
    mean=tr.mean(axis=0);variance=((tr-mean)**2).mean(axis=0);std=np.sqrt(variance);scale=np.where(std==0,1,std)
    add("train-scaling","只用訓練資料估計標準化",d["scaling"],
        dict(mean=mean,population_variance=variance,std=std,scale=scale,train=(tr-mean)/scale,validation=(va-mean)/scale))
    add("parameter-counts","從shape數完每個RNN參數",dict(architectures=d["shapes"]),
        dict(architectures=[dict(**v,**c.count_parameters(**v)) for v in d["shapes"]]))
    f=c.rnn_forward(X,p,h0)
    add("rnn-three-step-forward","19參數RNN三步完整前傳",s,f)
    seqs=[X,np.asarray(d["second_sequence"]["X"])];labels=[y,np.asarray(d["second_sequence"]["y"])]
    xb,mask,lengths=c.pack_sequences(seqs,pad_value=99)
    yb=np.full(mask.shape,-1,dtype=np.int64)
    for i,v in enumerate(labels):yb[i,:len(v)]=v
    reductions={}
    for reduction in ["sum","frames","utterances"]:
        q=c.rnn_loss_backward(xb,yb,p,h0,mask,reduction=reduction)
        reductions[reduction]={k:q[k] for k in ["weights","per_frame_loss","cross_entropy","probabilities"]}
    add("loss-reductions","長句短句與三種loss分母",dict(sequences=seqs,labels=labels,parameters=p,h0=h0,lengths=lengths),reductions)
    q=c.rnn_loss_backward(X,y,p,h0)
    add("full-bptt","完整BPTT：19參數、輸入與初態",s,q)
    local=c.rnn_loss_backward(X,y,p,h0,truncate=1)
    add("current-and-future","同時收到當刻與未來的梯度",s,
        dict(hidden_direct=q["hidden_direct"],hidden_future=q["hidden_future"],hidden_total=q["hidden_total"],
             hidden_delta=q["hidden_delta"],per_time=q["per_time"],full_gradients=q["gradients"],
             local_only_gradients=local["gradients"],
             difference={k:q["gradients"][k]-local["gradients"][k] for k in p}))
    truncated=c.rnn_loss_backward(X,y,p,h0,truncate=2)
    add("truncated-bptt","同一前傳、每兩步截斷反傳",dict(**s,chunk_length=2),
        dict(full_hidden=q["hidden"],truncated_hidden=truncated["hidden"],
             full_probabilities=q["probabilities"],truncated_probabilities=truncated["probabilities"],
             full_gradients=q["gradients"],truncated_gradients=truncated["gradients"],
             full_input_gradient=q["input_gradient"],truncated_input_gradient=truncated["input_gradient"],
             full_initial_gradient=q["initial_gradient"],truncated_initial_gradient=truncated["initial_gradient"]))
    first=c.rnn_forward(X,p)
    second_zero=c.rnn_forward(seqs[1],p)
    second_leak=c.rnn_forward(seqs[1],p,first["hidden"][:,-1])
    add("reset-between-utterances","句界重設初態",dict(first_X=X,second_X=seqs[1],parameters=p),
        dict(first=first,second_reset=second_zero,second_carry=second_leak,
             second_probability_difference=second_leak["probabilities"]-second_zero["probabilities"]))
    masked=c.rnn_loss_backward(xb,yb,p,h0,mask)
    xzero=xb.copy();xzero[mask==0]=0
    masked_zero=c.rnn_loss_backward(xzero,yb,p,h0,mask)
    separate=[c.rnn_loss_backward(a,b,p,h0) for a,b in zip(seqs,labels)]
    weighted_grad={k:sum(lengths[i]/lengths.sum()*v["gradients"][k] for i,v in enumerate(separate)) for k in p}
    add("padding-mask","padding=99仍保留狀態與零輸入梯度",dict(X=xb,target=yb,mask=mask,lengths=lengths,parameters=p,h0=h0),
        dict(hidden=masked["hidden"],probabilities=masked["probabilities"],loss=masked["cross_entropy"],
             input_gradient=masked["input_gradient"],gradients=masked["gradients"],
             separate_frame_weighted_gradients=weighted_grad,
             zero_padding_hidden=masked_zero["hidden"],
             max_gradient_difference=max(float(np.max(np.abs(masked["gradients"][k]-weighted_grad[k]))) for k in p)))
    b=d["bidirectional"]
    bir=c.bidirectional_loss_backward(X,y,{k:p[k] for k in ["Wx","Wh","bh"]},b["backward"],b["output"])
    add("bidirectional","反向RNN先反序計算、再對回原時刻",dict(X=X,y=y,forward={k:p[k] for k in ["Wx","Wh","bh"]},**b),bir)
    regular=c.rnn_loss_backward(X,y,p,h0,l2=d["l2"])
    add("l2-regularization","資料梯度與L2各佔多少",dict(**s,l2=d["l2"]),
        dict(cross_entropy=q["cross_entropy"],regularization=regular["regularization"],objective=regular["objective"],
             data_gradients=q["gradients"],l2_gradients={k:regular["gradients"][k]-q["gradients"][k] for k in p},
             total_gradients=regular["gradients"]))
    clipped=c.clip_gradients(q["gradients"],d["clip"]["global_threshold"])
    element=c.clip_gradients(q["gradients"],d["clip"]["elementwise_threshold"],"elementwise")
    add("gradient-clipping","整體norm與逐格clipping",dict(gradients=q["gradients"],**d["clip"]),
        dict(global_clip=clipped,elementwise_clip=element,
             original_flat=c.flatten(q["gradients"]),global_flat=c.flatten(clipped["gradients"]),elementwise_flat=c.flatten(element["gradients"])))
    r=d["rmsprop"];current={k:v.copy() for k,v in p.items()};acc={k:np.zeros_like(v) for k,v in p.items()};steps=[]
    for t in range(r["steps"]):
        before={k:v.copy() for k,v in current.items()}
        z=c.rnn_loss_backward(X,y,current,h0)
        cg=c.clip_gradients(z["gradients"],r["clip_threshold"])
        new,newacc,disp=c.rmsprop_update(current,cg["gradients"],acc,r["learning_rate"],r["rho"],r["epsilon"])
        steps.append(dict(step=t+1,before=before,raw_gradients=z["gradients"],clipped_gradients=cg["gradients"],
                          gradient_norm=cg["norm"],clip_scale=cg["scale"],accumulator_before=acc,
                          accumulator_after=newacc,denominators={k:np.sqrt(v)+r["epsilon"] for k,v in newacc.items()},
                          displacement=disp,after=new,loss_before=z["cross_entropy"],
                          loss_after=c.rnn_loss_backward(X,y,new,h0)["cross_entropy"]))
        current,acc=new,newacc
    add("rmsprop-two-updates","RMSProp連做兩次更新",dict(**s,config=r),dict(steps=steps,final_parameters=current))
    newp=c.sgd_update(p,regular["gradients"],d["sgd_learning_rate"])
    newq=c.rnn_loss_backward(X,y,newp,h0,l2=d["l2"])
    add("sgd-all-parameters","一次SGD更新所有19參數",dict(**s,l2=d["l2"],learning_rate=d["sgd_learning_rate"]),
        dict(before=p,gradients=regular["gradients"],displacement={k:d["sgd_learning_rate"]*regular["gradients"][k] for k in p},
             after=newp,objective_before=regular["objective"],objective_after=newq["objective"],probabilities_after=newq["probabilities"]))
    chain=d["gradient_chain"];chains=[]
    for wh in chain["recurrences"]:
        pc=dict(Wx=np.array([[chain["input_weight"]]]),Wh=np.array([[wh]]),bh=np.array([0.]))
        cc=c.elman_forward(np.zeros((chain["length"],1)),pc)
        direct=np.zeros_like(cc["hidden"]);direct[:,-1]=cc["hidden"][:,-1]-chain["target"]
        cb=c.elman_backward(cc,pc,direct)
        chains.append(dict(recurrent_weight=wh,hidden=cc["hidden"],hidden_gradient=cb["total"],
                           input_gradient=cb["input_gradient"],initial_gradient=cb["initial_gradient"],
                           exact_initial_gradient=-chain["target"]*wh**chain["length"]))
    add("gradient-chain","八步相乘：消失與放大",chain,dict(cases=chains))
    lg=np.asarray(d["logits"]["values"]);lp=c.log_softmax(lg);pr=c.softmax(lg);tg=np.asarray(d["logits"]["targets"])
    zg=pr.copy();zg[np.arange(len(tg)),tg]-=1
    add("stable-softmax-and-tie","大logit與完整同分",d["logits"],
        dict(log_probabilities=lp,probabilities=pr,predictions=np.argmax(pr,axis=-1),
             losses=-lp[np.arange(len(tg)),tg],sum_loss_gradient=zg))
    cases=[]
    for phones in d["trim_cases"]:
        tt=c.trim_phones(phones)
        cases.append(dict(input=phones,indices=[p2i[k] for k in phones],characters="".join(p2ch[k] for k in phones),
                          **tt,trimmed_characters="".join(p2ch[k] for k in tt["trimmed"])))
    add("trim-phoneme-sequences","先壓連續重複，再去兩端sil",dict(cases=d["trim_cases"],phone_map=phone_map),dict(cases=cases))
    add("edit-distance-table","整張編輯距離表與最優回溯",d["distance"],c.edit_distance(**d["distance"]))
    add("mean-edit-distance","每句平均距離與兩種比例",d["metrics"],c.sequence_metrics(**d["metrics"]))
    smooth=[]
    for case in d["smoothing"]["cases"]:
        ids=[p2i[k] for k in case["phones"]]
        zz=c.majority_filter(ids,d["smoothing"]["radius"],d["smoothing"]["min_votes"])
        inv={v:k for k,v in p2i.items()};phones=[inv[k] for k in zz["labels"]]
        before=c.trim_phones(case["phones"])["trimmed"];after=c.trim_phones(phones)["trimmed"]
        smooth.append(dict(**case,index_trace=zz,smoothed_phones=phones,before=before,after=after,
                           distance_before=c.edit_distance(case["gold"],before)["distance"],
                           distance_after=c.edit_distance(case["gold"],after)["distance"]))
    add("smoothing-tradeoff","去掉短暫雜訊，也可能刪除真音素",d["smoothing"],dict(cases=smooth))
    candidates=d["validation_candidates"]
    order=sorted(range(len(candidates)),key=lambda i:(candidates[i]["mean_edit_distance"],candidates[i]["frame_cross_entropy"],candidates[i]["epoch"]))
    ce_order=sorted(range(len(candidates)),key=lambda i:(candidates[i]["frame_cross_entropy"],candidates[i]["epoch"]))
    add("validation-selection","按整句距離選checkpoint",dict(candidates=candidates,tie_keys=["mean_edit_distance","frame_cross_entropy","epoch"]),
        dict(ranking=order,selected=candidates[order[0]],ce_ranking=ce_order,ce_selected=candidates[ce_order[0]]))
    model=dict(activation="tanh",classes=s["classes"],parameters=c.jsonable(p),h0=s["h0"])
    serialized=json.dumps(model,ensure_ascii=False,separators=(",",":"))
    restored=json.loads(serialized);fr=c.rnn_forward(X,restored["parameters"],restored["h0"],activation=restored["activation"])
    csv=c.export_submission(d["submission"]["ids"],d["submission"]["phones"],p2ch)
    add("save-load-and-submit","保存模型、載入重算、輸出CSV",dict(model=model,X=X,submission=d["submission"],phone_map=phone_map),
        dict(serialized_model=serialized,restored_probabilities=fr["probabilities"],
             max_probability_difference=float(np.max(np.abs(f["probabilities"]-fr["probabilities"]))),submission_csv=csv))
    return dict(title="2015秋HW2：RNN語音序列",group_count=len(groups),conventions=d["conventions"],groups=groups)

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=LAB/"data.json")
    parser.add_argument("--output",type=Path,default=LAB/"results.json")
    parser.add_argument("--write-default-data",action="store_true")
    args=parser.parse_args()
    if args.write_default_data:
        args.data.parent.mkdir(parents=True,exist_ok=True)
        args.data.write_text(json.dumps(default_data(),ensure_ascii=False,indent=2),encoding="utf-8")
    data=json.loads(args.data.read_text(encoding="utf-8"))
    result=build_results(data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(c.jsonable(result),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(dict(groups=len(result["groups"]),output=str(args.output),
                         full_bptt_loss=result["groups"][6]["outputs"]["cross_entropy"]),ensure_ascii=False))

if __name__=="__main__":
    main()
