"""Twenty fully specified small examples for Fall 2015 HW1."""
from pathlib import Path
import argparse, copy, itertools, json, math
import numpy as np
from hw1_core import (jsonable,save_json,sigmoid,log_softmax,read_map,utterance_id,
    frame_number,align_labels,fit_standardizer,transform,splice,forward,loss_grad,momentum_step)

LAB=Path(__file__).resolve().parent
def load_data(path=None):
    return json.loads(Path(path or LAB/"data.json").read_text(encoding="utf-8"))
def params(d):return {k:np.asarray(v,dtype=float) for k,v in d.items()}

def build(out_dir=None,data=None):
    d=copy.deepcopy(data or load_data());groups={}
    phone_rows=read_map(LAB/"maps/48_39.map");state_rows=read_map(LAB/"maps/state_48_39.map")
    phone_map=dict(phone_rows);state_map={int(row[0]):row[1:] for row in state_rows}
    def put(gid,title,pages,inputs,outputs,origin="本講義明列的小算例"):
        groups[gid]={"id":gid,"title":title,"pdf_pages":pages,"origin":origin,"inputs":jsonable(inputs),"outputs":jsonable(outputs)}
    q=d["geometry"];window=int(q["sample_rate"]*q["window_ms"]/1000);shift=int(q["sample_rate"]*q["shift_ms"]/1000)
    total=int(q["sample_rate"]*q["duration_seconds"]);starts=list(range(0,total-window+1,shift))
    put("01-frame-geometry","一秒聲音如何變成frame與context", [5,15,70,71],q,
        {"samples":total,"window_samples":window,"shift_samples":shift,"frame_count":len(starts),
         "frame_starts_samples":starts,"last_frame_end_exclusive":starts[-1]+window,
         "context_frames":2*q["context_radius"]+1,
         "context_features":q["feature_dim"]*(2*q["context_radius"]+1),
         "full_context_duration_ms":q["window_ms"]+2*q["context_radius"]*q["shift_ms"]})
    q=d["alignment"];labels=dict(q["lab_rows"])
    grouped={}
    for fid in q["ids"]:grouped.setdefault(utterance_id(fid),[]).append(fid)
    for v in grouped.values():v.sort(key=frame_number)
    put("02-frame-id-and-label-join","用ID對齊，不靠檔案列序", [40,41,42],q,
        {"aligned_labels":align_labels(q["ids"],labels),"utterances_in_first_seen_order":grouped,
         "parsed":[{"id":fid,"utterance":utterance_id(fid),"frame":frame_number(fid)} for fid in q["ids"]]})
    q=d["mapping_example"];gold=[phone_map[s] for s in q["gold48"]];pred=[phone_map[s] for s in q["pred48"]]
    counts48={p:sum(r[1]==p for r in state_rows) for p,_ in phone_rows}
    counts39={p:sum(r[2]==p for r in state_rows) for p in sorted(set(phone_map.values()))}
    put("03-phone-maps","把1943／48類映射到39類", [17,21,43],{"example":q,"map48_to39":phone_rows,"state_map":state_rows},
        {"num_states":len(state_rows),"num_phone48":len(phone_rows),"num_phone39":len(counts39),
         "state_count_by_phone48":counts48,"state_count_by_phone39":counts39,
         "selected_state_rows":[[sid,*state_map[sid]] for sid in q["state_ids"]],
         "gold39":gold,"pred39":pred,
         "correct48":sum(a==b for a,b in zip(q["gold48"],q["pred48"])),
         "correct39":sum(a==b for a,b in zip(gold,pred)),"total":len(gold)},
        "原MAP完整保存；accuracy比較採明列8個新frame")
    q=d["posterior"];p39={}
    for label,prob in zip(q["classes48"],q["probabilities"]):p39[phone_map[label]]=p39.get(phone_map[label],0)+prob
    i=int(np.argmax(q["probabilities"]));keys=list(p39)
    put("04-map-argmax-or-sum","先argmax再map，或先加總再決策",[21],q,
        {"argmax48":q["classes48"][i],"mapped_argmax48":phone_map[q["classes48"][i]],
         "posterior39":p39,"argmax39_after_sum":keys[int(np.argmax(list(p39.values())))]})
    q=d["scaling"];stats=fit_standardizer(q["train"]);wrong=fit_standardizer(q["train"]+q["validation"])
    put("05-training-only-standardization","平均與尺度從train算",[19,64],q,
        {"train_statistics":stats,"train_transformed":transform(q["train"],stats),
         "validation_transformed":transform(q["validation"],stats),"pooled_statistics_for_contrast":wrong})
    q=d["context"];values,sources=splice(q["ids"],q["x"],q["radius"])
    put("06-context-boundaries","context留在原本那一句",[66,70,71],q,
        {"spliced":values,"source_ids":sources,"shape":list(values.shape)})
    arch=[]
    for q in d["architectures"]:
        rows=[]
        for i,(a,b) in enumerate(zip(q["widths"][:-1],q["widths"][1:])):
            rows.append({"layer":i+1,"input":a,"output":b,"weights":a*b,"bias":b,"total":a*b+b})
        total=sum(r["total"] for r in rows)
        arch.append({"name":q["name"],"layers":rows,"parameters":total,"float32_parameter_bytes":4*total,
                     "float32_parameter_MiB":4*total/1024**2})
    put("07-baseline-parameter-counts","兩個原baseline逐層清點",[22,69,71],d["architectures"],arch,"原表架構；參數量另計")
    q=d["initialization"];std=math.sqrt(q["variance"]);zero={k:np.zeros_like(v) for k,v in params(d["network"]["parameters"]).items()}
    zero_trace=loss_grad(d["network"]["x"],d["network"]["y"],zero)
    put("08-initialization-variance","variance與standard deviation要填對",[10,69,71],q,
        {"gaussian_std":std,"weights_from_given_normal_samples":std*np.array(q["standard_normal_samples"]),
         "uniform_variance":(q["uniform_high"]-q["uniform_low"])**2/12,
         "all_zero_example_parameters":zero,"all_zero_gradients":zero_trace["gradients"],
         "all_zero_hidden":zero_trace["forward"]["h"]})
    q=d["network"];p=params(q["parameters"]);f=forward(q["x"],p)
    put("09-complete-forward","15個參數，兩筆前向",[11,22,23],q,f)
    ce=loss_grad(q["x"],q["y"],p);updated={k:p[k]-q["learning_rate"]*ce["gradients"][k] for k in p}
    put("10-cross-entropy-backward","softmax CE全梯度與同步更新",[12,13,23],q,
        {**ce,"learning_rate":q["learning_rate"],"after":updated,"after_loss":loss_grad(q["x"],q["y"],updated)["loss"]})
    mse=loss_grad(q["x"],q["y"],p,"sigmoid_half_mse");updated_mse={k:p[k]-q["learning_rate"]*mse["gradients"][k] for k in p}
    put("11-source-mse-backward","對照原p12的sigmoid半平方誤差",[12],q,
        {**mse,"learning_rate":q["learning_rate"],"after":updated_mse,"after_loss":loss_grad(q["x"],q["y"],updated_mse,"sigmoid_half_mse")["loss"]})
    q=d["momentum"];p=params(d["network"]["parameters"]);v=params(q["previous_velocity"]);eta=q["learning_rate"];steps=[]
    for order in q["batch_orders"]:
        x=np.asarray(d["network"]["x"])[order];y=np.asarray(d["network"]["y"])[order]
        trace=loss_grad(x,y,p,weight_decay=q["weight_decay"])
        new_p,new_v=momentum_step(p,trace["regularized_gradients"],v,eta,q["momentum"])
        steps.append({"batch":order,"eta":eta,"before":p,"velocity_before":v,"trace":trace,"velocity_after":new_v,"after":new_p})
        p,v=new_p,new_v;eta*=q["decay"]
    put("12-momentum-two-batches","momentum、weight decay與batch更新",[66,69,71],{"network":d["network"],"optimizer":q},{"steps":steps,"next_eta":eta})
    q=d["schedule"];batches=math.ceil(q["train_examples"]/q["batch_size"])
    steps=sorted(set(q["display_steps"]+[batches*q["epochs"]]))
    schedule=[{"completed_updates":t,"eta_next":q["eta0"]*q["decay"]**t} for t in steps]
    put("13-per-batch-lr-decay","每batch的.9999究竟衰減多少",[69],q,
        {"batches_per_epoch":batches,"updates":batches*q["epochs"],"schedule":schedule,
         "after_epochs_correct":q["eta0"]*q["decay"]**(batches*q["epochs"]),
         "after_epochs_if_mistakenly_epoch_decay":q["eta0"]*q["decay"]**q["epochs"]})
    q=d["stable"];lp=log_softmax(q["logits"]);p=np.exp(lp);target=np.eye(p.shape[1])[q["gold"]]
    put("14-stable-log-probability","logit到±1000仍能算CE",[65],q,
        {"logp":lp,"probabilities":p,"per_example_loss":-lp[np.arange(len(p)),q["gold"]],
         "mean_ce":float(-lp[np.arange(len(p)),q["gold"]].mean()),"dlogits":(p-target)/len(p),
         "stable_sigmoid":sigmoid(q["sigmoid_inputs"])})
    q=d["dropout"];h=np.array(q["h"]);drop=q["drop_probability"];W=np.array(q["classifier_W"]);b=np.array(q["classifier_b"])
    actual=h*np.array(q["mask"])/(1-drop);cases=[];eh=np.zeros_like(h);ep=np.zeros((h.shape[0],len(b)))
    for bits in itertools.product([0,1],repeat=h.size):
        mask=np.array(bits).reshape(h.shape);pr=(1-drop)**sum(bits)*drop**(len(bits)-sum(bits))
        used=h*mask/(1-drop);prob=np.exp(log_softmax(used@W+b))
        eh+=pr*used;ep+=pr*prob
        cases.append({"mask":mask,"probability":pr,"h_used":used,"class_probabilities":prob})
    put("15-dropout-all-masks","明定drop=.25，完整列16種mask",[52,71],q,
        {"selected_h_used":actual,"selected_probabilities":np.exp(log_softmax(actual@W+b)),
         "inference_probabilities":np.exp(log_softmax(h@W+b)),"all_masks":cases,
         "expected_h_used":eh,"expected_training_probabilities":ep,
         "difference_from_inference":ep-np.exp(log_softmax(h@W+b)),
         "mask_probability_sum":sum(c["probability"] for c in cases)})
    q=d["batch_mean"];loss=np.array(q["losses"]);grad=np.array(q["gradients"]);parts=[];start=0
    for n in q["batch_sizes"]:
        parts.append({"n":n,"mean_loss":float(loss[start:start+n].mean()),"mean_gradient":grad[start:start+n].mean(axis=0)});start+=n
    put("16-short-batch-averaging","3＋1筆的batch不能各占一半",[23,66],q,
        {"batches":parts,"whole_mean_loss":float(loss.mean()),"whole_mean_gradient":grad.mean(axis=0),
         "incorrect_equal_batch_mean":sum(x["mean_loss"] for x in parts)/len(parts),
         "incorrect_equal_batch_gradient":np.mean([x["mean_gradient"] for x in parts],axis=0)})
    q=d["selection"];best=math.inf;best_epoch=None;trace=[]
    for i,epoch in enumerate(q["epochs"]):
        select=q["validation_ce"][i]<best
        if select:best=q["validation_ce"][i];best_epoch=epoch
        trace.append({"epoch":epoch,"validation_ce":q["validation_ce"][i],"selected":select,"best_epoch_so_far":best_epoch})
    put("17-validation-selection","保留validation較好的那一輪",[19,23],q,
        {"trace":trace,"selected_epoch":best_epoch,"selected_validation_ce":best})
    q=d["accuracy_csv"];gold=[phone_map[s] for s in q["gold48"]];pred=[phone_map[s] for s in q["pred48"]]
    labels=sorted(set(gold+pred));cm=np.zeros((len(labels),len(labels)),dtype=int)
    for a,b in zip(gold,pred):cm[labels.index(a),labels.index(b)]+=1
    put("18-accuracy-and-csv","每個frame一列，39-phone評分",[20,21,44],q,
        {"gold39":gold,"pred39":pred,"correct48":sum(a==b for a,b in zip(q["gold48"],q["pred48"])),
         "correct39":sum(a==b for a,b in zip(gold,pred)),"total":len(gold),
         "frame_accuracy39":sum(a==b for a,b in zip(gold,pred))/len(gold),
         "confusion_label_order":labels,"confusion_true_rows_predicted_columns":cm,
         "csv":"Id,Prediction\n"+"".join(fid+","+phone+"\n" for fid,phone in zip(q["ids"],pred))})
    q=d["quadratic"];paths=[]
    for eta in q["learning_rates"]:
        theta=q["theta0"];states=[]
        for t in range(q["updates"]+1):
            states.append({"step":t,"theta":theta,"cost":.5*theta*theta,"gradient":theta})
            theta=theta-eta*theta
        paths.append({"learning_rate":eta,"states":states})
    put("19-learning-rate-and-descent","把原下降示意圖代入具體二次函數",[13],q,{"objective":"C(theta)=theta^2/2","paths":paths})
    q=d["grading"];scores=[]
    for acc in q["example_accuracies"]:
        deficit=max(0,100*(q["baseline"]-acc))
        scores.append({"accuracy":acc,"below_baseline_percentage_points":deficit,"accuracy_component_points":q["accuracy_points"]-deficit})
    late=[{"late_hours":h,"rounded_hours":math.ceil(h),"multiplier":2**(-math.ceil(h)/q["half_life_hours"])} for h in q["late_hours"]]
    put("20-grading-examples","只代入原文可確定的分項規則",[48,49,50,51,52,53,68],q,
        {"accuracy_examples":scores,"late_half_life_interpretation":late,
         "report_internal_percent":[10,40,50],
         "original_top_level_percent":[60,40,20],
         "original_top_level_sum":120,
         "original_ambiguity":"p50未定義Implementation20與其他分項的包含關係，不推導最終總成績。"})
    result={"title":"104-1 HW1完整小算例","conventions":d["conventions"],"group_count":len(groups),"groups":groups}
    if out_dir is not None:
        out=Path(out_dir);out.mkdir(parents=True,exist_ok=True);save_json(out/"results.json",result);save_json(out/"data.json",d)
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path);ap.add_argument("--out",type=Path,default=LAB)
    a=ap.parse_args();r=build(a.out,load_data(a.data));print("COMPLETE",r["group_count"],"groups",a.out)
