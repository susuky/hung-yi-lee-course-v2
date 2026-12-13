"""Recompute every fixed example from data.json."""
from pathlib import Path
import itertools,json,math
import numpy as np
import intro_core as C

def build_results(data):
    A=data["added"];G={}
    def put(key,title,inputs,outputs,source=None):
        G[key]={"title":title,"inputs":inputs,"outputs":outputs,"source":source or "new explicitly specified worked example"}
    w=np.array(data["original"]["course_grade_weights"]);v=np.array(data["grade_scenario"]["scores"])
    put("01_course_grade","三份作業與期末專題",{"weights":w,"scores":v,"pass_threshold":data["grade_scenario"]["pass_threshold"]},
        {"weighted_components":w*v,"total":float(w@v),"project_score_to_reach_threshold":float((data["grade_scenario"]["pass_threshold"]-w[:3]@v[:3])/w[3]),"effect_of_one_score_point":w},data["original"]["source_grade"])
    q=A["regression_candidates"];x=np.array(q["x"]);y=np.array(q["y"]);rows=[]
    for f in q["functions"]:
        p=np.polynomial.polynomial.polyval(x,f["coefficients"])
        rows.append({"name":f["name"],"prediction":p,"residual_prediction_minus_y":p-y,"squared_errors":(p-y)**2,"mse":C.mse(y,p)})
    put("02_regression_candidates","從三個候選函數挑一個",q,{"models":rows,"selected_index":int(np.argmin([r["mse"] for r in rows]))})
    q=A["least_squares"];X=np.column_stack([np.ones(len(q["x"])),q["x"]]);y=np.array(q["y"]);theta=np.array(q["theta"])
    p=X@theta;g=2*X.T@(p-y)/len(y);updated=theta-q["eta"]*g;fit=np.linalg.lstsq(X,y,rcond=None)[0]
    put("03_least_squares","同一個迴歸問題：一步梯度與完整最小平方法",q,{"design":X,"initial_prediction":p,"initial_mse":C.mse(y,p),"gradient":g,"updated_theta":updated,"updated_prediction":X@updated,"updated_mse":C.mse(y,X@updated),"normal_matrix":X.T@X,"normal_rhs":X.T@y,"least_squares_theta":fit,"least_squares_prediction":X@fit,"least_squares_mse":C.mse(y,X@fit),"least_squares_gradient":2*X.T@(X@fit-y)/len(y)})
    q=A["model_selection"];rows=[]
    for degree in q["degrees"]:
        V=np.vander(q["train_x"],degree+1,increasing=True);coef=np.linalg.lstsq(V,q["train_y"],rcond=None)[0]
        row={"degree":degree,"coefficients":coef}
        for split in ["train","valid","test"]:
            pred=np.polynomial.polynomial.polyval(q[split+"_x"],coef)
            row[split+"_prediction"]=pred;row[split+"_mse"]=C.mse(q[split+"_y"],pred)
        rows.append(row)
    selected=int(np.argmin([r["valid_mse"] for r in rows]))
    put("04_model_selection","訓練誤差最小與 validation 選模",q,{"models":rows,"selected_index":selected,"selected_degree":rows[selected]["degree"],"selected_test_mse":rows[selected]["test_mse"]})
    q=A["neuron"];x=np.array(q["x"]);w=np.array(q["w"]);terms=x*w;z=float(terms.sum()+q["b"]);p=float(C.sigmoid(z));d=p-q["target"]
    put("05_sigmoid_neuron","一個神經元的加總、sigmoid 與梯度",q,{"weighted_terms":terms,"preactivation":z,"probability":p,"sigmoid_derivative":p*(1-p),"bce":float(np.logaddexp(0,z)-q["target"]*z),"delta":d,"gradient_w":d*x,"gradient_b":d})
    q=A["xor"];out=C.mlp_forward(q["X"],q["weights"],q["biases"]);out["prediction"]=(out["probability"][:,0]>=.5).astype(int)
    put("06_xor","兩個 hidden neurons 拼出 XOR",q,out)
    q=A["linear_stack"];X=np.array(q["X"]);W1,W2=map(np.array,q["weights"]);b1,b2=map(np.array,q["biases"]);h=X@W1+b1
    put("07_linear_stack","多個線性層合併成一個線性層",q,{"hidden":h,"output":h@W2+b2,"effective_W":W1@W2,"effective_b":b1@W2+b2,"effective_output":X@(W1@W2)+(b1@W2+b2)})
    q=A["backprop"];out=C.mlp_bce_gradient(q["X"],q["y"],q["weights"],q["biases"]);Ws=[np.array(a)-q["eta"]*b for a,b in zip(q["weights"],out["gradient_weights"])];bs=[np.array(a)-q["eta"]*b for a,b in zip(q["biases"],out["gradient_biases"])]
    out["updated_weights"]=Ws;out["updated_biases"]=bs;out["updated"]=C.mlp_bce_gradient(q["X"],q["y"],Ws,bs)
    put("08_backprop","把平均 BCE 沿每條連線傳回去",q,out)
    q=A["parameter_counts"];rows=[]
    for h in q["shallow_widths"]:
        sizes=[q["input"],h,q["output"]];rows.append({"kind":"one hidden layer","sizes":sizes,"layer_parameters":[(a+1)*b for a,b in zip(sizes[:-1],sizes[1:])],"total":C.parameter_count(sizes)})
    for h in q["deep_widths"]:
        sizes=[q["input"]]+[h]*q["deep_hidden_layers"]+[q["output"]];rows.append({"kind":"three hidden layers","sizes":sizes,"layer_parameters":[(a+1)*b for a,b in zip(sizes[:-1],sizes[1:])],"total":C.parameter_count(sizes)})
    put("09_parameter_counts","深度、寬度與參數總數",q,{"rows":rows,"matched_pairs":[{"sizes":s,"parameters":C.parameter_count(s)} for s in q["paired_architectures"]]})
    q=A["sigmoid_step"];rows=[]
    for w in q["weights"]:
        z=w*(np.array(q["x"])-q["center"]);p=C.sigmoid(z)
        rows.append({"weight":w,"bias":-w*q["center"],"preactivation":z,"output":p,"derivative":w*p*(1-p),"ten_to_ninety_width":2*math.log(9)/w})
    put("10_sigmoid_step","把 sigmoid 拉成越來越陡的階梯",q,{"rows":rows})
    q=A["bump"];put("11_bump","兩個階梯相減",q,C.bump(q["x"],q["left"],q["right"],q["weight"],q["height"]))
    q=A["many_bumps"];rows=[]
    for n in q["bins"]:
        r=C.bumps_approximation(q["x"],n,q["weight"]);r["bins"]=n;r["mean_absolute_error"]=float(r["absolute_error"].mean());r["max_absolute_error_on_saved_grid"]=float(r["absolute_error"].max());rows.append(r)
    old=.2+.4*.3*.3+.3*math.sin(15*.3)+.05*math.cos(50*.3);new=float(C.target_curve(.3))
    put("12_many_bumps","用 logit 高度組合曲線",q,{"approximations":rows,"historical_formula_at_point3":old,"corrected_formula_at_point3":new},"Nielsen chapter4, corrected author formula; explicit boundary extension is added here")
    q=A["tower2d"];put("13_tower2d","兩個方向的凸起組成一座塔",q,C.tower(q["X"],q["bounds"],q["weight"],q["height"],q["bias"]))
    q=A["tower3d"];put("14_tower3d","三個方向：偏置變成負五半 h",q,C.tower(q["X"],q["bounds"],q["weight"],q["height"],q["bias"]))
    q=A["relu_quadratic"];put("15_relu_quadratic","一個 hidden layer 近似 x 平方",q,{"approximations":[{"n":n,**C.relu_quadratic(q["x"],n)} for n in q["n"]]})
    q=A["triangle_composition"];rows=[]
    for L in q["depths"]:
        out=np.array(q["x"],dtype=float);stages=[]
        for j in range(L):out=C.triangle(out);stages.append(out.copy())
        sizes=[1]+[3]*L+[1]
        rows.append({"depth":L,"stages":stages,"output":out,"number_of_linear_regions_on_open_interval":2**L,"one_hidden_layer_unit_lower_bound":2**L-1,"dense_architecture":sizes,"dense_parameters":C.parameter_count(sizes)})
    put("16_triangle_composition","重複使用三角形函數",q,{"rows":rows})
    q=A["deep_derivative"];rows=[]
    for w in q["weights"]:
        for L in q["depths"]:
            a=q["hidden_initial"];acts=[a];zs=[];local=[]
            for j in range(L):
                z=w*a-w/2;a=float(C.sigmoid(z));zs.append(z);acts.append(a);local.append(w*a*(1-a))
            rows.append({"weight":w,"bias":-w/2,"depth":L,"activations":acts,"preactivations":zs,"local_derivatives":local,"input_derivative":float(np.prod(local))})
    put("17_deep_derivative","相同輸出，不同梯度路徑",q,{"rows":rows})
    q=A["softmax"];p=C.softmax(q["logits"]);g=p.copy();g[q["target_index"]]-=1
    put("18_softmax","把三個分數正規化",q,{"probability":p,"cross_entropy":-math.log(p[q["target_index"]]),"gradient_logits":g,"temperatures":[{"temperature":t,"probability":C.softmax(np.array(q["logits"])/t)} for t in q["temperature"]]})
    q=A["pca"];put("19_pca","不先給類別，找最大的變化方向",q,C.pca(q["X"]))
    q=A["kmeans"];put("20_kmeans","交替分群與移動中心",q,C.kmeans(q["X"],q["initial"],q["steps"]))
    q=A["autoencoder"];X=np.array(q["X"]);w=np.array(q["w"]);code=X@w;recon=code[:,None]*w;res=(recon-X)/len(X);g=X.T@res@w+res.T@X@w;new=w-q["eta"]*g;newcode=X@new;newrecon=newcode[:,None]*new
    put("21_autoencoder","從重建誤差學一維表示",q,{"code":code,"reconstruction":recon,"loss":float(.5*np.mean(((recon-X)**2).sum(axis=1))),"gradient":g,"updated_w":new,"updated_code":newcode,"updated_reconstruction":newrecon,"updated_loss":float(.5*np.mean(((newrecon-X)**2).sum(axis=1)))})
    q=A["bandit"];p=C.softmax(q["logits"]);a=q["chosen_action"];adv=q["reward"]-q["baseline"];g=-p;g[a]+=1;g*=adv;new=np.array(q["logits"])+q["eta"]*g
    put("22_bandit","收到回饋後調整選擇機率",q,{"probability_before":p,"advantage":adv,"ascent_gradient":g,"updated_logits":new,"probability_after":C.softmax(new),"sample_objective_before":adv*math.log(p[a]),"sample_objective_after":adv*math.log(C.softmax(new)[a])})
    q=A["returns"];rows=[]
    for gamma in q["gamma"]:
        terms=[[gamma**(k-t)*q["rewards"][k] for k in range(t,len(q["rewards"]))] for t in range(len(q["rewards"]))]
        rows.append({"gamma":gamma,"terms":terms,"returns":[sum(x) for x in terms]})
    put("23_returns","最後才拿到回饋時，前面的動作分到多少",q,{"rows":rows})
    q=A["threshold_metrics"];put("24_threshold_metrics","調門檻時一起看錯誤代價",q,{"rows":C.threshold_metrics(q["probability"],q["y"],q["thresholds"],q["false_positive_cost"],q["false_negative_cost"])})
    q=A["ranking"];rows=[]
    for perm in itertools.permutations(range(len(q["items"]))):
        terms=[q["position_discount"][i]*q["relevance"][j] for i,j in enumerate(perm)]
        rows.append({"permutation":list(perm),"item_order":[q["items"][j] for j in perm],"terms":terms,"score":sum(terms)})
    put("25_ranking","整個排列是一個輸出",q,{"candidates":rows,"winner_index":int(np.argmax([r["score"] for r in rows]))})
    q=A["sequence"];put("26_sequence","三個詞一起決定標籤",q,C.enumerate_sequence(q["unary"],q["transition"],q["start"],q["end"]))
    q=A["segmentation"];out=C.enumerate_segmentation(q["unary"],q["edges"],q["weights"]);out["independent_pixel_prediction"]=np.argmax(q["unary"],axis=1)
    put("27_segmentation","四個像素的十六種切法",q,out)
    q=A["structured_update"];before=C.enumerate_segmentation(q["unary"],q["edges"],q["weights"]);fg=C.segmentation_features(q["gold"],q["unary"],q["edges"]);fp=C.segmentation_features(before["winner"],q["unary"],q["edges"]);direction=fg-fp;new=np.array(q["weights"])+q["eta"]*direction
    put("28_structured_update","評分、推論、更新在同一個例子裡",q,{"before":before,"gold_features":fg,"predicted_features":fp,"ascent_direction":direction,"updated_weights":new,"after":C.enumerate_segmentation(q["unary"],q["edges"],new)})
    q=A["hierarchy"];paths=q["paths"];loss=np.zeros((len(paths),len(paths)))
    for i,a in enumerate(paths):
        for j,b in enumerate(paths):
            common=0
            for x,y in zip(a,b):
                if x!=y:break
                common+=1
            loss[i,j]=len(a)+len(b)-2*common
    risk=loss@np.array(q["probability"])
    put("29_hierarchy","猜錯一個葉節點，要走幾條邊才回到正解",q,{"loss_matrix":loss,"gold_loss_row":loss[q["labels"].index(q["gold"])],"expected_risk_by_prediction":risk,"minimum_risk_index":int(np.argmin(risk)),"map_index":int(np.argmax(q["probability"]))})
    q=A["detection"];phi=np.array(q["features"]);terms=phi*np.array(q["weights"]);scores=terms.sum(axis=1)
    put("30_detection","從候選框挑出整個位置",q,{"weighted_terms":terms,"scores":scores,"ious":[C.box_iou(b,q["gold_box"]) for b in q["boxes"]],"winner_index":int(np.argmax(scores))})
    tables=data["original"]["le2012_tables"];rows=[]
    for name,v in tables["table2"]["rows"].items():
        previous,no_pretrain,pretrain=v
        rows.append({"dataset":name,"percentage_point_gain":pretrain-previous,"relative_accuracy_gain_percent":100*(pretrain-previous)/previous,"relative_error_reduction_percent":100*(pretrain-previous)/(100-previous),"pretraining_gain_over_same_architecture_percentage_points":pretrain-no_pretrain})
    put("31_le2012_tables","Google Brain 原表的百分點與相對改善",tables,{"imagenet_comparisons":rows},"Le et al.2012 physical p7 Tables1 and2; table sections kept separately")
    q=A["checkerboard"];X=np.array(q["X"]);u=X[:,0]+X[:,1];v=X[:,0]-X[:,1];cu=np.cos(2*np.pi*u);cv=np.cos(2*np.pi*v)
    put("32_checkerboard","實訓資料的明確生成規則",q,{"u":u,"v":v,"cos_u":cu,"cos_v":cv,"product":cu*cv,"labels":C.checkerboard_labels(X)})
    return C.jsonable({"schema":"mlintro_spring_2015_v1","group_count":len(G),"groups":G})

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default=str(Path(__file__).with_name("data.json")))
    parser.add_argument("--output",default=str(Path(__file__).with_name("results.json")))
    args=parser.parse_args()
    data=json.loads(Path(args.data).read_text(encoding="utf-8"))
    result=build_results(data);Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print("Wrote",result["group_count"],"fixed groups to",args.output)
