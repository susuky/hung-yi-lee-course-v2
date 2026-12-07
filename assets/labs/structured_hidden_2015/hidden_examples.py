"""Recompute all forty fixed examples. No training runs are started here."""
from pathlib import Path
import itertools
import json
import math
import numpy as np
from hidden_core import *
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
PREFIX="20261122-structured-hidden-2015-full"


def run_examples():
    groups=[]
    def add(key,title,inputs,outputs,scope="講義新增固定算例",pages=None):
        groups.append({"number":len(groups)+1,"id":key,"title":title,
                       "scope":scope,"lecture_pdf_pages":pages or [],
                       "inputs":inputs,"outputs":outputs})
    # 01: coordinates and candidate count
    H,W=4,5;bb=boxes(H,W)
    add("rectangle_domain","像素邊界與所有矩形",
        {"height_pixels":H,"width_pixels":W,"coordinate_order":["left","top","right","bottom"],
         "convention":"half-open; integer boundaries 0..width and 0..height"},
        {"boxes":bb,"count":len(bb),"pixel_count_formula":math.comb(H+1,2)*math.comb(W+1,2),
         "lecture_grid_lines_M4_N5_count":math.comb(4,2)*math.comb(5,2)},pages=[8])
    # 02
    gold=np.array([1,1,4,4]);cand=np.array([[1,1,4,4],[2,1,5,4],[0,0,2,2],[0,0,5,5],[4,4,5,5],[1,1,2,4]])
    ii=np.array([intersection(x,gold) for x in cand]);aa=np.array([area(x) for x in cand])
    ov=all_iou(cand,gold)
    add("iou_boxes","交集、聯集與六個損失",
        {"gold":gold,"candidates":cand},
        {"areas":aa,"gold_area":area(gold),"intersection":ii,
         "union":aa+area(gold)-ii,"iou":ov,"loss":1-ov},pages=[11])
    # 03
    rgb=np.array([[[1,0,0],[0,1,0],[0,0,1],[.5,.5,0]],
                  [[1,0,0],[1,1,0],[0,1,1],[0,0,1]],
                  [[.2,.2,.2],[.8,.8,.8],[1,0,1],[0,1,0]]],dtype=float)
    region=np.array([1,0,3,2]);centers=np.eye(3)
    cf=color_features(rgb,region,centers)
    add("color_region","框內外顏色與圖樣計數",
        {"image":rgb,"box":region,"visual_centers":centers,"ties":"lowest center index"},
        cf,pages=[7])
    # 04
    descriptors=np.array([[0,0],[.1,.2],[1,.9],[.8,1.1],[2,0],[1.9,.1],[.5,.5],[1.5,.5]])
    vocab=np.array([[0,0],[1,1],[2,0]])
    dist=((descriptors[:,None,:]-vocab[None,:,:])**2).sum(-1)
    assignments=dist.argmin(1);hist=np.bincount(assignments,minlength=3)
    add("visual_word_quantization","從描述子到 visual-word 直方圖",
        {"descriptors":descriptors,"centers":vocab,"ties":"lowest center index",
         "regional_indices":[0,1,3,6]},
        {"distance_squared":dist,"assignments":assignments,"counts":hist,
         "normalized":hist/len(descriptors),
         "regional_counts":np.bincount(assignments[[0,1,3,6]],minlength=3)},pages=[7])
    # 05
    allrgb=boxes(3,4);integ=integral_image(rgb);sums=rectangle_sums(integ,allrgb)
    add("integral_image","一張累積表重用於全部六十個框",
        {"image":rgb,"boxes":allrgb},{"integral":integ,"rectangle_sums":sums},pages=[7,8])
    # 06
    pix=np.array([[-1,.2,-.5,.1,-.6],[-.8,1.4,1.1,-.2,-.7],
                  [-.6,1.2,1.5,-.4,-.9],[-.2,-.3,.1,-.2,-.1]])
    domain=boxes(4,5);scores=rectangle_sums(integral_image(pix),domain);best=int(scores.argmax())
    add("enumerate_pixel_scores","逐框計算與最高分矩形",
        {"pixel_scores":pix,"boxes":domain},
        {"scores":scores,"best_index":best,"best_box":domain[best],"best_score":scores[best]},pages=[8,9,22])
    # 07,08
    bbplain=branch_bound(pix)
    add("branch_bound","用上下界安全排除一批矩形",
        {"pixel_scores":pix},bbplain,pages=[22])
    bbtruth=[1,1,3,3];aug=scores+1-all_iou(domain,bbtruth);augidx=int(aug.argmax())
    bbaug=branch_bound(pix,bbtruth)
    add("branch_bound_loss_augmented","加上 IoU 損失後的矩形搜尋",
        {"pixel_scores":pix,"gold":bbtruth},
        {"search":bbaug,"all_augmented_scores":aug,"enumerated_best_index":augidx,
         "enumerated_best_box":domain[augidx],"enumerated_best_score":aug[augidx]},pages=[16,22])
    # 09,10 original illustrative values
    original_scores=np.array([1.1,.3,-1.5,8.2,10.1,5.6])
    add("lecture_six_scores","原課六個示意分數",
        {"scores":original_scores,"order":"left column top-to-bottom, then right column top-to-bottom"},
        {"winner":int(original_scores.argmax()),"maximum":original_scores.max()},
        "原課示意數字；沒有對應的像素特徵與已訓練權重",pages=[9])
    first_loss=np.array([.9,.25,1,.88,1,1]);second_aug=np.array([.97,1.25,-.99,1.55,1.01,-1.10])
    add("lecture_two_rounds","原片的第一輪同分與第二輪新候選",
        {"w0_scores":np.zeros(6),"first_losses":first_loss,"second_augmented":second_aug},
        {"first_tied_maxima":np.flatnonzero(first_loss==first_loss.max()),
         "lecture_first_selected":5,"second_selected":int(second_aug.argmax()),
         "implied_second_model_scores":second_aug-first_loss},
        "原課示意數字；減法只對齊兩頁相同六個示意候選",pages=[18,20])
    # 11
    ww=np.array([-2,-1,0,1,2.]);sl=1+abs(ww)
    conflict=solve_qp([[1],[-1]],[1,1],[0,0],1,.7)
    add("incompatible_margins","相反方向的兩條間隔",
        {"A":[[1],[-1]],"loss":[1,1],"C":.7,"examined_w":ww},
        {"minimum_slack":sl,"objectives":.5*ww**2+.7*sl,"solution":conflict},pages=[12,13])
    # 12
    ss=np.array([.8,.65,.3]);ll=np.array([0,.2,.9]);ag=ss+ll
    add("slack_as_maximum","每張圖只需一個最壞違反量",
        {"scores":ss,"losses":ll,"gold":0},
        {"augmented":ag,"raw_score_winner":int(ss.argmax()),
         "loss_augmented_winner":int(ag.argmax()),
         "minimum_slack":max(0,float(ag.max()-ss[0]))},pages=[13,14])
    # fixed finite QP shared by13-19
    phi=np.array([[[1,.3,.2],[.2,.8,.1],[-.5,.2,.7],[.7,-.4,.3]],
                  [[.2,1,.4],[.8,.1,.2],[.1,-.5,.8],[-.4,.7,.1]]])
    truth=np.array([0,0]);loss=np.array([[0,6/7,1,2/3],[0,6/7,1,2/3]],float)
    A,b,own,ids=constraints_from_features(phi,truth,loss)
    qp=solve_qp(A,b,own,2,.7)
    qinputs={"features":phi,"gold_indices":truth,"losses":loss,"C_per_example":.7,
             "objective":".5||w||^2 + C sum_i xi_i","constraint_ids":ids}
    add("full_box_qp","兩張圖、六條限制的完整 QP",qinputs,
        {"A":A,"b":b,"owners":own,"solution":qp,"scores":phi@qp["w"]},pages=[14])
    add("qp_dual_kkt","對偶乘子與每一條 KKT 條件",
        {"A":A,"b":b,"owners":own,"n_examples":2,"C":.7},
        {"alpha":qp["alpha"],"w_from_dual":A.T@qp["alpha"],
         "alpha_sum_per_example":np.bincount(own,weights=qp["alpha"],minlength=2),
         "slack_dual":qp["slack_dual"],"stationarity":qp["stationarity"],
         "constraint_residual":qp["constraint_residual"],"complementarity":qp["complementarity"],
         "slack_complementarity":qp["slack_complementarity"],
         "primal":qp["primal"],"dual":qp["dual"],"gap":qp["duality_gap"]},pages=[14,15])
    cp=cutting_plane(phi,truth,loss,.7)
    add("cutting_plane_trace","從空集合開始完整走一次 cutting plane",qinputs,cp,pages=[15,16,17,18,19,20,21])
    # 16
    add("qa_already_satisfied","最高分候選已被 slack 涵蓋",
        {"gold_score":.8,"candidate_scores":[.65,.3],"candidate_losses":[.2,.9],"current_slack":.5},
        {"augmented":[.85,1.2],"candidate":1,"violation":1.2-.8-.5,
         "should_add":False,"correct_add_rule":"max_y[loss+score_y]-score_gold-xi > tolerance"},
        "講義新增數值，對應原片問答的停止條件",pages=[16,20])
    # 17
    Cs=[.01,.05,.1,.3,.7,1.,3.,10.]
    qpath=[{"C":c,**solve_qp(A,b,own,2,c)} for c in Cs]
    add("regularization_path","改 C 後權重與 slack 如何變化",
        {"A":A,"b":b,"owners":own,"C_values":Cs},{"solutions":qpath},pages=[14])
    # 18
    sub=[{2},{2}];aa,bl,oi,ii=constraints_from_features(phi,truth,loss,sub)
    limited=solve_qp(aa,bl,oi,2,.7);lc=phi@limited["w"];lv=(lc+loss).max(1)-lc[:,0]-limited["slack"]
    add("sampled_candidate_gap","只看少數負框時漏掉的限制",
        {"features":phi,"gold":truth,"losses":loss,"sampled_working_sets":[[2],[2]],"C":.7},
        {"restricted":limited,"all_scores":lc,"all_violation":lv,"full_qp_objective":qp["primal"]},pages=[16,22])
    # 19
    scale=3.;equivalent_w=qp["w"]/scale;scaled=solve_qp(A*scale,b,own,2,.7)
    add("feature_scaling","同分數重參數化與重新訓練",
        {"features":phi,"scale":scale,"original_w":qp["w"],"C":.7},
        {"equivalent_w":equivalent_w,"original_scores":phi@qp["w"],
         "equivalent_scores":(phi*scale)@equivalent_w,
         "original_regularizer":.5*np.dot(qp["w"],qp["w"]),
         "equivalent_regularizer":.5*np.dot(equivalent_w,equivalent_w),
         "retrained_scaled_solution":scaled},pages=[7,14,30])
    # 20 primary table
    cl=["bike","bus","car","cat","cow","dog","horse","motorbike","person","sheep"]
    st=np.array([.472,.342,.336,.300,.275,.150,.211,.397,.107,.204])
    bi=np.array([.403,.224,.256,.228,.114,.173,.137,.308,.104,.099])
    add("blaschko_historical","原論文十類 AP 與同條件比較",
        {"classes":cl,"structured_AP":st,"binary_AP":bi,"cow_EER_performance":[96.1,95.3,97.1,97.3,98.2]},
        {"AP_difference":st-bi,"strict_wins":int((st>bi).sum()),"structured_mean":st.mean(),"binary_mean":bi.mean()},
        "Blaschko2008 Tables1/2，保留正文中的資料切分與後處理條件",pages=[22])
    # 21,22
    heads=np.array([[.1,.09,.02],[999999.,1000000.,999998.]])
    joint=np.unravel_index(heads.argmax(),heads.shape)
    add("independent_head_counterexample","各自排對仍會跨模型選錯",
        {"test_head_scores":heads,"gold_box_index":0,"lecture_within_group_pairs":[[.1,.09],[1000000.,999999.]]},
        {"per_head_winners":heads.argmax(1),"joint_head":joint[0],"joint_box":joint[1]},
        "原課尺度數字加上明列的測試表；測試表為講義新增",pages=[27,28,29,30])
    affine=np.array([[10,0],[.00000001,-.01]])
    transformed=heads*affine[:,0,None]+affine[:,1,None]
    pair=np.unravel_index(transformed.argmax(),transformed.shape)
    add("head_affine_rescaling","保留群內順序的分數縮放",
        {"head_scores":heads,"positive_scales":affine[:,0],"offsets":affine[:,1]},
        {"transformed":transformed,"per_head_winners":transformed.argmax(1),"joint_winner":pair},pages=[30])
    # 23
    raw=np.array([[.8,-.2,1.],[-.3,.6,1.]])
    block=block_features(raw,2);whead=np.array([.5,.2,-.1,-.4,.3,.2])
    add("joint_block_feature","把兩個外觀模型放進同一個向量",
        {"region_features":raw,"heads":2,"w":whead},
        {"block_features":block,"scores":block@whead,"regularizer":.5*np.dot(whead,whead),
         "regularizer_by_head":.5*(whead.reshape(2,3)**2).sum(1)},pages=[31])
    # 24 supervised heads (original scope: wrong boxes, either head)
    typ=np.array([0,1]);bphi=block_features(phi,2);jointA=[];jointb=[];jointown=[];jid=[]
    for i in range(2):
        for j in range(1,4):
            for h in range(2):
                jointA.append(bphi[i,0,typ[i]]-bphi[i,j,h]);jointb.append(loss[i,j]);jointown.append(i);jid.append((i,j,h))
    jq=solve_qp(jointA,jointb,jointown,2,1.2)
    add("joint_known_head_qp","有外觀標記時的聯合限制",
        {"features":phi,"gold_box":[0,0],"known_heads":typ,"losses":loss,"C":1.2,
         "candidate_scope":"wrong box j!=gold, either head; no separate head-classification loss"},
        {"block_features":bphi,"constraint_ids":jid,"A":jointA,"b":jointb,
         "solution":jq,"scores":bphi@jq["w"]},pages=[31])
    # 25
    ws=np.linspace(-2,2,17);C=1.5;hg=np.maximum(0,1-abs(ws));obj=.5*ws**2+C*hg
    add("latent_nonconvex_hinge","隱藏解釋造成兩個谷底",
        {"w_grid":ws,"gold_latent_features":[-1,1],"wrong_feature":0,"loss":1,"C":C},
        {"gold_scores":abs(ws),"hinges":hg,"objective":obj,
         "J_minus1":.5,"J_zero":1.5,"J_plus1":.5},pages=[32,43,44])
    # 26,27
    latent=latent_qp(bphi,truth,loss,C=1.2,initial=[.5,.2,.1,-.4,.6,-.1])
    add("latent_completion_trace","固定正確框，補外觀，再解 QP",
        {"block_features":bphi,"gold":truth,"losses":loss,"C":1.2,
         "initial_w":[.5,.2,.1,-.4,.6,-.1],"candidate_scope":"wrong boxes only"},
        latent,pages=[43,44])
    starts=[np.zeros(6),np.array([.5,.2,.1,-.4,.6,-.1]),np.array([-.4,.6,-.1,.5,.2,.1])]
    runs=[latent_qp(bphi,truth,loss,1.2,initial=w) for w in starts]
    add("latent_initialization","零初始化與兩個交換標籤的起點",
        {"block_features":bphi,"gold":truth,"losses":loss,"C":1.2,"starts":starts},
        {"runs":runs,"objectives":[z["objective"] for z in runs]},pages=[32,44])
    # 28 source slope/stopping
    Ccorr=2.;goldf=np.array([[1.,-.5],[.2,.3]]);ccslope=-Ccorr*goldf.sum(0);oldJ=3.;newJ=2.7
    add("latent_source_arithmetic","原典斜率與停止方向的短檢查",
        {"C":Ccorr,"gold_features":goldf,"J_previous":oldJ,"J_new":newJ,"epsilon":.01},
        {"concave_slope":ccslope,"correct_improvement":oldJ-newJ,
         "printed_difference":newJ-oldJ,
         "printed_condition_would_stop":bool(newJ-oldJ<.01),
         "positive_improvement_condition_stops":bool(oldJ-newJ<.01)},
        "講義新增數值核對 Yu2009 p3 及 Zhu2010 p4，完整證明銜接後堂",pages=[43,44])
    # 29 root and two parts, every configuration
    root=np.array([.1,.5,.2]);part=np.array([[.2,.6,1.1,.4,-.1],[.5,.1,.8,.9,.3]])
    anchors=np.array([0,1]);deform=np.array([[.1,.25],[-.05,.2]]) # linear, quadratic
    records=[];messages=np.zeros((2,3));argparts=np.zeros((2,3),int)
    for h in range(2):
        for r in range(3):
            delta=np.arange(5)-(r+anchors[h])
            v=part[h]-deform[h,0]*delta-deform[h,1]*delta**2
            argparts[h,r]=v.argmax();messages[h,r]=v.max()
    for r,a,bp in itertools.product(range(3),range(5),range(5)):
        dis=np.array([a-(r+anchors[0]),bp-(r+anchors[1])])
        score=root[r]+part[0,a]+part[1,bp]-np.sum(deform[:,0]*dis+deform[:,1]*dis**2)
        records.append({"root":r,"parts":[a,bp],"displacements":dis,"score":score})
    bestrec=max(records,key=lambda z:z["score"]);r=int(bestrec["root"]);ps=bestrec["parts"];dis=bestrec["displacements"]
    jointfeat=np.r_[root[r],part[0,ps[0]],part[1,ps[1]],-dis[0],-dis[0]**2,-dis[1],-dis[1]**2]
    weights=np.r_[1,1,1,deform.reshape(-1)]
    add("dpm_two_parts","根節點固定後，兩個零件各自找位置",
        {"root_scores":root,"part_scores":part,"anchors":anchors,
         "deformation_linear_quadratic":deform,"coordinate_scale":"single toy grid"},
        {"all75_configurations":records,"messages":messages,"argmax_parts":argparts,
         "root_total":root+messages.sum(0),"best":bestrec,"joint_feature":jointfeat,
         "joint_weights":weights,"joint_dot":jointfeat@weights},pages=[33,46,47])
    # 30
    response=np.array([-.4,.2,1.1,.6,-.1,.9,.3]);positions=np.arange(7);delta=positions[None,:]-positions[:,None]
    cost=.3*delta**2-.1*delta;matrix=response[None,:]-cost
    add("distance_transform","每個錨點的最佳形變位置",
        {"responses":response,"positions":positions,"quadratic":.3,"linear":-.1},
        {"displacements":delta,"candidate_scores":matrix,"message":matrix.max(1),"argmax":matrix.argmax(1),
         "pairs_evaluated_by_this_direct_implementation":49},pages=[33,46])
    # 31 general tree min-sum
    unary=np.array([[.6,.2,.5],[.4,.3,.7],[.5,.1,.6],[.7,.4,.2]])
    states=np.array([[0.,0.],[1.,0.],[2.,0.]])
    edges=[(0,2),(1,2),(2,3)];offsets=[-1.,1.,0.]
    paircost=[.4*(states[:,0,None]-states[None,:,0]-a)**2 for a in offsets]
    enums=[]
    for a in itertools.product(range(3),repeat=4):
        val=sum(unary[i,a[i]] for i in range(4))+sum(c[a[i],a[j]] for (i,j),c in zip(edges,paircost))
        enums.append({"states":a,"energy":val})
    msg0=(unary[0,:,None]+paircost[0]).min(0)
    msg1=(unary[1,:,None]+paircost[1]).min(0)
    msg3=(unary[3,None,:]+paircost[2]).min(1)
    rootenergy=unary[2]+msg0+msg1+msg3
    add("four_part_tree","四個臉部零件的 min-sum 訊息",
        {"unary_costs":unary,"states":states,"edges":edges,"preferred_signed_offsets":offsets,"quadratic":.4},
        {"pair_costs":paircost,"all81_configurations":enums,"messages_to_nose":[msg0,msg1,msg3],
         "root_energy":rootenergy,"best":min(enums,key=lambda z:z["energy"])},pages=[46])
    # 32 source numerical distinctions
    terms=np.array([1.15**t for t in range(10)]);scan=30*terms.sum()
    ztab=json.loads((LAB/"source_tables.json").read_text(encoding="utf-8"))["zhu_table1"]
    add("hierarchy_source_numbers","階層模型維度、掃描量與原表平均",
        {"root_cells":[10,5],"channels":31,"nodes_by_level":[1,9,36],
         "growth":1.15,"start_negatives":30,"iterations":10,"standard_negatives":100,
         "zhu_table1":ztab},
        {"HOG_dimensions":(1+4+4)*10*5*31,"shape_dimensions":4*(9+36),
         "total_before_extra_bias":(1+4+4)*10*5*31+4*(9+36),
         "growth_terms":terms,"sum_growth":terms.sum(),"incremental_image_scans":scan,
         "standard_image_scans":1000,"work_ratio":scan/1000,"equal_cost_speed_ratio":1000/scan,
         "literal_table_means":{k:float(np.mean(v)) for k,v in ztab["rows"].items()}},
        "Zhu2010 原典表與講義重算；分開保留原文報值",pages=[33,47])
    # 33 forced alignment
    frames=np.array([.1,.2,-.1,1.1,.9,2.1,2.,1.9,3.1,3.,2.8,3.9,4.1,3.8,4.2])
    means=np.arange(5,dtype=float);sigma=.45;bias=np.array([0,.02,-.01,.01,0])
    fs=-.5*((frames[:,None]-means[None,:])/sigma)**2+bias
    alignment=forced_alignment(fs);paths=[];values=[]
    for cuts in itertools.combinations(range(1,15),4):
        ends=(0,)+cuts+(15,);path=np.concatenate([np.full(ends[k+1]-ends[k],k) for k in range(5)])
        paths.append(path);values.append(fs[np.arange(15),path].sum())
    values=np.asarray(values);idx=int(values.argmax())
    add("phoneme_alignment","十五幀對齊五個音素",
        {"lecture_phonemes":["TSI","I","N","S","@"],"frame_values":frames,
         "state_means":means,"sigma":sigma,"state_bias":bias,
         "duration_rule":"each phoneme appears in one nonempty contiguous span"},
        {"frame_scores":fs,"dp":alignment,"all1001_paths":paths,"all_path_scores":values,
         "enumerated_best_index":idx,"enumerated_best_path":paths[idx],
         "durations":np.bincount(alignment["path"],minlength=5)},
        "原課音素及十五幀示意；連續數值與評分為講義新增",pages=[34,35])
    # 34 sentiment
    pol=np.array([[.8,.1],[-.9,.2],[.1,.2],[.4,.1],[-.7,.2],[.1,-.1]])
    subj=np.array([[.1,.2],[1.,.1],[0,.1],[.2,.3],[.8,.2],[0,.2]])
    wp=np.array([1.,-.3]);wsu=np.array([.3,-.2]);cap=math.ceil(.3*len(pol))
    perlabel={str(y):top_sentences(pol,subj,wp,wsu,y,cap) for y in [-1,1]}
    exhaustive={}
    for y in [-1,1]:
        allsub=[]
        for k in range(cap+1):
            for subset in itertools.combinations(range(len(pol)),k):
                f=np.r_[y*pol[list(subset)].sum(0),subj[list(subset)].sum(0)]/math.sqrt(cap)
                allsub.append({"sentences":subset,"feature":f,"score":float(f@np.r_[wp,wsu])})
        exhaustive[str(y)]=allsub
    add("sentiment_sentence_selection","正負影評各自選最有利的句子",
        {"polarity_features":pol,"subjectivity_features":subj,"w_polarity":wp,
         "w_subjectivity":wsu,"cap_fraction":.3,"cap":cap,"normalizer":math.sqrt(cap)},
        {"per_label":perlabel,"all_subsets":exhaustive,
         "predicted_label":max([-1,1],key=lambda y:perlabel[str(y)]["score"])},pages=[36,37])
    # 35
    orth=np.eye(3);dup=np.repeat([[1.,0.,0.]],3,axis=0)
    norms=[]
    for name,x in [("orthogonal",orth),("repeated",dup)]:
        for k in [1,2,3]:
            f=np.r_[x[:k].sum(0),x[:k].sum(0)]/math.sqrt(3)
            norms.append({"kind":name,"selected":k,"joint_feature":f,
                          "norm_squared":float(f@f),"orthogonal_formula":2*k/3})
    add("sentiment_normalization","平方根長度正規化的條件",
        {"cap":3,"orthogonal_vectors":orth,"repeated_vectors":dup},
        {"cases":norms},pages=[37])
    # 36 weighted grammar, two parses
    tokens=["I","saw","her","duck"]
    lex=[("NP","I",.2),("V","saw",.3),("DET","her",.1),("N","duck",.4),
         ("NP","her",.1),("V","duck",.2)]
    rules=[("S","NP","VP",.6),("VP","V","NP",.5),("NP","DET","N",.8),
           ("VP","V","C",.7),("C","NP","V",.4)]
    weights=np.array([x[-1] for x in lex+rules]);chart={}
    for i,word in enumerate(tokens):
        for ri,(parent,term,wt) in enumerate(lex):
            if word==term:
                f=np.zeros(len(weights));f[ri]=1
                chart.setdefault((i,i+1,parent),[]).append((wt,f,f"({parent} {word})"))
    for width in range(2,len(tokens)+1):
        for l in range(len(tokens)-width+1):
            r=l+width
            for mid in range(l+1,r):
                for ri,(parent,left,right,wt) in enumerate(rules):
                    for la in chart.get((l,mid,left),[]):
                        for rb in chart.get((mid,r,right),[]):
                            f=la[1]+rb[1];f=f.copy();f[len(lex)+ri]+=1
                            chart.setdefault((l,r,parent),[]).append((la[0]+rb[0]+wt,f,f"({parent} {la[2]} {rb[2]})"))
    chartout=[{"span":[l,r],"label":label,
               "entries":[{"score":s,"feature":f,"tree":tree} for s,f,tree in entries]}
              for (l,r,label),entries in sorted(chart.items())]
    parses=chart[(0,4,"S")]
    add("latent_parse","同一句子的兩種可重算句法解釋",
        {"tokens":tokens,"lexical_rules":lex,"binary_rules":rules,"weights":weights},
        {"chart":chartout,"root_parses":[{"score":s,"feature":f,"tree":t} for s,f,t in parses],
         "best_tree":max(parses,key=lambda z:z[0])[2]},pages=[38])
    # 37 paragraph partitions and whole-paragraph selection
    gains=np.array([-.2,.1,.7,.9,.6,-.1,.2,.1,0.])
    boundary=np.array([-.1,.4,-.2,.1,.3,-.1,.2,-.3])
    def compositions(total):
        if total==0:yield ()
        for k in [2,3,4]:
            if k<=total:
                for tail in compositions(total-k):yield (k,)+tail
    configurations=[]
    for lengths in compositions(9):
        ends=np.r_[0,np.cumsum(lengths)];bf=np.zeros(8)
        bf[ends[1:-1]-1]=1
        for choose in itertools.product([0,1],repeat=len(lengths)):
            sf=np.zeros(9)
            for j,c in enumerate(choose):
                if c:sf[ends[j]:ends[j+1]]=1
            if sf.sum()>3:continue
            feature=np.r_[sf,bf];weight=np.r_[gains,.2*boundary]
            configurations.append({"lengths":lengths,"selected_paragraphs":choose,
                                   "sentence_mask":sf,"feature":feature,"score":float(feature@weight)})
    goldmask=np.array([0,0,1,1,1,0,0,0,0])
    compatible=[z for z in configurations if np.array_equal(z["sentence_mask"],goldmask)]
    add("hidden_paragraph_boundaries","選摘要時一起補段落邊界",
        {"sentence_gains":gains,"boundary_scores":boundary,"boundary_weight":.2,
         "length_options":[2,3,4],"sentence_budget":3,"observed_summary_mask":goldmask},
        {"configurations":configurations,"best_joint":max(configurations,key=lambda z:z["score"]),
         "compatible_completion_count":len(compatible),
         "best_gold_completion":max(compatible,key=lambda z:z["score"])},pages=[39])
    # 38 historical HMM chapter's four sentences, new numeric parameters
    pi=np.array([.6,.4]);trans=np.array([[.7,.3],[.2,.8]])
    emission=np.array([[.4,.1,.3,.2],[.1,.4,.2,.3]])
    seqs=[[0,1],[0,3],[2,3],[2,1]];emtrace=[];params={"pi":pi,"A":trans,"B":emission}
    for it in range(5):
        e=hmm_expectation(params["pi"],params["A"],params["B"],seqs)
        new=hmm_m_step(e);after=hmm_expectation(new["pi"],new["A"],new["B"],seqs)
        emtrace.append({"iteration":it,"before":params,"expectation":e,"after":new,
                        "after_log_likelihood":after["log_likelihood"]})
        params=new
    perm=hmm_expectation(pi[::-1],trans[::-1,::-1],emission[::-1],seqs)
    add("unlabeled_hmm_em","四個未標詞性的短句做 EM",
        {"vocabulary":["killer","clown","crazy","problem"],"states":["A","N"],
         "sequences":seqs,"pi":pi,"A":trans,"B":emission},
        {"iterations":emtrace,"label_permuted_log_likelihood":perm["log_likelihood"]},
        "Sarkar2014 同作者歷史合本 Part7 的四句例；初始機率為講義新增",pages=[45])
    # 39 Yu precision@k
    docs=np.array([[1.,.1],[.3,1.2],[.6,.4],[1.1,.8],[.2,-.3]])
    w=np.array([.4,-.3]);rel=np.array([1,0,1,0,1]);k=2
    ds=docs@w;ordinary=np.argsort(-ds,kind="stable")[:k]
    augmented=np.argsort(-(ds-rel),kind="stable")[:k]
    relevant_order=np.flatnonzero(rel)[np.argsort(-ds[rel==1],kind="stable")]
    completed=relevant_order[:k];subset_rows=[]
    for sel in itertools.combinations(range(len(docs)),k):
        f=docs[list(sel)].mean(0);lossk=min(1,rel.sum()/k)-rel[list(sel)].sum()/k
        subset_rows.append({"documents":sel,"feature":f,"score":float(f@w),
                            "loss":lossk,"augmented":float(f@w+lossk)})
    add("precision_at_k_latent","排序、補正確排序與 loss-augmented 排序",
        {"documents":docs,"w":w,"relevant":rel,"k":k},
        {"scores":ds,"ordinary_topk":ordinary,"gold_completion":completed,
         "augmented_topk":augmented,"all_subsets":subset_rows},pages=[33,43,44])
    # 40 original source table values retained
    historical=json.loads((LAB/"source_tables.json").read_text(encoding="utf-8"))["historical_latent"]
    add("historical_latent_results","原典結果連同指標與實驗條件閱讀",
        historical,{"yu_motif_error_point_reductions":[32.49-11.09,31.47-12.],
                    "yu_coreference_modified_minus_original":[35.6-44.1,4.11-2.66],
                    "cherry_BLEU_joint_minus_baseline":26.52-26.21,
                    "movie_best_validation_selected_test_minus_baseline":93.22-88.56},
        "Yu2009、Yessenalina2010、Cherry2008 原表與差值",pages=[33,37,42,43,44])
    if len(groups)!=40:raise RuntimeError(len(groups))
    result={"title":"Structured and Hidden v3 —40 fixed numerical examples",
            "dtype":"float64","box_convention":"half-open (left,top,right,bottom)",
            "QP_convention":".5||w||^2 + C sum_i xi_i; C may be a per-example vector",
            "groups":groups}
    return result


if __name__=="__main__":
    result=run_examples()
    (LAB/"results.json").write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("saved",LAB/"results.json","groups",len(result["groups"]),flush=True)
    for g in result["groups"]:
        print(g["number"],g["id"],flush=True)
